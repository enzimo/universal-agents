"""Declarative retention rule catalog shared across all four database owners.

Each rule names one owning process (``manager``, ``gateway``,
``activity_collector``, or ``adapter_client``) so two processes never prune the
same table, along with its timestamp column, eligibility condition, setting
group, default retention period, batch size, and optional PostgreSQL advisory
write-lock key.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from storage.postgres_connection import (
    ACCESS_STORE_WRITE_LOCK_KEY,
    CONVERSATION_TAG_WRITE_LOCK_KEY,
    DELEGATED_TASKS_WRITE_LOCK_KEY,
    KNOWLEDGE_WRITE_LOCK_KEY,
)


class RetentionProcess(StrEnum):
    """Which runtime process owns and prunes a table."""

    MANAGER = "manager"
    GATEWAY = "gateway"
    ACTIVITY_COLLECTOR = "activity_collector"
    ADAPTER_CLIENT = "adapter_client"


class RetentionSettingGroup(StrEnum):
    """Administrator-facing retention period group (Settings > Team > File Retention)."""

    QUIET_SCHEDULED_RUNS = "quiet_scheduled_runs"
    AUDIT_AND_ACCESS = "audit_and_access"
    ACTIVITY_EVENTS = "activity_events"
    EXECUTION_RECORDS = "execution_records"
    INTERNAL_BOOKKEEPING = "internal_bookkeeping"


# Groups whose periods administrators configure in Settings > Team > File Retention.
CONFIGURABLE_RETENTION_GROUPS: tuple[RetentionSettingGroup, ...] = (
    RetentionSettingGroup.QUIET_SCHEDULED_RUNS,
    RetentionSettingGroup.AUDIT_AND_ACCESS,
    RetentionSettingGroup.ACTIVITY_EVENTS,
    RetentionSettingGroup.EXECUTION_RECORDS,
)

# Processes tracked by per-process run records in state/ and checked by the Status page.
MONITORED_RETENTION_PROCESSES: tuple[RetentionProcess, ...] = (
    RetentionProcess.MANAGER,
    RetentionProcess.GATEWAY,
    RetentionProcess.ACTIVITY_COLLECTOR,
)

# Default periods for configurable groups (also referenced by default_values.py).
DEFAULT_QUIET_SCHEDULED_RUNS_DAYS = 14
DEFAULT_AUDIT_HISTORY_DAYS = 90
DEFAULT_ACTIVITY_EVENTS_DAYS = 45
DEFAULT_EXECUTION_RECORDS_DAYS = 60


@dataclass(frozen=True)
class RetentionRule:
    """One declarative retention or cap rule executed by ``storage.retention_runner``."""

    rule_id: str
    table: str
    owner: RetentionProcess
    timestamp_column: str
    eligibility: str
    setting_group: RetentionSettingGroup
    default_days: int
    batch_size: int = 500
    related_tables: tuple[str, ...] = ()
    keep_newest: int | None = None
    postgres_write_lock_key: int | None = None


RETENTION_RULES: tuple[RetentionRule, ...] = (
    # --- Manager database (task_history.db / manager Postgres) ---
    RetentionRule(
        rule_id="quiet_scheduled_runs",
        table="conversation_task_links",
        owner=RetentionProcess.MANAGER,
        timestamp_column="COALESCE(updated_at, created_at)",
        eligibility=(
            "(requester_type = 'timer_req' or delivery_mode = 'memory_review') and "
            "terminal-quiet delivery_state (suppressed/not_applicable) and finished "
            "task_status older than cutoff; deletes matching completed_tasks, "
            "conversation_turn_tags, task_turn_deltas, task_state_snapshots, "
            "and emptied timer-only or memory-review-only conversation_threads"
        ),
        setting_group=RetentionSettingGroup.QUIET_SCHEDULED_RUNS,
        default_days=DEFAULT_QUIET_SCHEDULED_RUNS_DAYS,
        batch_size=500,
        related_tables=(
            "completed_tasks",
            "conversation_turn_tags",
            "task_turn_deltas",
            "task_state_snapshots",
            "conversation_threads",
            "conversation_thread_tags",
            "conversation_context_epochs",
            "task_working_briefs",
            "task_provenance_taint",
        ),
        postgres_write_lock_key=CONVERSATION_TAG_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="task_state_snapshots_cap",
        table="task_state_snapshots",
        owner=RetentionProcess.MANAGER,
        timestamp_column="created_at",
        eligibility="excess snapshots beyond the newest 1 per remaining task_id",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=0,
        batch_size=500,
        keep_newest=1,
    ),
    RetentionRule(
        rule_id="access_events_allowed",
        table="access_events",
        owner=RetentionProcess.MANAGER,
        timestamp_column="recorded_at",
        eligibility="historical kind = 'decision' rows with detail.allowed = true",
        setting_group=RetentionSettingGroup.AUDIT_AND_ACCESS,
        default_days=DEFAULT_AUDIT_HISTORY_DAYS,
        batch_size=1000,
        postgres_write_lock_key=ACCESS_STORE_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="access_events_audit",
        table="access_events",
        owner=RetentionProcess.MANAGER,
        timestamp_column="recorded_at",
        eligibility="remaining access_events (refusals, grant changes, etc.) older than cutoff",
        setting_group=RetentionSettingGroup.AUDIT_AND_ACCESS,
        default_days=DEFAULT_AUDIT_HISTORY_DAYS,
        batch_size=1000,
        postgres_write_lock_key=ACCESS_STORE_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="access_requests_decided",
        table="access_requests",
        owner=RetentionProcess.MANAGER,
        timestamp_column="created_at",
        eligibility=(
            "decided status != 'waiting' with decision/created timestamp older than cutoff "
            "and no unresolved access_decision_recoveries; deletes matching access_change_plans "
            "and access_request_claims"
        ),
        setting_group=RetentionSettingGroup.AUDIT_AND_ACCESS,
        default_days=DEFAULT_AUDIT_HISTORY_DAYS,
        batch_size=500,
        related_tables=("access_change_plans", "access_request_claims"),
        postgres_write_lock_key=ACCESS_STORE_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="after_action_report_reviews",
        table="after_action_report_reviews",
        owner=RetentionProcess.MANAGER,
        timestamp_column="COALESCE(reviewed_at, updated_at, created_at)",
        eligibility="status != 'pending_manager_review' older than cutoff",
        setting_group=RetentionSettingGroup.AUDIT_AND_ACCESS,
        default_days=DEFAULT_AUDIT_HISTORY_DAYS,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="after_action_report_review_batches",
        table="after_action_report_review_batches",
        owner=RetentionProcess.MANAGER,
        timestamp_column="COALESCE(closed_at, updated_at, created_at)",
        eligibility="status = 'closed' older than cutoff",
        setting_group=RetentionSettingGroup.AUDIT_AND_ACCESS,
        default_days=DEFAULT_AUDIT_HISTORY_DAYS,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="execution_run_attempts",
        table="execution_run_attempts",
        owner=RetentionProcess.MANAGER,
        timestamp_column="scheduled_for_utc",
        eligibility="terminal status older than cutoff (never active/pending/leased)",
        setting_group=RetentionSettingGroup.EXECUTION_RECORDS,
        default_days=DEFAULT_EXECUTION_RECORDS_DAYS,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="execution_artifacts_sweep",
        table="state/execution_artifacts",
        owner=RetentionProcess.MANAGER,
        timestamp_column="st_mtime",
        eligibility=(
            "unreferenced regular artifact files not named by any of the 8 execution tables "
            "with mtime older than mark_started_at - 24h"
        ),
        setting_group=RetentionSettingGroup.EXECUTION_RECORDS,
        default_days=DEFAULT_EXECUTION_RECORDS_DAYS,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="delegated_tasks",
        table="delegated_tasks",
        owner=RetentionProcess.MANAGER,
        timestamp_column="updated_at",
        eligibility="closed delegated_tasks and finished delegation_waits older than 7 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=7,
        batch_size=500,
        related_tables=("delegation_waits",),
        postgres_write_lock_key=DELEGATED_TASKS_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="worker_task_handbacks",
        table="worker_task_handbacks",
        owner=RetentionProcess.MANAGER,
        timestamp_column="updated_at",
        eligibility=(
            "finished handbacks (closed/superseded/escalated, plus redispatched whose task "
            "is no longer open) older than 30 days"
        ),
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=30,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="runtime_task_cancellations",
        table="runtime_task_cancellations",
        owner=RetentionProcess.MANAGER,
        timestamp_column="cancelled_at",
        eligibility="cancellation markers older than 30 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=30,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="access_grants_ended_task",
        table="access_grants",
        owner=RetentionProcess.MANAGER,
        timestamp_column="COALESCE(revoked_at, created_at)",
        eligibility=(
            "revoked/denied task-bound (task/one_time) grants older than 90 days and their "
            "access_grant_uses; all lasting grants' history stays"
        ),
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=500,
        related_tables=("access_grant_uses",),
        postgres_write_lock_key=ACCESS_STORE_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="access_notices_read",
        table="access_notices",
        owner=RetentionProcess.MANAGER,
        timestamp_column="created_at",
        eligibility=(
            "notices older than 180 days read by every active/disabled recipient "
            "(requiring non-empty recipients and synced people directory); unread notices stay"
        ),
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=180,
        batch_size=500,
        related_tables=("access_notice_reads",),
        postgres_write_lock_key=ACCESS_STORE_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="access_workflows_finished",
        table="access_workflows_v2",
        owner=RetentionProcess.MANAGER,
        timestamp_column="updated_at",
        eligibility="phase IN ('complete', 'failed', 'cancelled') older than 180 days with events",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=180,
        batch_size=500,
        related_tables=("access_workflow_events_v2",),
    ),
    RetentionRule(
        rule_id="tool_setup_runs_finished",
        table="tool_setup_runs",
        owner=RetentionProcess.MANAGER,
        timestamp_column="updated_at",
        eligibility="status IN ('finished', 'stopped') older than 180 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=180,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="knowledge_write_events",
        table="knowledge_write_events",
        owner=RetentionProcess.MANAGER,
        timestamp_column="created_at_utc",
        eligibility="knowledge edit log entries older than 90 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=1000,
        postgres_write_lock_key=KNOWLEDGE_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="knowledge_contributions_decided",
        table="knowledge_contributions",
        owner=RetentionProcess.MANAGER,
        timestamp_column="COALESCE(decided_at_utc, created_at_utc)",
        eligibility="decided contributions (status != 'pending') older than 180 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=180,
        batch_size=500,
        postgres_write_lock_key=KNOWLEDGE_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="knowledge_notes_resolved",
        table="knowledge_notes",
        owner=RetentionProcess.MANAGER,
        timestamp_column="COALESCE(resolved_at_utc, created_at_utc)",
        eligibility="resolved/dismissed notes (status != 'open') older than 180 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=180,
        batch_size=500,
        postgres_write_lock_key=KNOWLEDGE_WRITE_LOCK_KEY,
    ),
    RetentionRule(
        rule_id="memory_review_jobs_completed",
        table="memory_review_jobs",
        owner=RetentionProcess.MANAGER,
        timestamp_column="updated_at",
        eligibility=(
            "completed/failed/skipped/retired jobs (status NOT IN ('queued','claimed')) "
            "and expired task_provenance_taint rows older than 90 days"
        ),
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=500,
        related_tables=("task_provenance_taint",),
    ),
    RetentionRule(
        rule_id="memory_review_cleanup_events",
        table="memory_review_cleanup_events",
        owner=RetentionProcess.MANAGER,
        timestamp_column="created_at",
        eligibility="memory review cleanup events older than 90 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="conversation_context_epochs_legacy",
        table="conversation_context_epochs",
        owner=RetentionProcess.MANAGER,
        timestamp_column="created_at",
        eligibility="legacy conversations with more than 20 context epochs keep newest 20",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=0,
        batch_size=500,
        keep_newest=20,
    ),
    RetentionRule(
        rule_id="shared_work_coordination",
        table="work_claims",
        owner=RetentionProcess.MANAGER,
        timestamp_column="COALESCE(NULLIF(ended_at_utc, ''), ends_at_utc)",
        eligibility=(
            "ended work_claims, ended work_waits without unpublished wait.ended rows, "
            "published coordination_pending_wait_ends, and ended/expired resource_notes older than 7 days"
        ),
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=7,
        batch_size=500,
        related_tables=(
            "work_claim_resources",
            "work_waits",
            "coordination_pending_wait_ends",
            "resource_notes",
        ),
    ),
    # --- Gateway database (gateway_state.db / gateway Postgres) ---
    RetentionRule(
        rule_id="gateway_user_events",
        table="gateway_user_events",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="created_at_utc",
        eligibility="identity audit trail events older than cutoff",
        setting_group=RetentionSettingGroup.AUDIT_AND_ACCESS,
        default_days=DEFAULT_AUDIT_HISTORY_DAYS,
        batch_size=1000,
    ),
    RetentionRule(
        rule_id="gateway_deliveries_delivered",
        table="gateway_deliveries",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="COALESCE(delivered_at, created_at)",
        eligibility="status = 'delivered' older than 30 days (keep pending/undelivered)",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=30,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="gateway_questions_closed",
        table="gateway_questions",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="COALESCE(closed_at, created_at)",
        eligibility="status != 'open' older than 90 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="gateway_held_guidance_stale",
        table="gateway_held_guidance",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="created_at",
        eligibility="held guidance older than 90 days whose target request is no longer active",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="gateway_tool_setups_finished",
        table="gateway_tool_setups",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="COALESCE(finished_at, created_at)",
        eligibility="status != 'waiting' and result_state != 'unsent' older than 90 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="gateway_credential_collections_expired",
        table="gateway_credential_collections",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="expires_at_utc",
        eligibility="expired credential collection sessions older than 90 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="gateway_user_link_codes_expired",
        table="gateway_user_link_codes",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="COALESCE(consumed_at_utc, expires_at_utc)",
        eligibility="used or expired link codes older than 30 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=30,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="gateway_user_web_invites_expired",
        table="gateway_user_web_invites",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="COALESCE(consumed_at_utc, expires_at_utc)",
        eligibility="used or expired web invites older than 30 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=30,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="gateway_user_web_tokens_inactive",
        table="gateway_user_web_tokens",
        owner=RetentionProcess.GATEWAY,
        timestamp_column="COALESCE(expires_at_utc, last_used_at_utc, created_at_utc)",
        eligibility="revoked/inactive or expired tokens older than 90 days (keep active unexpired)",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=90,
        batch_size=500,
    ),
    # --- Activity collector database (owned and pruned by Rust ua-telemetry) ---
    RetentionRule(
        rule_id="activity_events",
        table="activity_events",
        owner=RetentionProcess.ACTIVITY_COLLECTOR,
        timestamp_column="created_at",
        eligibility="activity_events older than cutoff",
        setting_group=RetentionSettingGroup.ACTIVITY_EVENTS,
        default_days=DEFAULT_ACTIVITY_EVENTS_DAYS,
        batch_size=1000,
    ),
    RetentionRule(
        rule_id="telemetry_turns",
        table="telemetry_turns",
        owner=RetentionProcess.ACTIVITY_COLLECTOR,
        timestamp_column="created_at",
        eligibility="telemetry_turns older than cutoff (45-day activity_events schedule)",
        setting_group=RetentionSettingGroup.ACTIVITY_EVENTS,
        default_days=DEFAULT_ACTIVITY_EVENTS_DAYS,
        batch_size=1000,
    ),
    RetentionRule(
        rule_id="telemetry_actions",
        table="telemetry_actions",
        owner=RetentionProcess.ACTIVITY_COLLECTOR,
        timestamp_column="created_at",
        eligibility="telemetry_actions (including redacted and debug previews) older than cutoff",
        setting_group=RetentionSettingGroup.ACTIVITY_EVENTS,
        default_days=DEFAULT_ACTIVITY_EVENTS_DAYS,
        batch_size=1000,
    ),
    RetentionRule(
        rule_id="telemetry_spans",
        table="telemetry_spans",
        owner=RetentionProcess.ACTIVITY_COLLECTOR,
        timestamp_column="created_at",
        eligibility="local OTLP telemetry_spans older than cutoff",
        setting_group=RetentionSettingGroup.ACTIVITY_EVENTS,
        default_days=DEFAULT_ACTIVITY_EVENTS_DAYS,
        batch_size=1000,
    ),
    # --- Adapter client ledger (remote chat adapter SQLite) ---
    RetentionRule(
        rule_id="adapter_host_client_inbox",
        table="adapter_host_client_inbox",
        owner=RetentionProcess.ADAPTER_CLIENT,
        timestamp_column="updated_at_utc",
        eligibility="status = 'accepted' older than 7 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=7,
        batch_size=500,
    ),
    RetentionRule(
        rule_id="adapter_host_client_deliveries",
        table="adapter_host_client_deliveries",
        owner=RetentionProcess.ADAPTER_CLIENT,
        timestamp_column="updated_at_utc",
        eligibility="completed and acknowledged deliveries older than 7 days",
        setting_group=RetentionSettingGroup.INTERNAL_BOOKKEEPING,
        default_days=7,
        batch_size=500,
    ),
)

_RULES_BY_ID: dict[str, RetentionRule] = {rule.rule_id: rule for rule in RETENTION_RULES}


def rules_for_owner(owner: RetentionProcess) -> tuple[RetentionRule, ...]:
    """Return every declarative retention rule owned by ``owner``."""

    return tuple(rule for rule in RETENTION_RULES if rule.owner is owner)


def rule_by_id(rule_id: str) -> RetentionRule:
    """Return the declarative retention rule with id ``rule_id``."""

    return _RULES_BY_ID[rule_id]


__all__ = [
    "CONFIGURABLE_RETENTION_GROUPS",
    "DEFAULT_ACTIVITY_EVENTS_DAYS",
    "DEFAULT_AUDIT_HISTORY_DAYS",
    "DEFAULT_EXECUTION_RECORDS_DAYS",
    "DEFAULT_QUIET_SCHEDULED_RUNS_DAYS",
    "MONITORED_RETENTION_PROCESSES",
    "RETENTION_RULES",
    "RetentionProcess",
    "RetentionRule",
    "RetentionSettingGroup",
    "rule_by_id",
    "rules_for_owner",
]

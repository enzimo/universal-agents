//! Backend-neutral telemetry storage interface, canonical DDL export, and shared helpers.

pub mod postgres;
pub mod sqlite;

use crate::config::ResolvedStorageConfig;
use crate::models::{
    Checked, TaskActivityEvent, TaskActivityStage, TaskActivityType, TelemetryActionEvent,
    TelemetryScope, TelemetrySpan, TelemetryTurnRecord, VisibilityScope,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fmt;
use std::path::Path;

/// SQL dialect selector for DDL generation and fixture export (`ua-telemetry schema`, C09).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlDialect {
    Sqlite,
    Postgres,
}

/// Plain-language storage error (never embeds raw passwords or PostgreSQL DSNs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageError {
    Io(String),
    Database(String),
    Unavailable(String),
    LockTimeout(String),
    SchemaTooOld(String),
    InvalidArgument(String),
    UnsupportedBackend(String),
    Serialization(String),
}

impl fmt::Display for StorageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "Storage I/O error: {msg}"),
            Self::Database(msg) => write!(f, "Storage database error: {msg}"),
            Self::Unavailable(msg) => write!(f, "Storage temporarily unavailable: {msg}"),
            Self::LockTimeout(msg) => write!(f, "Storage lock timed out: {msg}"),
            Self::SchemaTooOld(msg) => write!(f, "Telemetry database schema needs upgrade: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "Invalid storage request: {msg}"),
            Self::UnsupportedBackend(msg) => write!(f, "Unsupported storage operation: {msg}"),
            Self::Serialization(msg) => write!(f, "Storage JSON error: {msg}"),
        }
    }
}

impl std::error::Error for StorageError {}

/// Collector repository health matching `/api/admin/health.repository`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityCollectorHealth {
    pub total_events: i64,
    pub distinct_teams: i64,
    pub latest_created_at: Option<String>,
}

/// Root delegation counts matching Python `RootDelegationSummary`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RootDelegationSummary {
    pub conversation_id: Option<String>,
    pub stage: Option<String>,
    pub delegated_total: usize,
    pub delegated_responded: usize,
}

/// Query filter for `list_recent_events`.
#[derive(Debug, Clone, Default)]
pub struct RecentEventsFilter {
    pub limit: usize,
    pub team_id: Option<String>,
    pub user_visible: Option<bool>,
    pub top_level_task_id: Option<String>,
    pub task_id: Option<String>,
    /// Optional bounded list of task IDs matched in SQL (`task_id IN (...) OR top_level_task_id IN (...)`, C98).
    pub task_ids: Vec<String>,
    pub conversation_id: Option<String>,
    pub objective_id: Option<String>,
    pub agent_id: Option<String>,
    pub since: Option<String>,
    pub until: Option<String>,
    pub exclude_activity_types: Vec<String>,
    /// Optional frozen upper bound (`COALESCE(ingest_seq, 0) <= through_sequence`, C07).
    pub through_sequence: Option<i64>,
}

/// SQL-enforced visibility audience filter applied before any telemetry rows leave storage (C05).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum TelemetryVisibilityFilter {
    /// Admin / local operator CLI: sees all scopes including `private_unowned`.
    #[default]
    All,
    /// Team user dashboard and system agents: excludes `private_unowned` in SQL.
    NoPrivateUnowned,
    /// Verified person P: sees ONLY P's own `person` rows plus `team`/`system` rows.
    /// Another person Q's rows and `private_unowned` rows are excluded in SQL.
    PersonOrShared { owner_canonical_user_id: String },
}

/// Bounded filter for querying `telemetry_turns`, `telemetry_actions`, and `telemetry_spans`.
#[derive(Debug, Clone)]
pub struct TelemetryQueryFilter {
    pub team_id: Option<String>,
    pub visibility: TelemetryVisibilityFilter,
    pub since: Option<String>,
    pub until: Option<String>,
    pub through_sequence: Option<i64>,
    pub task_id: Option<String>,
    pub top_level_task_id: Option<String>,
    pub conversation_id: Option<String>,
    pub agent_id: Option<String>,
    pub named_agent_type: Option<String>,
    pub provider: Option<String>,
    pub model_id: Option<String>,
    pub tool_name: Option<String>,
    pub action_id: Option<String>,
    pub trace_id: Option<String>,
    pub limit: usize,
}

impl Default for TelemetryQueryFilter {
    fn default() -> Self {
        Self {
            team_id: None,
            visibility: TelemetryVisibilityFilter::All,
            since: None,
            until: None,
            through_sequence: None,
            task_id: None,
            top_level_task_id: None,
            conversation_id: None,
            agent_id: None,
            named_agent_type: None,
            provider: None,
            model_id: None,
            tool_name: None,
            action_id: None,
            trace_id: None,
            limit: 500,
        }
    }
}

/// Aggregate row counts and watermark across collector tables (used by `doctor` and `summary`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableRowCounts {
    pub activity_events: i64,
    pub telemetry_turns: i64,
    pub telemetry_actions: i64,
    pub telemetry_spans: i64,
    pub telemetry_scopes: i64,
    pub current_seq: i64,
    /// True when counts came from PostgreSQL `pg_class.reltuples` estimates rather than exact `COUNT(*)` (C99).
    #[serde(default)]
    pub estimated: bool,
}

/// Grouping dimension for exact SQL turn-usage aggregation (C94).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageGroupBy {
    Model,
    Provider,
    Agent,
    AgentType,
    Task,
    Objective,
    Schedule,
    Day,
}

impl UsageGroupBy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Provider => "provider",
            Self::Agent => "agent",
            Self::AgentType => "agent_type",
            Self::Task => "task",
            Self::Objective => "objective",
            Self::Schedule => "schedule",
            Self::Day => "day",
        }
    }
}

/// A turn's input tokens including cached ones (SQLite and PostgreSQL).
///
/// Turns are recorded that way now, but older Anthropic and Bedrock rows hold only the
/// uncached part. Providers always count cached tokens in the total, so a total that needs
/// them on top of input and output identifies such a row exactly; cached tokens above the
/// input count identify it when the total is missing. Rows recorded now pass unchanged.
pub(crate) const TURN_INPUT_TOKENS_SQL: &str = "(COALESCE(input_tokens, 0) + CASE WHEN \
     COALESCE(total_tokens, 0) = COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0) \
     + COALESCE(cache_read_tokens, 0) + COALESCE(cache_write_tokens, 0) \
     OR COALESCE(cache_read_tokens, 0) + COALESCE(cache_write_tokens, 0) > COALESCE(input_tokens, 0) \
     THEN COALESCE(cache_read_tokens, 0) + COALESCE(cache_write_tokens, 0) ELSE 0 END)";

/// Whether a turn's cache reads are known. Older Anthropic and Gemini rows left out a zero
/// (`extract_strands_turn_usage` has the same rule); elsewhere a missing count is unknown.
pub(crate) const TURN_CACHE_READS_KNOWN_SQL: &str = "(cache_read_tokens IS NOT NULL OR LOWER(provider) IN ('anthropic', 'gemini') \
     OR LOWER(model_id) LIKE '%gemini%')";

/// One exact SQL-aggregated usage group row (C94).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SqlUsageGroupRow {
    pub group_key: String,
    pub provider: Option<String>,
    pub model_id: Option<String>,
    pub turn_count: u64,
    pub observed_turns: u64,
    pub partial_turns: u64,
    pub missing_turns: u64,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub reasoning_tokens: i64,
    pub failover_count: u64,
    pub failed_turns: u64,
    pub paused_turns: u64,
    pub cancelled_turns: u64,
    pub total_tool_calls: i64,
    pub cycle_sum: i64,
    pub cycle_samples: u64,
    pub latency_max_ms: Option<i64>,
    /// Input tokens of the turns whose cache reads are known.
    pub cache_measured_input_tokens: i64,
}

/// Exact failover transition count from SQL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlFailoverPair {
    pub from_model: String,
    pub to_model: String,
    pub count: u64,
}

/// Exact SQL aggregation across all matching `telemetry_turns` rows (no row cap, C94).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SqlUsageAggregation {
    pub groups: Vec<SqlUsageGroupRow>,
    pub failover_pairs: Vec<SqlFailoverPair>,
    pub distinct_tasks: u64,
    pub distinct_agents: u64,
    pub distinct_traces: u64,
}

/// One exact SQL-aggregated tool outcome row (latest attempt per `action_id`, C94, C100(3)).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SqlToolOutcomeRow {
    pub tool_name: String,
    pub catalog_tool_id: Option<String>,
    pub calls: u64,
    pub completed: u64,
    pub failed: u64,
    pub denied: u64,
    pub unresolved: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlToolErrorKindRow {
    pub tool_name: String,
    pub error_kind: String,
    pub count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlToolDenialOpRow {
    pub tool_name: String,
    pub operation_name: String,
    pub count: u64,
}

/// Exact SQL aggregation across all matching correlated `telemetry_actions` (no row cap, C94).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SqlActionAggregation {
    pub total_actions: u64,
    pub completed_actions: u64,
    pub failed_actions: u64,
    pub denied_actions: u64,
    pub unresolved_actions: u64,
    pub distinct_tasks: u64,
    pub distinct_agents: u64,
    pub tools: Vec<SqlToolOutcomeRow>,
    pub error_kinds: Vec<SqlToolErrorKindRow>,
    pub denial_ops: Vec<SqlToolDenialOpRow>,
}

/// Exact SQL counts over `telemetry_spans`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SqlSpanCounts {
    pub spans: u64,
    pub distinct_traces: u64,
    pub distinct_agents: u64,
}

/// Query filter for `list_lead_progress_events`.
#[derive(Debug, Clone)]
pub struct LeadProgressQuery {
    pub top_level_task_id: String,
    pub lead_step_types: Vec<String>,
    pub team_id: Option<String>,
    pub conversation_id: Option<String>,
    pub limit: usize,
}

/// Low-level SQLite health details reported by `doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqliteDiagnostics {
    pub integrity_ok: bool,
    pub integrity_message: String,
    /// Exact check executed (`"quick_check"` on HTTP path, `"integrity_check"` for CLI `--full`, C99).
    pub integrity_check_kind: String,
    pub journal_mode: String,
    pub auto_vacuum: i64,
    pub page_count: i64,
    pub freelist_count: i64,
}

/// Required columns on `activity_events` (all 26 0.9/0.10 columns + additive `ingest_seq`).
pub const ACTIVITY_EVENT_COLUMNS: &[(&str, &str)] = &[
    ("activity_event_id", "TEXT"),
    ("created_at", "TEXT"),
    ("sequence", "INTEGER"),
    ("team_id", "TEXT"),
    ("manager_agent_id", "TEXT"),
    ("manager_name", "TEXT"),
    ("top_level_task_id", "TEXT"),
    ("task_id", "TEXT"),
    ("parent_task_id", "TEXT"),
    ("objective_id", "TEXT"),
    ("objective_title", "TEXT"),
    ("correlation_id", "TEXT"),
    ("conversation_id", "TEXT"),
    ("session_key", "TEXT"),
    ("agent_id", "TEXT"),
    ("agent_name", "TEXT"),
    ("named_agent_type", "TEXT"),
    ("activity_type", "TEXT"),
    ("stage", "TEXT"),
    ("summary", "TEXT"),
    ("detail", "TEXT"),
    ("user_visible", "INTEGER"),
    ("trace_id", "TEXT"),
    ("span_id", "TEXT"),
    ("details_json", "TEXT"),
    ("full_event_json", "TEXT"),
    ("ingest_seq", "BIGINT"),
];

/// Required tables that must exist before read-only CLI subcommands can query a database (C11).
pub const REQUIRED_TELEMETRY_TABLES: &[&str] = &[
    "activity_events",
    "telemetry_seq",
    "telemetry_turns",
    "telemetry_actions",
    "telemetry_spans",
    "telemetry_scopes",
];

/// Return canonical DDL statements for all collector-owned tables and indexes for the requested
/// SQL dialect (C09, C28).
///
/// Dialect notes:
/// - `activity_events` preserves exact 0.9/0.10 column types (`sequence INTEGER`,
///   `user_visible INTEGER`) while using `BIGINT` for `ingest_seq` on both SQLite and PostgreSQL
///   so upgraded and fresh PostgreSQL databases agree on 64-bit sequence binds.
/// - Retention single-flight locking uses an OS file lock in `state/` for SQLite and a session
///   advisory lock on PostgreSQL (no database lock table that can outlive a crashed container PID).
pub fn canonical_schema_sql(dialect: SqlDialect) -> String {
    let int64 = match dialect {
        SqlDialect::Sqlite | SqlDialect::Postgres => "BIGINT",
    };
    let bool_int = match dialect {
        SqlDialect::Sqlite | SqlDialect::Postgres => "INTEGER",
    };
    let header_comment = match dialect {
        SqlDialect::Sqlite => "-- ua-telemetry schema (SQLite WAL)\n",
        SqlDialect::Postgres => "-- ua-telemetry schema (PostgreSQL)\n",
    };
    format!(
        r#"{header_comment}CREATE TABLE IF NOT EXISTS activity_events (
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
    user_visible {bool_int} NOT NULL,
    trace_id TEXT,
    span_id TEXT,
    details_json TEXT NOT NULL,
    full_event_json TEXT NOT NULL,
    ingest_seq {int64}
);
CREATE INDEX IF NOT EXISTS idx_activity_events_created_at ON activity_events(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_activity_events_team_id ON activity_events(team_id);
CREATE INDEX IF NOT EXISTS idx_activity_events_top_level_task_id ON activity_events(top_level_task_id);
CREATE INDEX IF NOT EXISTS idx_activity_events_objective_id ON activity_events(objective_id);
CREATE INDEX IF NOT EXISTS idx_activity_events_agent_id ON activity_events(agent_id);
CREATE INDEX IF NOT EXISTS idx_activity_events_ingest_seq ON activity_events(ingest_seq);
CREATE INDEX IF NOT EXISTS idx_activity_events_root_order ON activity_events(top_level_task_id, created_at DESC, sequence DESC);
CREATE INDEX IF NOT EXISTS idx_activity_events_conv_order ON activity_events(conversation_id, created_at DESC, sequence DESC);

CREATE TABLE IF NOT EXISTS telemetry_seq (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    current_seq {int64} NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry_turns (
    turn_id TEXT PRIMARY KEY,
    ingest_seq {int64} NOT NULL,
    created_at TEXT NOT NULL,
    team_id TEXT,
    owner_canonical_user_id TEXT,
    visibility_scope TEXT NOT NULL,
    conversation_id TEXT,
    top_level_task_id TEXT,
    task_id TEXT,
    parent_task_id TEXT,
    objective_id TEXT,
    schedule_id TEXT,
    agent_id TEXT,
    agent_name TEXT,
    named_agent_type TEXT,
    provider TEXT,
    model_id TEXT,
    usage_status TEXT NOT NULL,
    input_tokens {int64},
    output_tokens {int64},
    total_tokens {int64},
    cache_read_tokens {int64},
    cache_write_tokens {int64},
    reasoning_tokens {int64},
    latency_ms {int64},
    first_token_ms {int64},
    cycle_count {int64},
    tool_call_count {int64},
    failover_occurred {bool_int} NOT NULL,
    failover_from_model TEXT,
    failover_to_model TEXT,
    failover_reason TEXT,
    outcome TEXT,
    error_kind TEXT,
    trace_id TEXT,
    span_id TEXT,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_telemetry_turns_created ON telemetry_turns(created_at, turn_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_turns_team_created ON telemetry_turns(team_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_turns_ingest_seq ON telemetry_turns(ingest_seq);
CREATE INDEX IF NOT EXISTS idx_telemetry_turns_owner_created ON telemetry_turns(owner_canonical_user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_turns_task_created ON telemetry_turns(task_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_turns_model_created ON telemetry_turns(model_id, created_at DESC);

CREATE TABLE IF NOT EXISTS telemetry_actions (
    action_event_id TEXT PRIMARY KEY,
    action_id TEXT NOT NULL,
    raw_tool_use_id TEXT,
    input_fingerprint TEXT,
    ingest_seq {int64} NOT NULL,
    created_at TEXT NOT NULL,
    team_id TEXT,
    owner_canonical_user_id TEXT,
    visibility_scope TEXT NOT NULL,
    conversation_id TEXT,
    top_level_task_id TEXT,
    task_id TEXT,
    parent_task_id TEXT,
    objective_id TEXT,
    agent_id TEXT,
    agent_name TEXT,
    named_agent_type TEXT,
    tool_name TEXT NOT NULL,
    catalog_tool_id TEXT,
    operation_name TEXT,
    phase TEXT NOT NULL,
    status TEXT,
    duration_ms {int64},
    error_kind TEXT,
    denial_reason TEXT,
    attempt_number INTEGER NOT NULL,
    redacted_input_preview TEXT,
    redacted_output_preview TEXT,
    debug_input_preview TEXT,
    debug_output_preview TEXT,
    input_bytes {int64},
    output_bytes {int64},
    redaction_applied {bool_int} NOT NULL,
    trace_id TEXT,
    span_id TEXT,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_telemetry_actions_created ON telemetry_actions(created_at, action_event_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_actions_action_order ON telemetry_actions(action_id, created_at ASC, ingest_seq ASC);
CREATE INDEX IF NOT EXISTS idx_telemetry_actions_team_created ON telemetry_actions(team_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_actions_ingest_seq ON telemetry_actions(ingest_seq);
CREATE INDEX IF NOT EXISTS idx_telemetry_actions_owner_created ON telemetry_actions(owner_canonical_user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_actions_task_tool ON telemetry_actions(task_id, tool_name, created_at DESC);

CREATE TABLE IF NOT EXISTS telemetry_spans (
    span_row_id TEXT PRIMARY KEY,
    ingest_seq {int64} NOT NULL,
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    parent_span_id TEXT,
    service_name TEXT,
    scope_name TEXT,
    name TEXT NOT NULL,
    kind INTEGER NOT NULL,
    start_time_unix_nano {int64} NOT NULL,
    end_time_unix_nano {int64} NOT NULL,
    duration_ms {int64} NOT NULL,
    status_code INTEGER NOT NULL,
    status_message TEXT,
    created_at TEXT NOT NULL,
    team_id TEXT,
    owner_canonical_user_id TEXT,
    visibility_scope TEXT NOT NULL,
    top_level_task_id TEXT,
    task_id TEXT,
    agent_id TEXT,
    attributes_json TEXT NOT NULL,
    events_json TEXT NOT NULL,
    resource_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_telemetry_spans_created ON telemetry_spans(created_at, span_row_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_spans_trace_start ON telemetry_spans(trace_id, start_time_unix_nano ASC);
CREATE INDEX IF NOT EXISTS idx_telemetry_spans_trace_stamp ON telemetry_spans(trace_id, visibility_scope, owner_canonical_user_id, team_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_spans_team_created ON telemetry_spans(team_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_spans_ingest_seq ON telemetry_spans(ingest_seq);
CREATE INDEX IF NOT EXISTS idx_telemetry_spans_owner_created ON telemetry_spans(owner_canonical_user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS telemetry_scopes (
    scope_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    created_at TEXT NOT NULL,
    created_by TEXT,
    team_id TEXT,
    through_sequence {int64} NOT NULL,
    filters_json TEXT NOT NULL
);"#
    )
}

/// Raw column values for one `activity_events` row used by backend-neutral reconstruction.
#[derive(Debug)]
pub struct RawActivityRow {
    pub activity_event_id: String,
    pub created_at: String,
    pub sequence: i64,
    pub team_id: Option<String>,
    pub manager_agent_id: Option<String>,
    pub manager_name: Option<String>,
    pub top_level_task_id: Option<String>,
    pub task_id: Option<String>,
    pub parent_task_id: Option<String>,
    pub objective_id: Option<String>,
    pub objective_title: Option<String>,
    pub correlation_id: Option<String>,
    pub conversation_id: Option<String>,
    pub session_key: Option<String>,
    pub agent_id: Option<String>,
    pub agent_name: Option<String>,
    pub named_agent_type: Option<String>,
    pub activity_type: String,
    pub stage: String,
    pub summary: String,
    pub detail: Option<String>,
    pub user_visible: i64,
    pub trace_id: Option<String>,
    pub span_id: Option<String>,
    pub details_json: String,
    pub full_event_json: String,
}

/// Reconstruct a `TaskActivityEvent` from columns + `details_json`, honoring legacy
/// `full_event_json` when populated (0.9/0.10 upgrade compatibility).
pub fn reconstruct_activity_event(row: RawActivityRow) -> Result<TaskActivityEvent, StorageError> {
    if !row.full_event_json.trim().is_empty() {
        return serde_json::from_str::<TaskActivityEvent>(&row.full_event_json)
            .map_err(|err| StorageError::Serialization(err.to_string()));
    }
    let details = if row.details_json.trim().is_empty() {
        Value::Object(Map::new())
    } else {
        match serde_json::from_str::<Value>(&row.details_json) {
            Ok(Value::Object(map)) => Value::Object(map),
            _ => Value::Object(Map::new()),
        }
    };
    let activity_type = TaskActivityType::from_db_str(&row.activity_type).ok_or_else(|| {
        StorageError::Serialization(format!("unknown activity_type '{}'", row.activity_type))
    })?;
    let stage = TaskActivityStage::from_db_str(&row.stage)
        .ok_or_else(|| StorageError::Serialization(format!("unknown stage '{}'", row.stage)))?;
    Ok(TaskActivityEvent {
        activity_event_id: row.activity_event_id,
        message_class: "TaskActivityEvent".to_string(),
        created_at: row.created_at,
        sequence: row.sequence,
        team_id: row.team_id,
        manager_agent_id: row.manager_agent_id,
        manager_name: row.manager_name,
        top_level_task_id: row.top_level_task_id,
        task_id: row.task_id,
        parent_task_id: row.parent_task_id,
        objective_id: row.objective_id,
        objective_title: row.objective_title,
        correlation_id: row.correlation_id,
        conversation_id: row.conversation_id,
        session_key: row.session_key,
        agent_id: row.agent_id,
        agent_name: row.agent_name,
        named_agent_type: row.named_agent_type,
        activity_type,
        stage,
        summary: row.summary,
        detail: row.detail,
        user_visible: row.user_visible != 0,
        trace_id: row.trace_id,
        span_id: row.span_id,
        details,
    })
}

/// One child activity row used when aggregating root delegations.
#[derive(Debug)]
pub struct DelegationChildRow {
    pub task_id: Option<String>,
    pub parent_task_id: Option<String>,
    pub activity_type: Option<String>,
    pub stage: Option<String>,
    pub details_json: Option<String>,
    pub conversation_id: Option<String>,
}

/// Shared direct-child delegation aggregator matching Python `summarize_root_delegations`.
pub fn aggregate_root_delegations(
    top_level_task_id: &str,
    initial_conversation: Option<String>,
    root_row: Option<(Option<String>, Option<String>)>,
    child_rows: Vec<DelegationChildRow>,
) -> RootDelegationSummary {
    let mut resolved_conv = initial_conversation.filter(|s| !s.trim().is_empty());
    let mut root_stage: Option<String> = None;
    if let Some((row_conv, stage)) = root_row {
        if resolved_conv.is_none() {
            resolved_conv = row_conv.and_then(|s| {
                let t = s.trim();
                if t.is_empty() {
                    None
                } else {
                    Some(t.to_string())
                }
            });
        }
        root_stage = stage.and_then(|s| {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        });
    }

    let mut direct_children: HashSet<String> = HashSet::new();
    let mut terminal_tasks: HashSet<String> = HashSet::new();
    for row in child_rows {
        let task_id = row.task_id.unwrap_or_default().trim().to_string();
        let parent_task_id = row.parent_task_id.unwrap_or_default().trim().to_string();
        let activity_type = row.activity_type.unwrap_or_default().trim().to_string();
        let stage = row.stage.unwrap_or_default().trim().to_string();
        if resolved_conv.is_none()
            && let Some(conv) = row.conversation_id
        {
            let t = conv.trim();
            if !t.is_empty() {
                resolved_conv = Some(t.to_string());
            }
        }
        if activity_type == "delegated" && parent_task_id == top_level_task_id {
            let subtask_id = row
                .details_json
                .as_deref()
                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                .and_then(|val| {
                    val.get("subtask_id")
                        .and_then(Value::as_str)
                        .map(|s| s.trim().to_string())
                })
                .filter(|s| !s.is_empty());
            let child_id = subtask_id.unwrap_or_else(|| task_id.clone());
            if !child_id.is_empty() && child_id != top_level_task_id {
                direct_children.insert(child_id);
            }
        } else if parent_task_id == top_level_task_id
            && !task_id.is_empty()
            && task_id != top_level_task_id
        {
            direct_children.insert(task_id.clone());
        }
        let is_terminal = matches!(activity_type.as_str(), "completed" | "failed" | "cancelled")
            || matches!(stage.as_str(), "completed" | "failed" | "cancelled");
        if !task_id.is_empty() && task_id != top_level_task_id && is_terminal {
            terminal_tasks.insert(task_id);
        }
    }

    let delegated_responded = direct_children.intersection(&terminal_tasks).count();
    RootDelegationSummary {
        conversation_id: resolved_conv,
        stage: root_stage,
        delegated_total: direct_children.len(),
        delegated_responded,
    }
}

/// Allowlisted collector-owned tables pruned by `retention.rs` (static identifiers only, zero SQL injection).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RetentionTable {
    ActivityEvents,
    TelemetryTurns,
    TelemetryActions,
    TelemetrySpans,
}

impl RetentionTable {
    pub const ALL: [Self; 4] = [
        Self::ActivityEvents,
        Self::TelemetryTurns,
        Self::TelemetryActions,
        Self::TelemetrySpans,
    ];

    pub fn table_name(self) -> &'static str {
        match self {
            Self::ActivityEvents => "activity_events",
            Self::TelemetryTurns => "telemetry_turns",
            Self::TelemetryActions => "telemetry_actions",
            Self::TelemetrySpans => "telemetry_spans",
        }
    }

    pub fn rule_id(self) -> &'static str {
        self.table_name()
    }

    pub fn pk_column(self) -> &'static str {
        match self {
            Self::ActivityEvents => "activity_event_id",
            Self::TelemetryTurns => "turn_id",
            Self::TelemetryActions => "action_event_id",
            Self::TelemetrySpans => "span_row_id",
        }
    }

    /// Canonical `fetch_expired_pks` SQL shared by SQLite, PostgreSQL, and the EXPLAIN plan test (C63).
    pub fn fetch_expired_sql(self, dialect: SqlDialect) -> String {
        let tbl = self.table_name();
        let pk = self.pk_column();
        let (p1, p2) = match dialect {
            SqlDialect::Sqlite => ("?1", "?2"),
            SqlDialect::Postgres => ("$1", "$2"),
        };
        format!(
            "SELECT {pk} FROM {tbl} WHERE created_at < {p1} \
             ORDER BY created_at ASC, {pk} ASC LIMIT {p2}"
        )
    }
}

/// Unified storage enum across SQLite and PostgreSQL.
#[derive(Clone)]
pub enum TelemetryStore {
    Sqlite(sqlite::SqliteStore),
    Postgres(postgres::PostgresStore),
}

impl TelemetryStore {
    /// Open read-write storage and initialize/migrate schema.
    pub async fn open_rw(config: &ResolvedStorageConfig) -> Result<Self, StorageError> {
        match config {
            ResolvedStorageConfig::Sqlite { path } => {
                Ok(Self::Sqlite(sqlite::SqliteStore::open_rw(path).await?))
            }
            ResolvedStorageConfig::Postgres { dsn } => {
                Ok(Self::Postgres(postgres::PostgresStore::open_rw(dsn).await?))
            }
        }
    }

    /// Open read-only storage without running DDL setup (C11).
    pub async fn open_readonly(config: &ResolvedStorageConfig) -> Result<Self, StorageError> {
        match config {
            ResolvedStorageConfig::Sqlite { path } => Ok(Self::Sqlite(
                sqlite::SqliteStore::open_readonly(path).await?,
            )),
            ResolvedStorageConfig::Postgres { dsn } => Ok(Self::Postgres(
                postgres::PostgresStore::open_readonly(dsn).await?,
            )),
        }
    }

    pub async fn upsert_activity_events(
        &self,
        events: Vec<TaskActivityEvent>,
    ) -> Result<usize, StorageError> {
        // C70 / C83(3): Sanitize, validate 32-bit sequence bounds, and wrap in Checked<T>
        // before handing to either backend.
        let mut checked = Vec::with_capacity(events.len());
        for event in events {
            checked.push(
                event
                    .into_checked()
                    .map_err(|err| StorageError::InvalidArgument(err.to_string()))?,
            );
        }
        self.upsert_checked_activity_events(checked).await
    }

    /// Persist already-validated `Checked<TaskActivityEvent>` rows without re-scanning (C83(3)).
    pub async fn upsert_checked_activity_events(
        &self,
        events: Vec<Checked<TaskActivityEvent>>,
    ) -> Result<usize, StorageError> {
        match self {
            Self::Sqlite(store) => store.upsert_activity_events(events).await,
            Self::Postgres(store) => store.upsert_activity_events(events).await,
        }
    }

    pub async fn list_recent_events(
        &self,
        filter: RecentEventsFilter,
    ) -> Result<Vec<TaskActivityEvent>, StorageError> {
        match self {
            Self::Sqlite(store) => store.list_recent_events(filter).await,
            Self::Postgres(store) => store.list_recent_events(filter).await,
        }
    }

    pub async fn list_lead_progress_events(
        &self,
        query: LeadProgressQuery,
    ) -> Result<Vec<TaskActivityEvent>, StorageError> {
        match self {
            Self::Sqlite(store) => store.list_lead_progress_events(query).await,
            Self::Postgres(store) => store.list_lead_progress_events(query).await,
        }
    }

    pub async fn summarize_root_delegations(
        &self,
        top_level_task_id: String,
        team_id: Option<String>,
        conversation_id: Option<String>,
    ) -> Result<RootDelegationSummary, StorageError> {
        match self {
            Self::Sqlite(store) => {
                store
                    .summarize_root_delegations(top_level_task_id, team_id, conversation_id)
                    .await
            }
            Self::Postgres(store) => {
                store
                    .summarize_root_delegations(top_level_task_id, team_id, conversation_id)
                    .await
            }
        }
    }

    pub async fn find_latest_top_level_task_id(
        &self,
        conversation_id: String,
        team_id: Option<String>,
        created_after: Option<String>,
    ) -> Result<Option<String>, StorageError> {
        match self {
            Self::Sqlite(store) => {
                store
                    .find_latest_top_level_task_id(conversation_id, team_id, created_after)
                    .await
            }
            Self::Postgres(store) => {
                store
                    .find_latest_top_level_task_id(conversation_id, team_id, created_after)
                    .await
            }
        }
    }

    pub async fn get_health(&self) -> Result<ActivityCollectorHealth, StorageError> {
        match self {
            Self::Sqlite(store) => store.get_health().await,
            Self::Postgres(store) => store.get_health().await,
        }
    }

    pub async fn upsert_turns(
        &self,
        turns: Vec<Checked<TelemetryTurnRecord>>,
    ) -> Result<usize, StorageError> {
        match self {
            Self::Sqlite(store) => store.upsert_turns(turns).await,
            Self::Postgres(store) => store.upsert_turns(turns).await,
        }
    }

    pub async fn upsert_actions(
        &self,
        actions: Vec<Checked<TelemetryActionEvent>>,
    ) -> Result<usize, StorageError> {
        match self {
            Self::Sqlite(store) => store.upsert_actions(actions).await,
            Self::Postgres(store) => store.upsert_actions(actions).await,
        }
    }

    /// Maximum spans written inside a single write transaction so large OTLP batches release
    /// `telemetry_seq` and allow concurrent live progress writes to interleave (C81).
    pub const MAX_SPANS_PER_TX: usize = 500;

    pub async fn upsert_spans(
        &self,
        mut spans: Vec<Checked<TelemetrySpan>>,
    ) -> Result<usize, StorageError> {
        if spans.is_empty() {
            return Ok(0);
        }
        let mut total_inserted = 0usize;
        while !spans.is_empty() {
            let chunk_len = spans.len().min(Self::MAX_SPANS_PER_TX);
            let rest = spans.split_off(chunk_len);
            let chunk = std::mem::replace(&mut spans, rest);
            total_inserted += match self {
                Self::Sqlite(store) => store.upsert_spans(chunk).await?,
                Self::Postgres(store) => store.upsert_spans(chunk).await?,
            };
        }
        Ok(total_inserted)
    }

    /// List every stored span belonging to `trace_id`, ordered by `start_time_unix_nano ASC, span_id ASC`.
    pub async fn list_spans_for_trace(
        &self,
        trace_id: String,
    ) -> Result<Vec<TelemetrySpan>, StorageError> {
        match self {
            Self::Sqlite(store) => store.list_spans_for_trace(trace_id).await,
            Self::Postgres(store) => store.list_spans_for_trace(trace_id).await,
        }
    }

    pub async fn current_max_seq(&self) -> Result<i64, StorageError> {
        match self {
            Self::Sqlite(store) => store.current_max_seq().await,
            Self::Postgres(store) => store.current_max_seq().await,
        }
    }

    pub async fn create_scope(
        &self,
        scope: TelemetryScope,
    ) -> Result<TelemetryScope, StorageError> {
        match self {
            Self::Sqlite(store) => store.create_scope(scope).await,
            Self::Postgres(store) => store.create_scope(scope).await,
        }
    }

    pub async fn list_scopes(
        &self,
        team_id: Option<String>,
    ) -> Result<Vec<TelemetryScope>, StorageError> {
        match self {
            Self::Sqlite(store) => store.list_scopes(team_id).await,
            Self::Postgres(store) => store.list_scopes(team_id).await,
        }
    }

    pub async fn get_scope(
        &self,
        scope_id: String,
    ) -> Result<Option<TelemetryScope>, StorageError> {
        match self {
            Self::Sqlite(store) => store.get_scope(scope_id).await,
            Self::Postgres(store) => store.get_scope(scope_id).await,
        }
    }

    pub async fn online_backup(&self, dest: &Path) -> Result<(), StorageError> {
        match self {
            Self::Sqlite(store) => store.online_backup(dest).await,
            Self::Postgres(store) => store.online_backup(dest).await,
        }
    }

    /// Count rows older than `cutoff_iso` on `table` using a read connection (dry-run & more_remaining).
    pub async fn count_expired_rows(
        &self,
        table: RetentionTable,
        cutoff_iso: String,
    ) -> Result<usize, StorageError> {
        match self {
            Self::Sqlite(store) => store.count_expired_rows(table, cutoff_iso).await,
            Self::Postgres(store) => store.count_expired_rows(table, cutoff_iso).await,
        }
    }

    /// Return `MIN(created_at)` for `table` on a read connection (`oldest_kept` reporting).
    pub async fn oldest_row_timestamp(
        &self,
        table: RetentionTable,
    ) -> Result<Option<String>, StorageError> {
        match self {
            Self::Sqlite(store) => store.oldest_row_timestamp(table).await,
            Self::Postgres(store) => store.oldest_row_timestamp(table).await,
        }
    }

    /// Read-first discovery of up to `limit` primary keys older than `cutoff_iso` so steady-state
    /// retention passes with zero expired rows never acquire a write transaction.
    pub async fn fetch_expired_pks(
        &self,
        table: RetentionTable,
        cutoff_iso: String,
        limit: usize,
    ) -> Result<Vec<String>, StorageError> {
        match self {
            Self::Sqlite(store) => store.fetch_expired_pks(table, cutoff_iso, limit).await,
            Self::Postgres(store) => store.fetch_expired_pks(table, cutoff_iso, limit).await,
        }
    }

    /// Delete one bounded batch of primary keys from `table`.
    pub async fn delete_rows_by_pks(
        &self,
        table: RetentionTable,
        pks: Vec<String>,
    ) -> Result<usize, StorageError> {
        match self {
            Self::Sqlite(store) => store.delete_rows_by_pks(table, pks).await,
            Self::Postgres(store) => store.delete_rows_by_pks(table, pks).await,
        }
    }

    /// Reclaim up to `max_pages` freelist pages on SQLite (no-op returning 0 on PostgreSQL).
    #[cfg(test)]
    pub(crate) async fn set_sqlite_busy_timeout_for_test(
        &self,
        timeout: std::time::Duration,
    ) -> Result<(), StorageError> {
        match self {
            Self::Sqlite(store) => store.set_busy_timeout_for_test(timeout).await,
            Self::Postgres(_) => Ok(()),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            Self::Sqlite(_) => "sqlite",
            Self::Postgres(_) => "postgres",
        }
    }

    pub async fn list_turns(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetryTurnRecord>, StorageError> {
        match self {
            Self::Sqlite(store) => store.list_turns(filter).await,
            Self::Postgres(store) => store.list_turns(filter).await,
        }
    }

    pub async fn list_actions(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetryActionEvent>, StorageError> {
        match self {
            Self::Sqlite(store) => store.list_actions(filter).await,
            Self::Postgres(store) => store.list_actions(filter).await,
        }
    }

    /// Fetch ALL events belonging to the newest `max_actions` distinct `action_id`s matching `filter`
    /// so correlated actions are never split at a row-limit boundary (C94).
    pub async fn list_actions_grouped(
        &self,
        filter: TelemetryQueryFilter,
        max_actions: usize,
    ) -> Result<Vec<TelemetryActionEvent>, StorageError> {
        match self {
            Self::Sqlite(store) => store.list_actions_grouped(filter, max_actions).await,
            Self::Postgres(store) => store.list_actions_grouped(filter, max_actions).await,
        }
    }

    pub async fn aggregate_turn_usage_sql(
        &self,
        filter: TelemetryQueryFilter,
        group_by: UsageGroupBy,
    ) -> Result<SqlUsageAggregation, StorageError> {
        match self {
            Self::Sqlite(store) => store.aggregate_turn_usage_sql(filter, group_by).await,
            Self::Postgres(store) => store.aggregate_turn_usage_sql(filter, group_by).await,
        }
    }

    pub async fn aggregate_action_outcomes_sql(
        &self,
        filter: TelemetryQueryFilter,
        include_breakdowns: bool,
    ) -> Result<SqlActionAggregation, StorageError> {
        match self {
            Self::Sqlite(store) => {
                store
                    .aggregate_action_outcomes_sql(filter, include_breakdowns)
                    .await
            }
            Self::Postgres(store) => {
                store
                    .aggregate_action_outcomes_sql(filter, include_breakdowns)
                    .await
            }
        }
    }

    pub async fn aggregate_span_counts_sql(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<SqlSpanCounts, StorageError> {
        match self {
            Self::Sqlite(store) => store.aggregate_span_counts_sql(filter).await,
            Self::Postgres(store) => store.aggregate_span_counts_sql(filter).await,
        }
    }

    pub async fn oldest_row_timestamp_for_team(
        &self,
        table: RetentionTable,
        team_id: Option<String>,
        since: Option<String>,
    ) -> Result<Option<String>, StorageError> {
        match self {
            Self::Sqlite(store) => {
                store
                    .oldest_row_timestamp_for_team(table, team_id, since)
                    .await
            }
            Self::Postgres(store) => {
                store
                    .oldest_row_timestamp_for_team(table, team_id, since)
                    .await
            }
        }
    }

    pub async fn list_spans(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetrySpan>, StorageError> {
        match self {
            Self::Sqlite(store) => store.list_spans(filter).await,
            Self::Postgres(store) => store.list_spans(filter).await,
        }
    }

    pub async fn table_row_counts(&self) -> Result<TableRowCounts, StorageError> {
        match self {
            Self::Sqlite(store) => store.table_row_counts().await,
            Self::Postgres(store) => store.table_row_counts().await,
        }
    }

    /// Fast table row counts for HTTP `doctor` (exact on SQLite; `pg_class.reltuples` on PostgreSQL, C99).
    pub async fn estimated_table_row_counts(&self) -> Result<TableRowCounts, StorageError> {
        match self {
            Self::Sqlite(store) => store.table_row_counts().await,
            Self::Postgres(store) => store.estimated_table_row_counts().await,
        }
    }

    pub async fn sqlite_diagnostics(
        &self,
        full_integrity: bool,
    ) -> Result<Option<SqliteDiagnostics>, StorageError> {
        match self {
            Self::Sqlite(store) => store.diagnostics(full_integrity).await.map(Some),
            Self::Postgres(_) => Ok(None),
        }
    }

    pub async fn incremental_vacuum(&self, max_pages: usize) -> Result<usize, StorageError> {
        match self {
            Self::Sqlite(store) => store
                .incremental_vacuum(max_pages.min(u32::MAX as usize) as u32)
                .await
                .map(|n| n.max(0) as usize),
            Self::Postgres(_) => Ok(0),
        }
    }
}

/// Backend-neutral trace visibility stamp state shared by SQLite and PostgreSQL (C27, C31, C34, C39, C40).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TraceStamp {
    pub visibility: VisibilityScope,
    pub owner: Option<String>,
    pub team_id: Option<String>,
}

/// Result of looking up existing stamped spans on a `trace_id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TraceStampLookup {
    None,
    Unanimous(TraceStamp),
    Conflict,
}

/// Pure decision returned by `decide_span_stamp` telling the storage backend what SQL follow-ups
/// (if any) to execute after inserting `span` (C40).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SpanStampDecision {
    pub next_cache_state: TraceStampLookup,
    /// True only on `None -> Unanimous`, signalling that waiting `private_unowned` rows on this
    /// trace should be retroactively stamped.
    pub propagate_retroactively: bool,
    /// When the trace's agreed stamp just learned its first `team_id` (was `None`, now `Some`),
    /// fill `team_id` on earlier already-stamped rows of this trace where `team_id IS NULL` (C39b).
    pub backfill_team_id: Option<String>,
    /// Optional conflict message to log under `event = "telemetry_span_trace_stamp_conflict"`.
    pub conflict_reason: Option<&'static str>,
}

/// Merge two trace stamps under the C34 rule: a missing `team_id` (`None`) says nothing, so two
/// stamps conflict iff `(visibility, owner)` differ or both name different `team_id` values.
pub(crate) fn merge_trace_stamps(
    existing: &TraceStamp,
    incoming: &TraceStamp,
) -> Option<TraceStamp> {
    if existing.visibility != incoming.visibility || existing.owner != incoming.owner {
        return None;
    }
    let team_id = match (&existing.team_id, &incoming.team_id) {
        (Some(a), Some(b)) if a != b => return None,
        (Some(a), _) => Some(a.clone()),
        (None, Some(b)) => Some(b.clone()),
        (None, None) => None,
    };
    Some(TraceStamp {
        visibility: existing.visibility,
        owner: existing.owner.clone(),
        team_id,
    })
}

/// Pure SQL-free span visibility/team stamping decision shared by SQLite and PostgreSQL (C40).
///
/// Rules (C01, C27, C31, C34, C39):
/// - Missing `team_id` (`None`) says nothing; when a trace with a unanimous team-less stamp first
///   sees a span naming a team ("first span to name a team wins"), that team is adopted into the
///   trace stamp and backfilled onto earlier stamped rows with `team_id IS NULL` (C39b).
/// - Two spans with different `(visibility, owner)` or two different named teams mark the trace
///   `Conflict` (fail-closed): unstamped spans stay `private_unowned`.
/// - Retroactive propagation runs only on `None -> Unanimous` (never on agreeing follow-up stamps).
pub(crate) fn decide_span_stamp(
    existing: &TraceStampLookup,
    span: &mut TelemetrySpan,
) -> SpanStampDecision {
    if span.visibility_scope == VisibilityScope::PrivateUnowned {
        match existing {
            TraceStampLookup::Unanimous(stamp) => {
                let team_mismatch = matches!(
                    (&span.team_id, &stamp.team_id),
                    (Some(a), Some(b)) if a != b
                );
                if team_mismatch {
                    SpanStampDecision {
                        next_cache_state: existing.clone(),
                        propagate_retroactively: false,
                        backfill_team_id: None,
                        conflict_reason: Some(
                            "Unstamped span team_id disagrees with trace stamp; keeping private_unowned",
                        ),
                    }
                } else {
                    span.visibility_scope = stamp.visibility;
                    span.owner_canonical_user_id = stamp.owner.clone();
                    let mut next_stamp = stamp.clone();
                    let mut backfill = None;
                    if span.team_id.is_none() {
                        span.team_id = stamp.team_id.clone();
                    } else if stamp.team_id.is_none() {
                        // C34/C39b: First span to name a team under a team-less unanimous stamp
                        // updates the agreed stamp and backfills earlier team-less stamped rows.
                        next_stamp.team_id = span.team_id.clone();
                        backfill = span.team_id.clone();
                    }
                    SpanStampDecision {
                        next_cache_state: TraceStampLookup::Unanimous(next_stamp),
                        propagate_retroactively: false,
                        backfill_team_id: backfill,
                        conflict_reason: None,
                    }
                }
            }
            TraceStampLookup::Conflict => SpanStampDecision {
                next_cache_state: TraceStampLookup::Conflict,
                propagate_retroactively: false,
                backfill_team_id: None,
                conflict_reason: Some(
                    "Trace carries conflicting visibility/team stamps; keeping unstamped span private_unowned",
                ),
            },
            TraceStampLookup::None => SpanStampDecision {
                next_cache_state: TraceStampLookup::None,
                propagate_retroactively: false,
                backfill_team_id: None,
                conflict_reason: None,
            },
        }
    } else {
        let incoming = TraceStamp {
            visibility: span.visibility_scope,
            owner: span.owner_canonical_user_id.clone(),
            team_id: span.team_id.clone(),
        };
        match existing {
            TraceStampLookup::None => SpanStampDecision {
                next_cache_state: TraceStampLookup::Unanimous(incoming),
                propagate_retroactively: true,
                backfill_team_id: None,
                conflict_reason: None,
            },
            TraceStampLookup::Unanimous(stamp) => match merge_trace_stamps(stamp, &incoming) {
                Some(merged) => {
                    // C39b: If the incoming agreeing stamp omitted team_id while the trace already
                    // knows one, inherit it; if the incoming stamp introduces the trace's first
                    // team_id, backfill earlier stamped rows with team_id IS NULL.
                    let mut backfill = None;
                    if stamp.team_id.is_none() && merged.team_id.is_some() {
                        backfill = merged.team_id.clone();
                    } else if span.team_id.is_none() && merged.team_id.is_some() {
                        span.team_id = merged.team_id.clone();
                    }
                    SpanStampDecision {
                        next_cache_state: TraceStampLookup::Unanimous(merged),
                        propagate_retroactively: false,
                        backfill_team_id: backfill,
                        conflict_reason: None,
                    }
                }
                None => SpanStampDecision {
                    next_cache_state: TraceStampLookup::Conflict,
                    propagate_retroactively: false,
                    backfill_team_id: None,
                    conflict_reason: Some(
                        "Trace carries conflicting visibility/team stamps; refusing retroactive re-stamp",
                    ),
                },
            },
            TraceStampLookup::Conflict => SpanStampDecision {
                next_cache_state: TraceStampLookup::Conflict,
                propagate_retroactively: false,
                backfill_team_id: None,
                conflict_reason: Some(
                    "Trace carries conflicting visibility/team stamps; refusing retroactive re-stamp",
                ),
            },
        }
    }
}

/// Pure SQL-free retroactive stamping plan returned by `plan_retroactive_update` (C39, C47).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RetroactivePlan {
    /// Team id to apply and match in the retroactive UPDATE (`None` = match only `team_id IS NULL`).
    pub effective_team: Option<String>,
    /// Optional team id to backfill onto earlier/just-inserted stamped rows with `team_id IS NULL`.
    pub backfill_wrapper_team: Option<String>,
    /// Optional updated cache state if the wrapper itself learned a team id from waiting children.
    pub next_cache_state: Option<TraceStampLookup>,
}

/// Pure decision for retroactive trace stamping once the backend has read `earliest_waiting_team`
/// (only queried when `span.team_id.is_none()`), shared identically by SQLite and PostgreSQL (C47).
pub(crate) fn plan_retroactive_update(
    span: &TelemetrySpan,
    earliest_waiting_team: Option<String>,
) -> RetroactivePlan {
    let effective_team = span.team_id.clone().or(earliest_waiting_team);
    if span.team_id.is_none() && effective_team.is_some() {
        RetroactivePlan {
            effective_team: effective_team.clone(),
            backfill_wrapper_team: effective_team.clone(),
            next_cache_state: Some(TraceStampLookup::Unanimous(TraceStamp {
                visibility: span.visibility_scope,
                owner: span.owner_canonical_user_id.clone(),
                team_id: effective_team,
            })),
        }
    } else {
        RetroactivePlan {
            effective_team,
            backfill_wrapper_team: None,
            next_cache_state: None,
        }
    }
}

/// Parse the JSON columns of a stored `telemetry_spans` row, logging a structured warning
/// (`event = "telemetry_span_json_unreadable"`) on any corrupt or mistyped JSON instead of hiding
/// corruption silently (C53). Returns `(attributes, events, resource, replaced_columns)`.
pub(crate) fn parse_span_json_fields(
    span_row_id: &str,
    attrs_raw: &str,
    events_raw: &str,
    res_raw: &str,
) -> (Value, Vec<Value>, Value, Vec<&'static str>) {
    let mut replaced = Vec::new();
    let attributes = match serde_json::from_str::<Value>(attrs_raw) {
        Ok(val @ Value::Object(_)) => val,
        Ok(_) => {
            tracing::warn!(
                event = "telemetry_span_json_unreadable",
                span_row_id = %span_row_id,
                column = "attributes_json",
                reason = "expected JSON object",
                "Stored span attributes_json is not a JSON object; substituting empty object"
            );
            replaced.push("attributes_json");
            Value::Object(Map::new())
        }
        Err(err) => {
            tracing::warn!(
                event = "telemetry_span_json_unreadable",
                span_row_id = %span_row_id,
                column = "attributes_json",
                error = %err,
                "Stored span attributes_json could not be parsed; substituting empty object"
            );
            replaced.push("attributes_json");
            Value::Object(Map::new())
        }
    };
    let events = match serde_json::from_str::<Value>(events_raw) {
        Ok(Value::Array(items)) => items,
        Ok(_) => {
            tracing::warn!(
                event = "telemetry_span_json_unreadable",
                span_row_id = %span_row_id,
                column = "events_json",
                reason = "expected JSON array",
                "Stored span events_json is not a JSON array; substituting empty array"
            );
            replaced.push("events_json");
            Vec::new()
        }
        Err(err) => {
            tracing::warn!(
                event = "telemetry_span_json_unreadable",
                span_row_id = %span_row_id,
                column = "events_json",
                error = %err,
                "Stored span events_json could not be parsed; substituting empty array"
            );
            replaced.push("events_json");
            Vec::new()
        }
    };
    let resource = match serde_json::from_str::<Value>(res_raw) {
        Ok(val @ Value::Object(_)) => val,
        Ok(_) => {
            tracing::warn!(
                event = "telemetry_span_json_unreadable",
                span_row_id = %span_row_id,
                column = "resource_json",
                reason = "expected JSON object",
                "Stored span resource_json is not a JSON object; substituting empty object"
            );
            replaced.push("resource_json");
            Value::Object(Map::new())
        }
        Err(err) => {
            tracing::warn!(
                event = "telemetry_span_json_unreadable",
                span_row_id = %span_row_id,
                column = "resource_json",
                error = %err,
                "Stored span resource_json could not be parsed; substituting empty object"
            );
            replaced.push("resource_json");
            Value::Object(Map::new())
        }
    };
    (attributes, events, resource, replaced)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::models::{ActionPhase, UsageStatus};
    use serde_json::json;

    #[test]
    fn activity_event_alter_columns_match_canonical_create_table_types() {
        for dialect in [SqlDialect::Sqlite, SqlDialect::Postgres] {
            let ddl = canonical_schema_sql(dialect);
            let start = ddl
                .find("CREATE TABLE IF NOT EXISTS activity_events (")
                .unwrap();
            let end = ddl[start..].find(");").unwrap() + start;
            let body = &ddl[start..end];
            for (col_name, col_type) in ACTIVITY_EVENT_COLUMNS {
                let expected_fragment = format!("    {col_name} {col_type}");
                assert!(
                    body.contains(&expected_fragment),
                    "DDL for {dialect:?} missing '{expected_fragment}'"
                );
            }
        }
    }

    fn bare_span(
        trace_id: &str,
        span_id: &str,
        team_id: Option<&str>,
        scope: VisibilityScope,
        owner: Option<&str>,
    ) -> TelemetrySpan {
        TelemetrySpan {
            span_row_id: format!("{trace_id}:{span_id}"),
            ingest_seq: None,
            trace_id: trace_id.into(),
            span_id: span_id.into(),
            parent_span_id: None,
            service_name: Some("ua".into()),
            scope_name: None,
            name: "op".into(),
            kind: 1,
            start_time_unix_nano: 10,
            end_time_unix_nano: 20,
            duration_ms: 1,
            status_code: 0,
            status_message: None,
            created_at: "2026-04-22T12:00:00Z".into(),
            team_id: team_id.map(str::to_string),
            owner_canonical_user_id: owner.map(str::to_string),
            visibility_scope: scope,
            top_level_task_id: None,
            task_id: None,
            agent_id: None,
            attributes: json!({}),
            events: vec![],
            resource: json!({}),
        }
    }

    #[test]
    fn decide_span_stamp_enforces_shared_inheritance_backfill_and_conflict_rules() {
        // 1. Wrapper (person, alice, no team) on empty trace triggers retroactive propagation.
        let mut w = bare_span("t", "w", None, VisibilityScope::Person, Some("alice"));
        let d_w = decide_span_stamp(&TraceStampLookup::None, &mut w);
        assert!(d_w.propagate_retroactively);
        assert!(d_w.backfill_team_id.is_none());
        assert!(d_w.conflict_reason.is_none());

        // 2. Unstamped child naming team_a inherits (person, alice, team_a) and requests team backfill.
        let mut c1 = bare_span(
            "t",
            "c1",
            Some("team_a"),
            VisibilityScope::PrivateUnowned,
            None,
        );
        let d_c1 = decide_span_stamp(&d_w.next_cache_state, &mut c1);
        assert_eq!(c1.visibility_scope, VisibilityScope::Person);
        assert_eq!(c1.owner_canonical_user_id.as_deref(), Some("alice"));
        assert_eq!(c1.team_id.as_deref(), Some("team_a"));
        assert_eq!(d_c1.backfill_team_id.as_deref(), Some("team_a"));
        assert!(!d_c1.propagate_retroactively);

        // 3. Unstamped child naming team_b conflicts and stays private_unowned.
        let mut c2 = bare_span(
            "t",
            "c2",
            Some("team_b"),
            VisibilityScope::PrivateUnowned,
            None,
        );
        let d_c2 = decide_span_stamp(&d_c1.next_cache_state, &mut c2);
        assert_eq!(c2.visibility_scope, VisibilityScope::PrivateUnowned);
        assert!(d_c2.conflict_reason.is_some());

        // 4. Agreeing follow-up stamped span without team_id inherits trace team without retroactive UPDATE.
        let mut s2 = bare_span("t", "s2", None, VisibilityScope::Person, Some("alice"));
        let d_s2 = decide_span_stamp(&d_c1.next_cache_state, &mut s2);
        assert_eq!(s2.team_id.as_deref(), Some("team_a"));
        assert!(!d_s2.propagate_retroactively);
        assert!(d_s2.backfill_team_id.is_none());

        // 5. Conflicting stamped span transitions cache to Conflict.
        let mut bad = bare_span("t", "bad", Some("team_b"), VisibilityScope::Team, None);
        let d_bad = decide_span_stamp(&d_s2.next_cache_state, &mut bad);
        assert_eq!(d_bad.next_cache_state, TraceStampLookup::Conflict);
        assert!(d_bad.conflict_reason.is_some());
    }

    /// Backend-neutral contract suite exercising `TelemetryStore` across both SQLite and PostgreSQL (C40).
    pub(crate) async fn run_shared_store_contract_suite(store: &TelemetryStore) {
        let suffix = uuid::Uuid::new_v4().simple().to_string();
        let team = format!("team_{}", &suffix[..8]);
        let root_id = format!("root_{suffix}");
        let conv_id = format!("conv_{suffix}");

        let ev = TaskActivityEvent {
            message_class: "task_activity_event".into(),
            activity_event_id: format!("evt_{suffix}"),
            created_at: "2026-04-22T12:00:00+00:00".into(),
            sequence: 1,
            team_id: Some(team.clone()),
            manager_agent_id: Some("lead".into()),
            manager_name: Some("Lead".into()),
            top_level_task_id: Some(root_id.clone()),
            task_id: Some(root_id.clone()),
            parent_task_id: None,
            objective_id: None,
            objective_title: None,
            correlation_id: None,
            conversation_id: Some(conv_id.clone()),
            session_key: None,
            agent_id: Some("lead".into()),
            agent_name: Some("Lead".into()),
            named_agent_type: Some("TeamArchitect".into()),
            activity_type: TaskActivityType::TaskStarted,
            stage: TaskActivityStage::Queued,
            summary: "Started".into(),
            detail: Some("detail".into()),
            user_visible: true,
            trace_id: None,
            span_id: None,
            details: json!({"ok": true}),
        };
        assert_eq!(
            store
                .upsert_activity_events(vec![ev.clone()])
                .await
                .unwrap(),
            1
        );
        assert_eq!(store.upsert_activity_events(vec![ev]).await.unwrap(), 0);

        let recent = store
            .list_recent_events(RecentEventsFilter {
                limit: 10,
                team_id: Some(team.clone()),
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(recent.len(), 1);
        assert_eq!(recent[0].summary, "Started");

        let turn = TelemetryTurnRecord {
            turn_id: format!("turn_{suffix}"),
            ingest_seq: None,
            created_at: "2026-04-22T12:00:01Z".into(),
            team_id: Some(team.clone()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: Some(conv_id.clone()),
            top_level_task_id: Some(root_id.clone()),
            task_id: Some(root_id.clone()),
            parent_task_id: None,
            objective_id: None,
            schedule_id: None,
            agent_id: Some("lead".into()),
            agent_name: Some("Lead".into()),
            named_agent_type: Some("TeamArchitect".into()),
            provider: Some("anthropic".into()),
            model_id: Some("claude-sonnet-4".into()),
            usage_status: UsageStatus::Observed,
            input_tokens: Some(10),
            output_tokens: Some(5),
            total_tokens: Some(15),
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
            latency_ms: Some(100),
            first_token_ms: Some(25),
            cycle_count: Some(1),
            tool_call_count: Some(0),
            failover_occurred: false,
            failover_from_model: None,
            failover_to_model: None,
            failover_reason: None,
            outcome: Some("completed".into()),
            error_kind: None,
            trace_id: None,
            span_id: None,
            metadata: json!({"k": "v"}),
        }
        .into_checked(512)
        .unwrap();
        assert_eq!(store.upsert_turns(vec![turn.clone()]).await.unwrap(), 1);
        assert_eq!(store.upsert_turns(vec![turn]).await.unwrap(), 0);

        let action = TelemetryActionEvent {
            action_event_id: String::new(),
            action_id: format!("act_{suffix}"),
            raw_tool_use_id: None,
            input_fingerprint: None,
            ingest_seq: None,
            created_at: "2026-04-22T12:00:02Z".into(),
            team_id: Some(team.clone()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: Some(conv_id),
            top_level_task_id: Some(root_id.clone()),
            task_id: Some(root_id),
            parent_task_id: None,
            objective_id: None,
            agent_id: Some("lead".into()),
            agent_name: Some("Lead".into()),
            named_agent_type: Some("TeamArchitect".into()),
            tool_name: "file_read".into(),
            catalog_tool_id: Some("fn:files".into()),
            operation_name: Some("read".into()),
            phase: ActionPhase::Completed,
            status: Some("ok".into()),
            duration_ms: Some(10),
            error_kind: None,
            denial_reason: None,
            attempt_number: 1,
            redacted_input_preview: Some("in".into()),
            redacted_output_preview: Some("out".into()),
            debug_input_preview: None,
            debug_output_preview: None,
            input_bytes: Some(2),
            output_bytes: Some(3),
            redaction_applied: false,
            trace_id: None,
            span_id: None,
            metadata: json!({}),
        }
        .into_checked(512, false, 4096)
        .unwrap();
        assert_eq!(store.upsert_actions(vec![action.clone()]).await.unwrap(), 1);
        assert_eq!(store.upsert_actions(vec![action]).await.unwrap(), 0);

        // Backend-neutral span-stamping verification (C34, C39, C40, C47):
        // Verify batch-boundary invariance, reversed arrival order, two-team children-first vs
        // wrapper-first, and conflicting stamps via TelemetryStore::list_spans_for_trace.
        let summarize_trace = |spans: Vec<TelemetrySpan>| -> Vec<(
            String,
            VisibilityScope,
            Option<String>,
            Option<String>,
        )> {
            let mut rows: Vec<_> = spans
                .into_iter()
                .map(|s| {
                    (
                        s.span_id,
                        s.visibility_scope,
                        s.owner_canonical_user_id,
                        s.team_id,
                    )
                })
                .collect();
            rows.sort_by(|a, b| a.0.cmp(&b.0));
            rows
        };

        let team_a = format!("team_a_{}", &suffix[..6]);
        let team_b = format!("team_b_{}", &suffix[..6]);

        // 1. Single-team sequences: single-batch vs per-span vs reversed arrival order produce identical rows.
        for (label, build_seq) in [
            ("person_teamless_w", 0usize),
            ("system_teamless_w", 1usize),
            ("children_before_w", 2usize),
            ("agreeing_two_stamped", 3usize),
        ] {
            let mk_seq = |trace_id: &str| -> Vec<Checked<TelemetrySpan>> {
                match build_seq {
                    0 => vec![
                        bare_span(trace_id, "w", None, VisibilityScope::Person, Some("alice")),
                        bare_span(
                            trace_id,
                            "c1",
                            Some(&team_a),
                            VisibilityScope::PrivateUnowned,
                            None,
                        ),
                        bare_span(
                            trace_id,
                            "c2",
                            Some(&team_a),
                            VisibilityScope::PrivateUnowned,
                            None,
                        ),
                        bare_span(trace_id, "c3", None, VisibilityScope::PrivateUnowned, None),
                    ],
                    1 => vec![
                        bare_span(trace_id, "w", None, VisibilityScope::System, None),
                        bare_span(
                            trace_id,
                            "c1",
                            Some(&team_a),
                            VisibilityScope::PrivateUnowned,
                            None,
                        ),
                        bare_span(
                            trace_id,
                            "c2",
                            Some(&team_a),
                            VisibilityScope::PrivateUnowned,
                            None,
                        ),
                        bare_span(trace_id, "c3", None, VisibilityScope::PrivateUnowned, None),
                    ],
                    2 => vec![
                        bare_span(
                            trace_id,
                            "c1",
                            Some(&team_a),
                            VisibilityScope::PrivateUnowned,
                            None,
                        ),
                        bare_span(trace_id, "w", None, VisibilityScope::Person, Some("alice")),
                        bare_span(
                            trace_id,
                            "c2",
                            Some(&team_a),
                            VisibilityScope::PrivateUnowned,
                            None,
                        ),
                        bare_span(trace_id, "c3", None, VisibilityScope::PrivateUnowned, None),
                    ],
                    _ => vec![
                        bare_span(trace_id, "s1", None, VisibilityScope::Person, Some("alice")),
                        bare_span(
                            trace_id,
                            "s2",
                            Some(&team_a),
                            VisibilityScope::Person,
                            Some("alice"),
                        ),
                        bare_span(trace_id, "c1", None, VisibilityScope::PrivateUnowned, None),
                    ],
                }
                .into_iter()
                .map(|s| s.into_checked().unwrap())
                .collect()
            };

            let t_one = format!("tr_{label}_one_{suffix}");
            let t_each = format!("tr_{label}_each_{suffix}");
            let t_rev = format!("tr_{label}_rev_{suffix}");

            store.upsert_spans(mk_seq(&t_one)).await.unwrap();
            for s in mk_seq(&t_each) {
                store.upsert_spans(vec![s]).await.unwrap();
            }
            let mut rev = mk_seq(&t_rev);
            rev.reverse();
            for s in rev {
                store.upsert_spans(vec![s]).await.unwrap();
            }

            let rows_one = summarize_trace(store.list_spans_for_trace(t_one).await.unwrap());
            let rows_each = summarize_trace(store.list_spans_for_trace(t_each).await.unwrap());
            let rows_rev = summarize_trace(store.list_spans_for_trace(t_rev).await.unwrap());
            assert_eq!(rows_one, rows_each, "batching mismatch for {label}");
            assert_eq!(rows_one, rows_rev, "reversed-order mismatch for {label}");
            assert!(
                rows_one
                    .iter()
                    .all(|(_, vis, _, tm)| *vis != VisibilityScope::PrivateUnowned
                        && tm.as_deref() == Some(team_a.as_str())),
                "expected all spans visible with team_a for {label}: {rows_one:?}"
            );
        }

        // 2. Two-team children under team-less wrapper: wrapper-first == children-first (C39a).
        let t_wf = format!("tr_2team_wf_{suffix}");
        let t_cf = format!("tr_2team_cf_{suffix}");
        let wf_spans = vec![
            bare_span(&t_wf, "w", None, VisibilityScope::Person, Some("alice"))
                .into_checked()
                .unwrap(),
            bare_span(
                &t_wf,
                "c1",
                Some(&team_a),
                VisibilityScope::PrivateUnowned,
                None,
            )
            .into_checked()
            .unwrap(),
            bare_span(
                &t_wf,
                "c2",
                Some(&team_b),
                VisibilityScope::PrivateUnowned,
                None,
            )
            .into_checked()
            .unwrap(),
            bare_span(&t_wf, "c3", None, VisibilityScope::PrivateUnowned, None)
                .into_checked()
                .unwrap(),
        ];
        let cf_spans = vec![
            bare_span(
                &t_cf,
                "c1",
                Some(&team_a),
                VisibilityScope::PrivateUnowned,
                None,
            )
            .into_checked()
            .unwrap(),
            bare_span(
                &t_cf,
                "c2",
                Some(&team_b),
                VisibilityScope::PrivateUnowned,
                None,
            )
            .into_checked()
            .unwrap(),
            bare_span(&t_cf, "w", None, VisibilityScope::Person, Some("alice"))
                .into_checked()
                .unwrap(),
            bare_span(&t_cf, "c3", None, VisibilityScope::PrivateUnowned, None)
                .into_checked()
                .unwrap(),
        ];
        for s in wf_spans {
            store.upsert_spans(vec![s]).await.unwrap();
        }
        for s in cf_spans {
            store.upsert_spans(vec![s]).await.unwrap();
        }
        let rows_wf = summarize_trace(store.list_spans_for_trace(t_wf).await.unwrap());
        let rows_cf = summarize_trace(store.list_spans_for_trace(t_cf).await.unwrap());
        assert_eq!(rows_wf, rows_cf);
        assert_eq!(
            rows_wf,
            vec![
                (
                    "c1".into(),
                    VisibilityScope::Person,
                    Some("alice".into()),
                    Some(team_a.clone())
                ),
                (
                    "c2".into(),
                    VisibilityScope::PrivateUnowned,
                    None,
                    Some(team_b.clone())
                ),
                (
                    "c3".into(),
                    VisibilityScope::Person,
                    Some("alice".into()),
                    Some(team_a.clone())
                ),
                (
                    "w".into(),
                    VisibilityScope::Person,
                    Some("alice".into()),
                    Some(team_a.clone())
                ),
            ]
        );

        // 3. Conflicting explicit team stamps keep unstamped span private_unowned (C27, C31).
        let t_conf = format!("tr_conflict_{suffix}");
        store
            .upsert_spans(vec![
                bare_span(&t_conf, "s1", Some(&team_a), VisibilityScope::Team, None)
                    .into_checked()
                    .unwrap(),
                bare_span(&t_conf, "s2", Some(&team_b), VisibilityScope::Team, None)
                    .into_checked()
                    .unwrap(),
                bare_span(&t_conf, "s3", None, VisibilityScope::PrivateUnowned, None)
                    .into_checked()
                    .unwrap(),
            ])
            .await
            .unwrap();
        let rows_conf = summarize_trace(store.list_spans_for_trace(t_conf).await.unwrap());
        assert_eq!(
            rows_conf,
            vec![
                ("s1".into(), VisibilityScope::Team, None, Some(team_a)),
                ("s2".into(), VisibilityScope::Team, None, Some(team_b)),
                ("s3".into(), VisibilityScope::PrivateUnowned, None, None),
            ]
        );

        let max_seq = store.current_max_seq().await.unwrap();
        assert!(max_seq >= 5);
        let scope = TelemetryScope {
            scope_id: format!("scope_{suffix}"),
            name: "contract".into(),
            description: None,
            created_at: "2026-04-22T12:01:00Z".into(),
            created_by: Some("admin".into()),
            team_id: Some(team.clone()),
            through_sequence: max_seq,
            filters: json!({}),
        };
        store.create_scope(scope.clone()).await.unwrap();
        assert_eq!(
            store.get_scope(scope.scope_id.clone()).await.unwrap(),
            Some(scope)
        );

        // 4. Retention storage primitives across all 4 tables (C60 — runs on SQLite and live PG).
        let old_ts_1 = "2020-01-01T00:00:00+00:00";
        let old_ts_2 = "2020-01-02T00:00:00+00:00";
        let cutoff = "2020-02-01T00:00:00+00:00";
        let old_ev_1 = TaskActivityEvent {
            message_class: "task_activity_event".into(),
            activity_event_id: format!("ret_ev_1_{suffix}"),
            created_at: old_ts_1.into(),
            sequence: 1,
            team_id: Some(format!("ret_{}", &suffix[..6])),
            manager_agent_id: None,
            manager_name: None,
            top_level_task_id: None,
            task_id: None,
            parent_task_id: None,
            objective_id: None,
            objective_title: None,
            correlation_id: None,
            conversation_id: None,
            session_key: None,
            agent_id: None,
            agent_name: None,
            named_agent_type: None,
            activity_type: TaskActivityType::ToolPhase,
            stage: TaskActivityStage::Running,
            summary: "old".into(),
            detail: None,
            user_visible: true,
            trace_id: None,
            span_id: None,
            details: json!({}),
        };
        let mut old_ev_2 = old_ev_1.clone();
        old_ev_2.activity_event_id = format!("ret_ev_2_{suffix}");
        old_ev_2.created_at = old_ts_2.into();
        old_ev_2.sequence = 2;
        store
            .upsert_activity_events(vec![old_ev_1.clone(), old_ev_2.clone()])
            .await
            .unwrap();

        let mk_old_turn = |id: String, ts: &str| {
            TelemetryTurnRecord {
                turn_id: id,
                ingest_seq: None,
                created_at: ts.into(),
                team_id: None,
                owner_canonical_user_id: None,
                visibility_scope: VisibilityScope::System,
                conversation_id: None,
                top_level_task_id: None,
                task_id: None,
                parent_task_id: None,
                objective_id: None,
                schedule_id: None,
                agent_id: None,
                agent_name: None,
                named_agent_type: None,
                provider: None,
                model_id: None,
                usage_status: UsageStatus::Missing,
                input_tokens: None,
                output_tokens: None,
                total_tokens: None,
                cache_read_tokens: None,
                cache_write_tokens: None,
                reasoning_tokens: None,
                latency_ms: None,
                first_token_ms: None,
                cycle_count: None,
                tool_call_count: None,
                failover_occurred: false,
                failover_from_model: None,
                failover_to_model: None,
                failover_reason: None,
                outcome: None,
                error_kind: None,
                trace_id: None,
                span_id: None,
                metadata: json!({}),
            }
            .into_checked(512)
            .unwrap()
        };
        let t_old_1 = format!("ret_turn_1_{suffix}");
        let t_old_2 = format!("ret_turn_2_{suffix}");
        store
            .upsert_turns(vec![
                mk_old_turn(t_old_1.clone(), old_ts_1),
                mk_old_turn(t_old_2.clone(), old_ts_2),
            ])
            .await
            .unwrap();

        let mk_old_act = |id: String, ts: &str| {
            TelemetryActionEvent {
                action_event_id: String::new(),
                action_id: id,
                raw_tool_use_id: None,
                input_fingerprint: None,
                ingest_seq: None,
                created_at: ts.into(),
                team_id: None,
                owner_canonical_user_id: None,
                visibility_scope: VisibilityScope::System,
                conversation_id: None,
                top_level_task_id: None,
                task_id: None,
                parent_task_id: None,
                objective_id: None,
                agent_id: None,
                agent_name: None,
                named_agent_type: None,
                tool_name: "read".into(),
                catalog_tool_id: None,
                operation_name: None,
                phase: ActionPhase::Completed,
                status: None,
                duration_ms: None,
                error_kind: None,
                denial_reason: None,
                attempt_number: 1,
                redacted_input_preview: None,
                redacted_output_preview: None,
                debug_input_preview: None,
                debug_output_preview: None,
                input_bytes: None,
                output_bytes: None,
                redaction_applied: false,
                trace_id: None,
                span_id: None,
                metadata: json!({}),
            }
            .into_checked(512, false, 4096)
            .unwrap()
        };
        let a_old_1 = mk_old_act(format!("ret_act_1_{suffix}"), old_ts_1);
        let a_old_1_pk = a_old_1.inner().action_event_id.clone();
        let a_old_2 = mk_old_act(format!("ret_act_2_{suffix}"), old_ts_2);
        let a_old_2_pk = a_old_2.inner().action_event_id.clone();
        store.upsert_actions(vec![a_old_1, a_old_2]).await.unwrap();

        let mut sp1 = bare_span(
            &format!("ret_tr_{suffix}"),
            "s1",
            None,
            VisibilityScope::System,
            None,
        );
        sp1.created_at = old_ts_1.into();
        let mut sp2 = bare_span(
            &format!("ret_tr_{suffix}"),
            "s2",
            None,
            VisibilityScope::System,
            None,
        );
        sp2.created_at = old_ts_2.into();
        let sp1 = sp1.into_checked().unwrap();
        let sp2 = sp2.into_checked().unwrap();
        let sp1_pk = sp1.inner().span_row_id.clone();
        let sp2_pk = sp2.inner().span_row_id.clone();
        store.upsert_spans(vec![sp1, sp2]).await.unwrap();

        for (tbl, pk1, pk2) in [
            (
                RetentionTable::ActivityEvents,
                old_ev_1.activity_event_id,
                old_ev_2.activity_event_id,
            ),
            (RetentionTable::TelemetryTurns, t_old_1, t_old_2),
            (RetentionTable::TelemetryActions, a_old_1_pk, a_old_2_pk),
            (RetentionTable::TelemetrySpans, sp1_pk, sp2_pk),
        ] {
            let expired_before = store.count_expired_rows(tbl, cutoff.into()).await.unwrap();
            assert!(expired_before >= 2, "expected >=2 expired in {tbl:?}");
            let first = store
                .fetch_expired_pks(tbl, cutoff.into(), 1)
                .await
                .unwrap();
            assert_eq!(first.len(), 1);
            let fetched = store
                .fetch_expired_pks(tbl, cutoff.into(), 100)
                .await
                .unwrap();
            let pos1 = fetched
                .iter()
                .position(|id| id == &pk1)
                .expect("pk1 present");
            let pos2 = fetched
                .iter()
                .position(|id| id == &pk2)
                .expect("pk2 present");
            assert!(pos1 < pos2, "expected older pk1 before pk2 in {tbl:?}");
            let deleted = store.delete_rows_by_pks(tbl, vec![pk1, pk2]).await.unwrap();
            assert_eq!(deleted, 2);
            let oldest = store.oldest_row_timestamp(tbl).await.unwrap();
            assert!(oldest.is_some(), "recent rows must survive in {tbl:?}");
        }

        // 7. C70 & C73c: NUL bytes in previews/labels/ids/activity events store cleanly on both
        //    SQLite and PostgreSQL without 22021 errors; 32-bit sequence/attempt limits fail
        //    uniformly; team-less events match on distinct_teams across backends.
        let health_before = store.get_health().await.unwrap();
        let mut nul_ev = TaskActivityEvent {
            activity_event_id: format!("evt-nul\0-{suffix}"),
            message_class: "TaskActivityEvent".into(),
            created_at: "2026-04-22T12:15:00+00:00".into(),
            sequence: 100,
            team_id: None,
            manager_agent_id: None,
            manager_name: None,
            top_level_task_id: None,
            task_id: None,
            parent_task_id: None,
            objective_id: None,
            objective_title: None,
            correlation_id: None,
            conversation_id: None,
            session_key: None,
            agent_id: Some("ag\0-nul".into()),
            agent_name: Some("Agent\0Nul".into()),
            named_agent_type: None,
            activity_type: TaskActivityType::ToolPhase,
            stage: TaskActivityStage::Running,
            summary: "Summary\0with\0nul".into(),
            detail: Some("Detail\0nul".into()),
            user_visible: true,
            trace_id: None,
            span_id: None,
            details: json!({"k\0ey": "val\0ue"}),
        };
        assert_eq!(
            store
                .upsert_activity_events(vec![nul_ev.clone()])
                .await
                .unwrap(),
            1
        );
        let health_after = store.get_health().await.unwrap();
        assert!(
            health_after.distinct_teams >= 2,
            "team_id=None must count under COALESCE(team_id, '') on SQLite and PostgreSQL (got {})",
            health_after.distinct_teams
        );
        if health_before.distinct_teams == 1 {
            assert_eq!(health_after.distinct_teams, 2);
        }
        let mut bad_seq_ev = nul_ev.clone();
        bad_seq_ev.activity_event_id = format!("evt-bad-seq-{suffix}");
        bad_seq_ev.sequence = i64::from(i32::MAX) + 1;
        assert!(matches!(
            store.upsert_activity_events(vec![bad_seq_ev]).await,
            Err(StorageError::InvalidArgument(_))
        ));
        nul_ev.sanitize_and_validate().unwrap();
        assert!(!nul_ev.summary.contains('\0'));

        let nul_turn = TelemetryTurnRecord {
            turn_id: format!("turn-nul\0-{suffix}"),
            ingest_seq: None,
            created_at: "2026-04-22T12:15:01Z".into(),
            team_id: Some(team.clone()),
            owner_canonical_user_id: Some("alice\0".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: None,
            top_level_task_id: None,
            task_id: None,
            parent_task_id: None,
            objective_id: None,
            schedule_id: None,
            agent_id: None,
            agent_name: Some("Lead\0Name".into()),
            named_agent_type: None,
            provider: Some("anthropic".into()),
            model_id: Some("claude\0-sonnet".into()),
            usage_status: UsageStatus::Observed,
            input_tokens: Some(1),
            output_tokens: Some(1),
            total_tokens: Some(2),
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
            latency_ms: Some(1),
            first_token_ms: None,
            cycle_count: Some(1),
            tool_call_count: Some(0),
            failover_occurred: false,
            failover_from_model: None,
            failover_to_model: None,
            failover_reason: None,
            outcome: Some("ok".into()),
            error_kind: None,
            trace_id: None,
            span_id: None,
            metadata: json!({"note": "a\0b"}),
        }
        .into_checked(512)
        .unwrap();
        assert_eq!(store.upsert_turns(vec![nul_turn]).await.unwrap(), 1);

        let nul_action = TelemetryActionEvent {
            action_event_id: String::new(),
            action_id: format!("act-nul\0-{suffix}"),
            raw_tool_use_id: Some("tu\0-1".into()),
            input_fingerprint: None,
            ingest_seq: None,
            created_at: "2026-04-22T12:15:02Z".into(),
            team_id: Some(team.clone()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: None,
            top_level_task_id: None,
            task_id: None,
            parent_task_id: None,
            objective_id: None,
            agent_id: None,
            agent_name: None,
            named_agent_type: None,
            tool_name: "file_read\0".into(),
            catalog_tool_id: None,
            operation_name: None,
            phase: ActionPhase::Completed,
            status: Some("ok\0".into()),
            duration_ms: Some(1),
            error_kind: None,
            denial_reason: None,
            attempt_number: 1,
            redacted_input_preview: Some("in\0put".into()),
            redacted_output_preview: Some("PK\x03\x04\0\0binary".into()),
            debug_input_preview: None,
            debug_output_preview: None,
            input_bytes: Some(12),
            output_bytes: Some(12),
            redaction_applied: false,
            trace_id: None,
            span_id: None,
            metadata: json!({}),
        }
        .into_checked(512, false, 4096)
        .unwrap();
        assert!(
            !nul_action
                .inner()
                .redacted_output_preview
                .as_deref()
                .unwrap()
                .contains('\0')
        );
        assert_eq!(store.upsert_actions(vec![nul_action]).await.unwrap(), 1);

        let mut bad_attempt_action = TelemetryActionEvent {
            action_event_id: String::new(),
            action_id: format!("act-bad-att-{suffix}"),
            raw_tool_use_id: None,
            input_fingerprint: None,
            ingest_seq: None,
            created_at: "2026-04-22T12:15:02Z".into(),
            team_id: Some(team.clone()),
            owner_canonical_user_id: None,
            visibility_scope: VisibilityScope::Team,
            conversation_id: None,
            top_level_task_id: None,
            task_id: None,
            parent_task_id: None,
            objective_id: None,
            agent_id: None,
            agent_name: None,
            named_agent_type: None,
            tool_name: "file_read".into(),
            catalog_tool_id: None,
            operation_name: None,
            phase: ActionPhase::Completed,
            status: None,
            duration_ms: None,
            error_kind: None,
            denial_reason: None,
            attempt_number: (i32::MAX as u32) + 1,
            redacted_input_preview: None,
            redacted_output_preview: None,
            debug_input_preview: None,
            debug_output_preview: None,
            input_bytes: None,
            output_bytes: None,
            redaction_applied: false,
            trace_id: None,
            span_id: None,
            metadata: json!({}),
        };
        assert!(
            bad_attempt_action
                .normalize_and_validate(512, false, 4096)
                .is_err()
        );

        let mut nul_span = bare_span(
            &format!("tr-nul\0-{suffix}"),
            "sp-nul\0",
            Some(&team),
            VisibilityScope::System,
            None,
        );
        nul_span.name = "span\0name".into();
        nul_span.status_message = Some("err\0msg".into());
        let nul_span_checked = nul_span.into_checked().unwrap();
        assert!(!nul_span_checked.inner().name.contains('\0'));
        assert_eq!(store.upsert_spans(vec![nul_span_checked]).await.unwrap(), 1);

        // 8. CP7: list_turns / list_actions / list_spans / table_row_counts / SQL visibility
        //    filters (All, NoPrivateUnowned, PersonOrShared) + analytics parity on SQLite & Postgres!
        let vis_team = format!("team_vis_{suffix}");
        let ts_vis = "2026-04-22T14:00:00Z";
        let mk_vis_turn = |id: &str, vis: VisibilityScope, owner: Option<&str>| {
            TelemetryTurnRecord {
                turn_id: format!("{id}_{suffix}"),
                ingest_seq: None,
                created_at: ts_vis.into(),
                team_id: Some(vis_team.clone()),
                owner_canonical_user_id: owner.map(ToString::to_string),
                visibility_scope: vis,
                conversation_id: Some(format!("conv_{id}")),
                top_level_task_id: Some(format!("root_{id}")),
                task_id: Some(format!("task_{id}")),
                parent_task_id: None,
                objective_id: None,
                schedule_id: None,
                agent_id: Some("ag_1".into()),
                agent_name: Some("Worker-1".into()),
                named_agent_type: Some("ResearchAgent".into()),
                provider: Some("anthropic".into()),
                model_id: Some("claude-sonnet-4".into()),
                usage_status: UsageStatus::Observed,
                input_tokens: Some(100),
                output_tokens: Some(40),
                total_tokens: Some(140),
                cache_read_tokens: None,
                cache_write_tokens: None,
                reasoning_tokens: None,
                latency_ms: Some(250),
                first_token_ms: Some(60),
                cycle_count: Some(1),
                tool_call_count: Some(1),
                failover_occurred: false,
                failover_from_model: None,
                failover_to_model: None,
                failover_reason: None,
                outcome: Some("completed".into()),
                error_kind: None,
                trace_id: Some(format!("tr_{id}_{suffix}")),
                span_id: Some(format!("sp_{id}")),
                metadata: json!({}),
            }
            .into_checked(512)
            .unwrap()
        };
        store
            .upsert_turns(vec![
                mk_vis_turn("alice", VisibilityScope::Person, Some("alice")),
                mk_vis_turn("bob", VisibilityScope::Person, Some("bob")),
                mk_vis_turn("team", VisibilityScope::Team, None),
                mk_vis_turn("priv", VisibilityScope::PrivateUnowned, None),
            ])
            .await
            .unwrap();

        let all_turns = store
            .list_turns(TelemetryQueryFilter {
                team_id: Some(vis_team.clone()),
                visibility: TelemetryVisibilityFilter::All,
                ..TelemetryQueryFilter::default()
            })
            .await
            .unwrap();
        assert_eq!(all_turns.len(), 4);

        let no_priv_turns = store
            .list_turns(TelemetryQueryFilter {
                team_id: Some(vis_team.clone()),
                visibility: TelemetryVisibilityFilter::NoPrivateUnowned,
                ..TelemetryQueryFilter::default()
            })
            .await
            .unwrap();
        assert_eq!(no_priv_turns.len(), 3);
        assert!(
            no_priv_turns
                .iter()
                .all(|t| t.visibility_scope != VisibilityScope::PrivateUnowned)
        );

        let alice_turns = store
            .list_turns(TelemetryQueryFilter {
                team_id: Some(vis_team.clone()),
                visibility: TelemetryVisibilityFilter::PersonOrShared {
                    owner_canonical_user_id: "alice".into(),
                },
                ..TelemetryQueryFilter::default()
            })
            .await
            .unwrap();
        assert_eq!(alice_turns.len(), 2); // alice + team (NO bob, NO private_unowned!)
        assert!(
            alice_turns
                .iter()
                .all(|t| t.owner_canonical_user_id.as_deref() != Some("bob")
                    && t.visibility_scope != VisibilityScope::PrivateUnowned)
        );

        let counts = store.table_row_counts().await.unwrap();
        assert!(counts.telemetry_turns >= 4);
        assert!(counts.current_seq > 0);

        // C102: Colliding action_ids across two teams in the same database MUST stay strictly
        // isolated in list_actions_grouped (second query enforces team_id).
        let shared_action_id = format!("colliding_act_{}", uuid::Uuid::new_v4().simple());
        let team_a = format!("team_a_{}", uuid::Uuid::new_v4().simple());
        let team_b = format!("team_b_{}", uuid::Uuid::new_v4().simple());
        let mk_team_act = |team: &str, phase: ActionPhase, preview: &str| {
            TelemetryActionEvent {
                action_event_id: String::new(),
                ingest_seq: None,
                action_id: shared_action_id.clone(),
                attempt_number: 1,
                created_at: "2026-04-22T12:00:00Z".into(),
                team_id: Some(team.into()),
                agent_id: Some("worker_1".into()),
                agent_name: Some("Worker".into()),
                named_agent_type: Some("Researcher".into()),
                task_id: Some(format!("task_{team}")),
                top_level_task_id: Some(format!("root_{team}")),
                parent_task_id: None,
                objective_id: None,
                conversation_id: None,
                owner_canonical_user_id: Some("alice".into()),
                visibility_scope: VisibilityScope::Person,
                trace_id: None,
                span_id: None,
                tool_name: "web_search".into(),
                catalog_tool_id: None,
                operation_name: Some("search".into()),
                phase,
                status: Some(phase.as_str().into()),
                duration_ms: Some(25),
                error_kind: None,
                denial_reason: None,
                raw_tool_use_id: None,
                input_fingerprint: None,
                redacted_input_preview: Some(preview.into()),
                redacted_output_preview: None,
                debug_input_preview: None,
                debug_output_preview: None,
                input_bytes: Some(10),
                output_bytes: None,
                redaction_applied: false,
                metadata: json!({}),
            }
            .into_checked(512, false, 4096)
            .unwrap()
        };
        store
            .upsert_actions(vec![
                mk_team_act(&team_a, ActionPhase::Started, "team_a_only_preview"),
                mk_team_act(&team_b, ActionPhase::Completed, "TEAM_B_SECRET_PREVIEW"),
            ])
            .await
            .unwrap();

        let team_a_events = store
            .list_actions_grouped(
                TelemetryQueryFilter {
                    team_id: Some(team_a.clone()),
                    visibility: TelemetryVisibilityFilter::All,
                    ..TelemetryQueryFilter::default()
                },
                50,
            )
            .await
            .unwrap();
        assert_eq!(team_a_events.len(), 1);
        assert_eq!(team_a_events[0].team_id.as_deref(), Some(team_a.as_str()));
        assert_eq!(team_a_events[0].phase, ActionPhase::Started);
        assert_eq!(
            team_a_events[0].redacted_input_preview.as_deref(),
            Some("team_a_only_preview")
        );
    }

    #[test]
    fn parse_span_json_fields_reports_corrupt_and_mistyped_columns() {
        let (a, e, r, replaced) = parse_span_json_fields(
            "t:s",
            r#"{"k":1}"#,
            r#"[{"name":"exception"}]"#,
            r#"{"s":1}"#,
        );
        assert!(replaced.is_empty());
        assert_eq!(a["k"], json!(1));
        assert_eq!(e.len(), 1);
        assert_eq!(r["s"], json!(1));

        let (a2, e2, r2, replaced2) =
            parse_span_json_fields("t:bad", "{truncated", r#"{"not":"array"}"#, "[1,2]");
        assert_eq!(
            replaced2,
            vec!["attributes_json", "events_json", "resource_json"]
        );
        assert_eq!(a2, json!({}));
        assert!(e2.is_empty());
        assert_eq!(r2, json!({}));
    }

    #[tokio::test]
    async fn shared_store_contract_suite_passes_on_sqlite() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = ResolvedStorageConfig::Sqlite {
            path: dir.path().join("contract.db"),
        };
        let store = TelemetryStore::open_rw(&cfg).await.unwrap();
        run_shared_store_contract_suite(&store).await;
    }
}

//! Backend-neutral telemetry analytics engine with exact SQL aggregations and strict audience
//! visibility isolation (C05, C06, C07, C91, C94, C95, C97, C98, C100).
//!
//! Shared by HTTP query APIs (`http.rs`), operator CLI (`cli.rs`), and upgraded web dashboards:
//! - Exact SQL `GROUP BY` aggregations on both SQLite and PostgreSQL for turn counts, token sums,
//!   usage coverage, failovers, correlated action outcomes (latest attempt per `action_id`), and
//!   span/trace counts so 7-day totals are accurate at any volume (C94).
//! - Percentiles, retries, and skill candidates use a bounded sample (`MAX_PERCENTILE_SAMPLE = 5_000`)
//!   and explicitly set `percentiles_sampled: bool` when the sample cap is reached.
//! - Whole-action-group fetching (`list_actions_grouped`) ensures no correlated action is split at
//!   a row-limit boundary.
//! - Frozen-upper-bound analysis scopes (`COALESCE(ingest_seq, 0) <= through_sequence`) capture
//!   per-table lower bounds at scope creation (`_scope_lower_bounds`) so `retention_aged_out` is
//!   false on fresh stores and true if and only if retention deleted rows from the scope or live
//!   window (C07, C97).
//! - Strict `since`/`until` RFC 3339 or `YYYY-MM-DD` UTC normalization and strict `group_by`
//!   validation (returning `400 Bad Request` for unparseable values, C100).

use crate::models::{
    ActionPhase, TaskActivityEvent, TelemetryActionEvent, TelemetryScope, TelemetrySpan,
    TelemetryTurnRecord, UsageStatus, VisibilityScope,
};
use crate::storage::{
    RecentEventsFilter, RetentionTable, SqlUsageGroupRow, StorageError, TelemetryQueryFilter,
    TelemetryStore, TelemetryVisibilityFilter, UsageGroupBy,
};
use chrono::{DateTime, Duration as ChronoDuration, NaiveDate, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

/// Default lookback window when neither `since`, `scope_id`, nor a specific entity filter is set.
pub const DEFAULT_ANALYTICS_WINDOW_DAYS: i64 = 7;
/// Default list limit returned by query endpoints.
pub const DEFAULT_QUERY_LIMIT: usize = 200;
/// Maximum list limit returned by query endpoints.
pub const MAX_QUERY_LIMIT: usize = 1_000;
/// Bounded sample size used for latency percentiles, retries, and skill candidates (exact counts
/// and token sums always run in SQL without any row cap, C94).
pub const MAX_ANALYTICS_ROWS: usize = 5_000;
/// Reserved key inside `TelemetryScope.filters` recording per-table lower bounds at scope creation (C97).
pub const SCOPE_LOWER_BOUNDS_KEY: &str = "_scope_lower_bounds";

/// Strict audience lens determining both SQL visibility filtering and per-row field projection (C05, C95).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudienceView {
    Admin { include_debug: bool },
    User,
    Person { owner: String },
    System,
}

impl AudienceView {
    pub fn visibility_filter(&self) -> TelemetryVisibilityFilter {
        match self {
            Self::Admin { .. } => TelemetryVisibilityFilter::All,
            Self::User | Self::System => TelemetryVisibilityFilter::NoPrivateUnowned,
            Self::Person { owner } => TelemetryVisibilityFilter::PersonOrShared {
                owner_canonical_user_id: owner.clone(),
            },
        }
    }

    /// Free text (`denial_reason`, `failover_reason`, `metadata`, span `status_message`),
    /// `redacted_*_preview`, and `input_fingerprint` (C05, C91(4)).
    pub fn allows_free_text(&self, scope: VisibilityScope, owner: Option<&str>) -> bool {
        match self {
            Self::Admin { .. } => true,
            Self::Person { owner: expected } => {
                scope == VisibilityScope::Person && owner == Some(expected.as_str())
            }
            Self::User | Self::System => false,
        }
    }

    /// Admin opt-in 4 KB secret-redacted debug previews (never exposed to User, Person, or System).
    pub fn allows_debug_preview(&self) -> bool {
        matches!(
            self,
            Self::Admin {
                include_debug: true
            }
        )
    }

    /// Person/conversation identifiers (`owner_canonical_user_id`, `conversation_id`).
    pub fn allows_identity_fields(&self, scope: VisibilityScope, owner: Option<&str>) -> bool {
        match self {
            Self::Admin { .. } => true,
            Self::Person { owner: expected } => {
                scope == VisibilityScope::Person && owner == Some(expected.as_str())
            }
            Self::User | Self::System => false,
        }
    }
}

/// Analytics error distinguishing bad caller input / missing scopes from storage errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnalyticsError {
    BadRequest(String),
    NotFound(String),
    Storage(StorageError),
}

impl fmt::Display for AnalyticsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadRequest(msg) => write!(f, "{msg}"),
            Self::NotFound(msg) => write!(f, "{msg}"),
            Self::Storage(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for AnalyticsError {}

impl From<StorageError> for AnalyticsError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

/// Parse `since` or `until` as RFC 3339 (converting any offset to canonical stored UTC micros
/// format `YYYY-MM-DDTHH:MM:SS.uuuuuu+00:00`, matching `models.rs`) or `YYYY-MM-DD` (start-of-day
/// for `since`, inclusive end-of-day for `until`), refusing invalid text (C100(2)).
pub fn parse_time_bound(raw: &str, is_until: bool) -> Result<String, AnalyticsError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AnalyticsError::BadRequest(
            "Time bound parameter must not be empty.".into(),
        ));
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt
            .with_timezone(&Utc)
            .to_rfc3339_opts(SecondsFormat::Micros, false));
    }
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        let dt = if is_until {
            date.and_hms_micro_opt(23, 59, 59, 999_999)
                .expect("valid end-of-day time")
                .and_utc()
        } else {
            date.and_hms_opt(0, 0, 0)
                .expect("valid start-of-day time")
                .and_utc()
        };
        return Ok(dt.to_rfc3339_opts(SecondsFormat::Micros, false));
    }
    let label = if is_until { "until" } else { "since" };
    Err(AnalyticsError::BadRequest(format!(
        "Invalid '{label}' timestamp '{trimmed}'. Use RFC 3339 (e.g. 2026-04-22T12:00:00Z) or YYYY-MM-DD."
    )))
}

/// Strictly parse `group_by` and enforce system-agent aggregate-only dimensions (C95, C100(2)).
pub fn parse_usage_group_by(
    raw: Option<&str>,
    audience: &AudienceView,
) -> Result<UsageGroupBy, AnalyticsError> {
    let parsed = match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => UsageGroupBy::Model,
        Some(val) => match val.to_ascii_lowercase().as_str() {
            "model" => UsageGroupBy::Model,
            "provider" => UsageGroupBy::Provider,
            "agent" => UsageGroupBy::Agent,
            "agent_type" | "named_agent_type" => UsageGroupBy::AgentType,
            "task" => UsageGroupBy::Task,
            "objective" => UsageGroupBy::Objective,
            "schedule" => UsageGroupBy::Schedule,
            "day" | "date" => UsageGroupBy::Day,
            other => {
                return Err(AnalyticsError::BadRequest(format!(
                    "Invalid group_by '{other}'. Expected one of: model, provider, agent, agent_type, task, objective, schedule, day."
                )));
            }
        },
    };
    if matches!(audience, AudienceView::System)
        && matches!(
            parsed,
            UsageGroupBy::Task
                | UsageGroupBy::Agent
                | UsageGroupBy::Objective
                | UsageGroupBy::Schedule
        )
    {
        return Err(AnalyticsError::BadRequest(format!(
            "group_by='{}' is not permitted on system-agent telemetry endpoints; use model, provider, agent_type, or day.",
            parsed.as_str()
        )));
    }
    Ok(parsed)
}

/// Capture per-table oldest timestamps for `team_id` (optionally conditioned on the scope's
/// normalized `since` bound) at scope creation so later queries detect whether retention has
/// actually aged out rows inside that saved scope (C97, C101).
pub async fn capture_scope_lower_bounds(
    store: &TelemetryStore,
    team_id: Option<&str>,
    since: Option<&str>,
) -> Result<Map<String, Value>, StorageError> {
    let mut bounds = Map::new();
    let team = team_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let since_opt = since
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    for table in RetentionTable::ALL {
        let oldest = store
            .oldest_row_timestamp_for_team(table, team.clone(), since_opt.clone())
            .await?;
        bounds.insert(
            table.table_name().to_string(),
            oldest.map(Value::String).unwrap_or(Value::Null),
        );
    }
    Ok(bounds)
}

/// Common query parameters for analytics endpoints and CLI subcommands.
#[derive(Debug, Clone, Default)]
pub struct AnalyticsRequest {
    pub team_id: Option<String>,
    pub since: Option<String>,
    pub until: Option<String>,
    pub scope_id: Option<String>,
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
    pub group_by: Option<String>,
    pub limit: Option<usize>,
    /// Optional latest live retention cutoff from `retention_run_activity_collector.json` (C97).
    pub live_retention_cutoff: Option<String>,
}

/// Metadata documenting the effective time window, frozen upper bound, and retention coverage (C07, C97).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalyticsScopeMetadata {
    pub scope_id: Option<String>,
    pub scope_name: Option<String>,
    pub through_sequence: Option<i64>,
    pub since: Option<String>,
    pub until: Option<String>,
    pub oldest_retained_created_at: Option<String>,
    pub retention_aged_out: bool,
    pub truncated: bool,
    pub percentiles_sampled: bool,
    pub upper_bound_guarantee: String,
}

#[derive(Debug, Clone)]
pub struct ResolvedWindow {
    pub filter: TelemetryQueryFilter,
    pub scope: Option<TelemetryScope>,
    pub meta: AnalyticsScopeMetadata,
    pub result_limit: usize,
}

fn clean_opt(value: Option<String>) -> Option<String> {
    value
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Resolve scope watermarks, normalized UTC `since`/`until` bounds, team consistency, and exact
/// `retention_aged_out` status (C07, C97, C100).
pub async fn resolve_analytics_window(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<ResolvedWindow, AnalyticsError> {
    let mut team_id = clean_opt(req.team_id.clone());
    let mut since = match clean_opt(req.since.clone()) {
        Some(raw) => Some(parse_time_bound(&raw, false)?),
        None => None,
    };
    let mut until = match clean_opt(req.until.clone()) {
        Some(raw) => Some(parse_time_bound(&raw, true)?),
        None => None,
    };
    let mut through_sequence = req.through_sequence;
    let mut task_id = clean_opt(req.task_id.clone());
    let mut top_level_task_id = clean_opt(req.top_level_task_id.clone());
    let mut conversation_id = if matches!(audience, AudienceView::System | AudienceView::User) {
        None
    } else {
        clean_opt(req.conversation_id.clone())
    };
    let mut agent_id = clean_opt(req.agent_id.clone());
    let mut named_agent_type = clean_opt(req.named_agent_type.clone());
    let mut provider = clean_opt(req.provider.clone());
    let mut model_id = clean_opt(req.model_id.clone());
    let mut tool_name = clean_opt(req.tool_name.clone());
    let action_id = clean_opt(req.action_id.clone());
    let trace_id = clean_opt(req.trace_id.clone());

    let mut resolved_scope: Option<TelemetryScope> = None;
    let mut scope_saved_since: Option<String> = None;
    if let Some(scope_id) = clean_opt(req.scope_id.clone()) {
        let scope = store.get_scope(scope_id.clone()).await?.ok_or_else(|| {
            AnalyticsError::NotFound(format!("Unknown telemetry scope: {scope_id}"))
        })?;
        if let (Some(req_team), Some(scope_team)) = (&team_id, &scope.team_id)
            && req_team != scope_team
        {
            return Err(AnalyticsError::BadRequest(format!(
                "Requested team_id '{req_team}' does not match scope team_id '{scope_team}'."
            )));
        }
        if team_id.is_none() {
            team_id = scope.team_id.clone();
        }
        through_sequence = Some(match through_sequence {
            Some(explicit) => explicit.min(scope.through_sequence),
            None => scope.through_sequence,
        });
        if let Some(obj) = scope.filters.as_object() {
            let take_str = |key: &str| {
                obj.get(key)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
            };
            if let Some(raw_since) = take_str("since") {
                let norm = parse_time_bound(&raw_since, false)?;
                scope_saved_since = Some(norm.clone());
                if since.is_none() {
                    since = Some(norm);
                }
            }
            if until.is_none()
                && let Some(raw_until) = take_str("until")
            {
                until = Some(parse_time_bound(&raw_until, true)?);
            }
            if task_id.is_none() {
                task_id = take_str("task_id");
            }
            if top_level_task_id.is_none() {
                top_level_task_id = take_str("top_level_task_id");
            }
            if conversation_id.is_none()
                && !matches!(audience, AudienceView::System | AudienceView::User)
            {
                conversation_id = take_str("conversation_id");
            }
            if agent_id.is_none() {
                agent_id = take_str("agent_id");
            }
            if named_agent_type.is_none() {
                named_agent_type = take_str("named_agent_type");
            }
            if provider.is_none() {
                provider = take_str("provider");
            }
            if model_id.is_none() {
                model_id = take_str("model_id");
            }
            if tool_name.is_none() {
                tool_name = take_str("tool_name");
            }
        }
        resolved_scope = Some(scope);
    }

    if matches!(audience, AudienceView::System)
        && (task_id.is_some()
            || top_level_task_id.is_some()
            || agent_id.is_some()
            || trace_id.is_some()
            || action_id.is_some()
            || conversation_id.is_some())
    {
        return Err(AnalyticsError::BadRequest(
            "Entity-level filters (task_id, top_level_task_id, agent_id, trace_id, action_id, conversation_id) are not permitted for system-agent telemetry queries.".into(),
        ));
    }

    if let (Some(s), Some(u)) = (&since, &until)
        && s > u
    {
        return Err(AnalyticsError::BadRequest(
            "'since' timestamp must not be later than 'until' timestamp.".into(),
        ));
    }

    let has_specific_entity = task_id.is_some()
        || top_level_task_id.is_some()
        || conversation_id.is_some()
        || trace_id.is_some()
        || action_id.is_some()
        || resolved_scope.is_some();
    if since.is_none() && !has_specific_entity {
        let default_since = Utc::now() - ChronoDuration::days(DEFAULT_ANALYTICS_WINDOW_DAYS);
        since = Some(default_since.to_rfc3339_opts(SecondsFormat::Micros, false));
    }

    // Per-table oldest retained timestamps scoped to this team. For saved scopes, condition on
    // the scope's OWN saved `filters.since` (NOT a narrower query-time `--since`, C101 & C107)
    // so narrowing `--since` on an undeleted scope never falsely reports `retention_aged_out`.
    let oldest_check_since = if resolved_scope.is_some() {
        scope_saved_since.clone()
    } else {
        None
    };
    let mut current_oldest_by_table: HashMap<&'static str, Option<String>> = HashMap::new();
    let mut oldest_retained: Option<String> = None;
    for table in RetentionTable::ALL {
        let ts_opt = store
            .oldest_row_timestamp_for_team(table, team_id.clone(), oldest_check_since.clone())
            .await?;
        if let Some(ref ts) = ts_opt {
            oldest_retained = match oldest_retained {
                None => Some(ts.clone()),
                Some(cur) if ts < &cur => Some(ts.clone()),
                Some(cur) => Some(cur),
            };
        }
        current_oldest_by_table.insert(table.table_name(), ts_opt);
    }

    // C97, C101 & C107: Accurate retention_aged_out detection.
    // - Saved scope: compare each table's current oldest row (>= scope's saved `filters.since`)
    //   against `_scope_lower_bounds`. If no rows inside the scope were deleted, `cur == recorded`
    //   and `retention_aged_out` stays `false` even when the caller narrows query-time `--since`.
    //   If older rows were deleted AND the caller narrowed `--since`, only flag aged-out when
    //   the remaining oldest row moved past the caller's `--since` (or all rows are gone).
    // - Live window: aged out iff the collector's last live retention cutoff is strictly newer
    //   than `since`. A fresh store where retention never deleted rows always reports `false`.
    let retention_aged_out = if let Some(ref scope) = resolved_scope {
        if let Some(bounds) = scope
            .filters
            .get(SCOPE_LOWER_BOUNDS_KEY)
            .and_then(Value::as_object)
        {
            RetentionTable::ALL.iter().any(|table| {
                let tbl = table.table_name();
                let Some(recorded) = bounds.get(tbl).and_then(Value::as_str) else {
                    return false;
                };
                match current_oldest_by_table.get(tbl).and_then(|o| o.as_deref()) {
                    None => true, // Rows that existed inside the scope are now completely gone.
                    Some(cur) => {
                        if cur <= recorded {
                            // Zero rows inside the saved scope have been deleted!
                            false
                        } else if let Some(q_since) = since.as_deref() {
                            // Some early rows in the scope were pruned; flag only if pruning
                            // actually crossed into the caller's queried window.
                            cur > q_since
                        } else {
                            true
                        }
                    }
                }
            })
        } else {
            // Fallback for scopes created without `_scope_lower_bounds`: use live retention cutoff.
            match (
                req.live_retention_cutoff.as_deref(),
                since.as_deref().or(Some(scope.created_at.as_str())),
            ) {
                (Some(cutoff), Some(lower)) => cutoff > lower,
                _ => false,
            }
        }
    } else {
        match (req.live_retention_cutoff.as_deref(), since.as_deref()) {
            (Some(cutoff), Some(lower)) => cutoff > lower,
            _ => false,
        }
    };

    let result_limit = req
        .limit
        .unwrap_or(DEFAULT_QUERY_LIMIT)
        .clamp(1, MAX_QUERY_LIMIT);

    let filter = TelemetryQueryFilter {
        team_id,
        visibility: audience.visibility_filter(),
        since: since.clone(),
        until: until.clone(),
        through_sequence,
        task_id,
        top_level_task_id,
        conversation_id,
        agent_id,
        named_agent_type,
        provider,
        model_id,
        tool_name,
        action_id,
        trace_id,
        limit: MAX_ANALYTICS_ROWS,
    };

    let meta = AnalyticsScopeMetadata {
        scope_id: resolved_scope.as_ref().map(|s| s.scope_id.clone()),
        scope_name: resolved_scope.as_ref().map(|s| s.name.clone()),
        through_sequence,
        since,
        until,
        oldest_retained_created_at: oldest_retained,
        retention_aged_out,
        truncated: false,
        percentiles_sampled: false,
        upper_bound_guarantee: if through_sequence.is_some() {
            "frozen_upper_bound".to_string()
        } else {
            "live".to_string()
        },
    };

    Ok(ResolvedWindow {
        filter,
        scope: resolved_scope,
        meta,
        result_limit,
    })
}

/// Audience-projected turn record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectedTurn {
    pub turn_id: String,
    pub ingest_seq: Option<i64>,
    pub created_at: String,
    pub team_id: Option<String>,
    pub owner_canonical_user_id: Option<String>,
    pub visibility_scope: VisibilityScope,
    pub conversation_id: Option<String>,
    pub top_level_task_id: Option<String>,
    pub task_id: Option<String>,
    pub parent_task_id: Option<String>,
    pub objective_id: Option<String>,
    pub schedule_id: Option<String>,
    pub agent_id: Option<String>,
    pub agent_name: Option<String>,
    pub named_agent_type: Option<String>,
    pub provider: Option<String>,
    pub model_id: Option<String>,
    pub usage_status: UsageStatus,
    pub input_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub total_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub reasoning_tokens: Option<i64>,
    pub latency_ms: Option<i64>,
    pub first_token_ms: Option<i64>,
    pub cycle_count: Option<i64>,
    pub tool_call_count: Option<i64>,
    pub failover_occurred: bool,
    pub failover_from_model: Option<String>,
    pub failover_to_model: Option<String>,
    pub failover_reason: Option<String>,
    pub outcome: Option<String>,
    pub error_kind: Option<String>,
    pub trace_id: Option<String>,
    pub span_id: Option<String>,
    pub metadata: Option<Value>,
}

pub fn project_turn(turn: &TelemetryTurnRecord, audience: &AudienceView) -> ProjectedTurn {
    let allow_free = audience.allows_free_text(
        turn.visibility_scope,
        turn.owner_canonical_user_id.as_deref(),
    );
    let allow_id = audience.allows_identity_fields(
        turn.visibility_scope,
        turn.owner_canonical_user_id.as_deref(),
    );
    ProjectedTurn {
        turn_id: turn.turn_id.clone(),
        ingest_seq: turn.ingest_seq,
        created_at: turn.created_at.clone(),
        team_id: turn.team_id.clone(),
        owner_canonical_user_id: if allow_id {
            turn.owner_canonical_user_id.clone()
        } else {
            None
        },
        visibility_scope: turn.visibility_scope,
        conversation_id: if allow_id {
            turn.conversation_id.clone()
        } else {
            None
        },
        top_level_task_id: turn.top_level_task_id.clone(),
        task_id: turn.task_id.clone(),
        parent_task_id: turn.parent_task_id.clone(),
        objective_id: turn.objective_id.clone(),
        schedule_id: turn.schedule_id.clone(),
        agent_id: turn.agent_id.clone(),
        agent_name: turn.agent_name.clone(),
        named_agent_type: turn.named_agent_type.clone(),
        provider: turn.provider.clone(),
        model_id: turn.model_id.clone(),
        usage_status: turn.usage_status,
        input_tokens: turn.input_tokens,
        output_tokens: turn.output_tokens,
        total_tokens: turn.total_tokens,
        cache_read_tokens: turn.cache_read_tokens,
        cache_write_tokens: turn.cache_write_tokens,
        reasoning_tokens: turn.reasoning_tokens,
        latency_ms: turn.latency_ms,
        first_token_ms: turn.first_token_ms,
        cycle_count: turn.cycle_count,
        tool_call_count: turn.tool_call_count,
        failover_occurred: turn.failover_occurred,
        failover_from_model: turn.failover_from_model.clone(),
        failover_to_model: turn.failover_to_model.clone(),
        failover_reason: if allow_free {
            turn.failover_reason.clone()
        } else {
            None
        },
        outcome: turn.outcome.clone(),
        error_kind: turn.error_kind.clone(),
        trace_id: turn.trace_id.clone(),
        span_id: turn.span_id.clone(),
        metadata: if allow_free {
            Some(turn.metadata.clone())
        } else {
            None
        },
    }
}

/// Correlated view of one tool call across all its lifecycle phases and attempts (C06, C07, C91, C100).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorrelatedAction {
    pub action_id: String,
    pub raw_tool_use_id: Option<String>,
    pub input_fingerprint: Option<String>,
    pub team_id: Option<String>,
    pub owner_canonical_user_id: Option<String>,
    pub visibility_scope: VisibilityScope,
    pub conversation_id: Option<String>,
    pub top_level_task_id: Option<String>,
    pub task_id: Option<String>,
    pub parent_task_id: Option<String>,
    pub objective_id: Option<String>,
    pub agent_id: Option<String>,
    pub agent_name: Option<String>,
    pub named_agent_type: Option<String>,
    pub tool_name: String,
    pub catalog_tool_id: Option<String>,
    pub operation_name: Option<String>,
    pub final_status: String,
    pub final_phase: ActionPhase,
    pub phases: Vec<ActionPhase>,
    pub attempt_count: u32,
    pub started_at: String,
    pub ended_at: Option<String>,
    pub duration_ms: Option<i64>,
    pub error_kind: Option<String>,
    pub denial_reason: Option<String>,
    pub is_retry: bool,
    pub retry_of_action_id: Option<String>,
    pub redacted_input_preview: Option<String>,
    pub redacted_output_preview: Option<String>,
    pub debug_input_preview: Option<String>,
    pub debug_output_preview: Option<String>,
    pub input_bytes: Option<i64>,
    pub output_bytes: Option<i64>,
    pub redaction_applied: bool,
    pub trace_id: Option<String>,
    pub span_id: Option<String>,
    pub metadata: Option<Value>,
}

struct RawCorrelatedAction {
    action: CorrelatedAction,
    raw_fingerprint: Option<String>,
    latest_seq: i64,
}

/// Correlate raw `TelemetryActionEvent` rows into unified per-call actions with retry detection
/// (clearing prior failures on completion, C100(4)), highest-attempt terminal resolution (C100(3)),
/// and frozen-upper-bound `"unresolved_at_freeze"` classification (C06, C07, C91).
pub fn correlate_actions(
    events: &[TelemetryActionEvent],
    audience: &AudienceView,
    frozen: bool,
) -> Vec<CorrelatedAction> {
    let mut by_action: HashMap<&str, Vec<&TelemetryActionEvent>> = HashMap::new();
    for ev in events {
        by_action.entry(ev.action_id.as_str()).or_default().push(ev);
    }

    let mut correlated: Vec<RawCorrelatedAction> = Vec::with_capacity(by_action.len());
    for (action_id, mut group) in by_action {
        group.sort_by(|a, b| {
            a.attempt_number
                .cmp(&b.attempt_number)
                .then_with(|| a.created_at.cmp(&b.created_at))
                .then_with(|| a.phase.precedence().cmp(&b.phase.precedence()))
                .then_with(|| a.ingest_seq.unwrap_or(0).cmp(&b.ingest_seq.unwrap_or(0)))
        });

        let first = group[0];
        let latest = group[group.len() - 1];
        let max_attempt = group.iter().map(|e| e.attempt_number).max().unwrap_or(1);
        let latest_seq = group.iter().filter_map(|e| e.ingest_seq).max().unwrap_or(0);

        // C100(3): Take the terminal record ONLY from the highest attempt_number so a replay
        // that started after an earlier terminal attempt reports unresolved until it finishes.
        let latest_terminal = group
            .iter()
            .rev()
            .find(|e| e.attempt_number == max_attempt && e.phase.is_terminal())
            .copied();

        let (final_phase, final_status, ended_at) = if let Some(term) = latest_terminal {
            let status_str = match term.phase {
                ActionPhase::Completed => "completed",
                ActionPhase::Failed => "failed",
                ActionPhase::Denied => "denied",
                _ => "completed",
            };
            (
                term.phase,
                status_str.to_string(),
                Some(term.created_at.clone()),
            )
        } else {
            let unresolved = if frozen {
                "unresolved_at_freeze"
            } else {
                "unresolved"
            };
            (latest.phase, unresolved.to_string(), None)
        };

        let mut phases: Vec<ActionPhase> = Vec::new();
        for ev in &group {
            if !phases.contains(&ev.phase) {
                phases.push(ev.phase);
            }
        }

        let scope = group
            .iter()
            .map(|e| e.visibility_scope)
            .find(|s| *s == VisibilityScope::PrivateUnowned)
            .unwrap_or(first.visibility_scope);
        let owner = group
            .iter()
            .find_map(|e| e.owner_canonical_user_id.as_deref());
        let allow_free = audience.allows_free_text(scope, owner);
        let allow_debug = audience.allows_debug_preview();
        let allow_id = audience.allows_identity_fields(scope, owner);

        let raw_fp = group.iter().find_map(|e| e.input_fingerprint.clone());
        let first_some = |f: fn(&TelemetryActionEvent) -> Option<&str>| -> Option<String> {
            group.iter().find_map(|e| f(e).map(ToString::to_string))
        };
        let last_some = |f: fn(&TelemetryActionEvent) -> Option<&str>| -> Option<String> {
            group
                .iter()
                .rev()
                .find_map(|e| f(e).map(ToString::to_string))
        };
        // F8: Scope terminal attempt fields (duration, error_kind, denial_reason, output previews,
        // output_bytes) strictly to events from `max_attempt` so a later replay never inherits
        // stale failure/denial/output details from an earlier attempt.
        let last_some_latest_attempt =
            |f: fn(&TelemetryActionEvent) -> Option<&str>| -> Option<String> {
                group
                    .iter()
                    .rev()
                    .filter(|e| e.attempt_number == max_attempt)
                    .find_map(|e| f(e).map(ToString::to_string))
            };

        let duration_ms = group
            .iter()
            .rev()
            .find(|e| e.attempt_number == max_attempt && e.duration_ms.is_some())
            .and_then(|e| e.duration_ms);
        let input_bytes = group.iter().find_map(|e| e.input_bytes);
        let output_bytes = group
            .iter()
            .rev()
            .filter(|e| e.attempt_number == max_attempt)
            .find_map(|e| e.output_bytes);
        let redaction_applied = group.iter().any(|e| e.redaction_applied);

        let error_kind = if final_status == "failed" {
            last_some_latest_attempt(|e| e.error_kind.as_deref())
        } else {
            None
        };
        let denial_reason = if allow_free && final_status == "denied" {
            last_some_latest_attempt(|e| e.denial_reason.as_deref())
        } else {
            None
        };

        let action = CorrelatedAction {
            action_id: action_id.to_string(),
            raw_tool_use_id: first_some(|e| e.raw_tool_use_id.as_deref()),
            input_fingerprint: if allow_free { raw_fp.clone() } else { None },
            team_id: first_some(|e| e.team_id.as_deref()),
            owner_canonical_user_id: if allow_id {
                owner.map(ToString::to_string)
            } else {
                None
            },
            visibility_scope: scope,
            conversation_id: if allow_id {
                first_some(|e| e.conversation_id.as_deref())
            } else {
                None
            },
            top_level_task_id: first_some(|e| e.top_level_task_id.as_deref()),
            task_id: first_some(|e| e.task_id.as_deref()),
            parent_task_id: first_some(|e| e.parent_task_id.as_deref()),
            objective_id: first_some(|e| e.objective_id.as_deref()),
            agent_id: first_some(|e| e.agent_id.as_deref()),
            agent_name: first_some(|e| e.agent_name.as_deref()),
            named_agent_type: first_some(|e| e.named_agent_type.as_deref()),
            tool_name: first.tool_name.clone(),
            catalog_tool_id: last_some(|e| e.catalog_tool_id.as_deref()),
            operation_name: last_some(|e| e.operation_name.as_deref()),
            final_status,
            final_phase,
            phases,
            attempt_count: max_attempt,
            started_at: first.created_at.clone(),
            ended_at,
            duration_ms,
            error_kind,
            denial_reason,
            is_retry: false,
            retry_of_action_id: None,
            redacted_input_preview: if allow_free {
                first_some(|e| e.redacted_input_preview.as_deref())
            } else {
                None
            },
            redacted_output_preview: if allow_free {
                last_some_latest_attempt(|e| e.redacted_output_preview.as_deref())
            } else {
                None
            },
            debug_input_preview: if allow_debug {
                first_some(|e| e.debug_input_preview.as_deref())
            } else {
                None
            },
            debug_output_preview: if allow_debug {
                last_some_latest_attempt(|e| e.debug_output_preview.as_deref())
            } else {
                None
            },
            input_bytes,
            output_bytes,
            redaction_applied,
            trace_id: first_some(|e| e.trace_id.as_deref()),
            span_id: first_some(|e| e.span_id.as_deref()),
            metadata: if allow_free {
                Some(latest.metadata.clone())
            } else {
                None
            },
        };

        correlated.push(RawCorrelatedAction {
            action,
            raw_fingerprint: raw_fp,
            latest_seq,
        });
    }

    correlated.sort_by(|a, b| {
        a.action
            .started_at
            .cmp(&b.action.started_at)
            .then_with(|| a.latest_seq.cmp(&b.latest_seq))
            .then_with(|| a.action.action_id.cmp(&b.action.action_id))
    });

    // Track most recent failed/denied action per (task_id, tool_name, raw_fingerprint), clearing
    // the entry once a subsequent call completes successfully (C06, C100(4)).
    let mut last_failed: HashMap<(String, String, String), String> = HashMap::new();
    for item in &mut correlated {
        if let (Some(task_id), Some(fp)) = (&item.action.task_id, &item.raw_fingerprint) {
            let key = (task_id.clone(), item.action.tool_name.clone(), fp.clone());
            if let Some(prev_id) = last_failed.get(&key)
                && prev_id != &item.action.action_id
            {
                item.action.is_retry = true;
                item.action.retry_of_action_id = Some(prev_id.clone());
            }
            match item.action.final_status.as_str() {
                "failed" | "denied" => {
                    last_failed.insert(key, item.action.action_id.clone());
                }
                "completed" => {
                    last_failed.remove(&key);
                }
                _ => {}
            }
        }
    }

    correlated.reverse();
    correlated.into_iter().map(|c| c.action).collect()
}

fn percentile_i64(values: &mut [i64], pct: f64) -> Option<i64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    let idx = ((values.len() - 1) as f64 * pct).round() as usize;
    values.get(idx.min(values.len() - 1)).copied()
}

/// Raw token usage & latency bucket (exact SQL counts & token sums; zero dollar pricing tables).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageBucket {
    pub group_key: String,
    pub provider: Option<String>,
    pub model_id: Option<String>,
    pub turn_count: u64,
    pub observed_turns: u64,
    pub partial_turns: u64,
    pub missing_turns: u64,
    pub usage_coverage_pct: f64,
    /// Includes tokens read from and written to the prompt cache, for every provider.
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub reasoning_tokens: i64,
    /// Input tokens of the turns whose cache reads are known: what `cache_hit_ratio` divides by.
    pub cache_measured_input_tokens: i64,
    /// Share of input tokens read from the cache; `None` when no turn reported cache reads.
    pub cache_hit_ratio: Option<f64>,
    pub failover_count: u64,
    pub failed_turns: u64,
    pub paused_turns: u64,
    pub cancelled_turns: u64,
    pub total_tool_calls: i64,
    pub avg_cycles_per_turn: Option<f64>,
    pub latency_p50_ms: Option<i64>,
    pub latency_p95_ms: Option<i64>,
    pub latency_max_ms: Option<i64>,
    pub first_token_p50_ms: Option<i64>,
    pub first_token_p95_ms: Option<i64>,
    pub percentiles_sampled: bool,
}

fn turn_group_key(turn: &TelemetryTurnRecord, group_by: UsageGroupBy) -> String {
    match group_by {
        UsageGroupBy::Provider => turn
            .provider
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown")
            .to_string(),
        UsageGroupBy::Agent => turn
            .agent_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .or(turn.agent_id.as_deref().filter(|s| !s.is_empty()))
            .unwrap_or("unknown")
            .to_string(),
        UsageGroupBy::AgentType => turn
            .named_agent_type
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown")
            .to_string(),
        UsageGroupBy::Task => turn
            .top_level_task_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .or(turn.task_id.as_deref().filter(|s| !s.is_empty()))
            .unwrap_or("unknown")
            .to_string(),
        UsageGroupBy::Objective => turn
            .objective_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("unscoped")
            .to_string(),
        UsageGroupBy::Schedule => turn
            .schedule_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("unscoped")
            .to_string(),
        UsageGroupBy::Day => turn.created_at.get(..10).unwrap_or("unknown").to_string(),
        UsageGroupBy::Model => {
            let p = turn.provider.as_deref().filter(|s| !s.is_empty());
            let m = turn.model_id.as_deref().filter(|s| !s.is_empty());
            match (p, m) {
                (Some(p), Some(m)) => format!("{p}/{m}"),
                (None, Some(m)) => m.to_string(),
                (Some(p), None) => format!("{p}/unknown"),
                (None, None) => "unknown".to_string(),
            }
        }
    }
}

fn finish_usage_bucket(
    row: &SqlUsageGroupRow,
    mut latencies: Vec<i64>,
    mut first_tokens: Vec<i64>,
    percentiles_sampled: bool,
) -> UsageBucket {
    let coverage = if row.turn_count > 0 {
        ((row.observed_turns as f64 / row.turn_count as f64) * 1000.0).round() / 10.0
    } else {
        0.0
    };
    let cache_hit_ratio = (row.cache_measured_input_tokens > 0).then(|| {
        let ratio = row.cache_read_tokens as f64 / row.cache_measured_input_tokens as f64;
        (ratio * 1000.0).round() / 1000.0
    });
    let avg_cycles = if row.cycle_samples > 0 {
        Some(((row.cycle_sum as f64 / row.cycle_samples as f64) * 100.0).round() / 100.0)
    } else {
        None
    };
    let latency_p50_ms = percentile_i64(&mut latencies, 0.50);
    let latency_p95_ms = percentile_i64(&mut latencies, 0.95);
    let first_token_p50_ms = percentile_i64(&mut first_tokens, 0.50);
    let first_token_p95_ms = percentile_i64(&mut first_tokens, 0.95);
    UsageBucket {
        group_key: row.group_key.clone(),
        provider: row.provider.clone(),
        model_id: row.model_id.clone(),
        turn_count: row.turn_count,
        observed_turns: row.observed_turns,
        partial_turns: row.partial_turns,
        missing_turns: row.missing_turns,
        usage_coverage_pct: coverage,
        input_tokens: row.input_tokens,
        output_tokens: row.output_tokens,
        total_tokens: row.total_tokens,
        cache_read_tokens: row.cache_read_tokens,
        cache_write_tokens: row.cache_write_tokens,
        reasoning_tokens: row.reasoning_tokens,
        cache_measured_input_tokens: row.cache_measured_input_tokens,
        cache_hit_ratio,
        failover_count: row.failover_count,
        failed_turns: row.failed_turns,
        paused_turns: row.paused_turns,
        cancelled_turns: row.cancelled_turns,
        total_tool_calls: row.total_tool_calls,
        avg_cycles_per_turn: avg_cycles,
        latency_p50_ms,
        latency_p95_ms,
        latency_max_ms: row.latency_max_ms,
        first_token_p50_ms,
        first_token_p95_ms,
        percentiles_sampled,
    }
}

fn build_usage_report_from_sql(
    sql_groups: &[SqlUsageGroupRow],
    sample_turns: &[TelemetryTurnRecord],
    group_by: UsageGroupBy,
    mut scope: AnalyticsScopeMetadata,
) -> UsageReport {
    let mut total_row = SqlUsageGroupRow {
        group_key: "all".into(),
        ..SqlUsageGroupRow::default()
    };
    for g in sql_groups {
        total_row.turn_count += g.turn_count;
        total_row.observed_turns += g.observed_turns;
        total_row.partial_turns += g.partial_turns;
        total_row.missing_turns += g.missing_turns;
        total_row.input_tokens = total_row.input_tokens.saturating_add(g.input_tokens);
        total_row.output_tokens = total_row.output_tokens.saturating_add(g.output_tokens);
        total_row.total_tokens = total_row.total_tokens.saturating_add(g.total_tokens);
        total_row.cache_read_tokens = total_row
            .cache_read_tokens
            .saturating_add(g.cache_read_tokens);
        total_row.cache_write_tokens = total_row
            .cache_write_tokens
            .saturating_add(g.cache_write_tokens);
        total_row.cache_measured_input_tokens = total_row
            .cache_measured_input_tokens
            .saturating_add(g.cache_measured_input_tokens);
        total_row.reasoning_tokens = total_row
            .reasoning_tokens
            .saturating_add(g.reasoning_tokens);
        total_row.failover_count += g.failover_count;
        total_row.failed_turns += g.failed_turns;
        total_row.paused_turns += g.paused_turns;
        total_row.cancelled_turns += g.cancelled_turns;
        total_row.total_tool_calls = total_row
            .total_tool_calls
            .saturating_add(g.total_tool_calls);
        total_row.cycle_sum = total_row.cycle_sum.saturating_add(g.cycle_sum);
        total_row.cycle_samples += g.cycle_samples;
        total_row.latency_max_ms = match (total_row.latency_max_ms, g.latency_max_ms) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
    }

    let sampled = total_row.turn_count > sample_turns.len() as u64;
    scope.percentiles_sampled = sampled;

    let mut all_lat = Vec::with_capacity(sample_turns.len());
    let mut all_ft = Vec::with_capacity(sample_turns.len());
    let mut per_group_lat: HashMap<String, Vec<i64>> = HashMap::new();
    let mut per_group_ft: HashMap<String, Vec<i64>> = HashMap::new();
    for t in sample_turns {
        let key = turn_group_key(t, group_by);
        if let Some(lat) = t.latency_ms {
            all_lat.push(lat);
            per_group_lat.entry(key.clone()).or_default().push(lat);
        }
        if let Some(ft) = t.first_token_ms {
            all_ft.push(ft);
            per_group_ft.entry(key).or_default().push(ft);
        }
    }

    let mut groups: Vec<UsageBucket> = sql_groups
        .iter()
        .map(|g| {
            let lats = per_group_lat.remove(&g.group_key).unwrap_or_default();
            let fts = per_group_ft.remove(&g.group_key).unwrap_or_default();
            finish_usage_bucket(g, lats, fts, sampled)
        })
        .collect();
    groups.sort_by(|a, b| {
        b.total_tokens
            .cmp(&a.total_tokens)
            .then_with(|| b.turn_count.cmp(&a.turn_count))
            .then_with(|| a.group_key.cmp(&b.group_key))
    });

    UsageReport {
        scope,
        group_by: group_by.as_str().to_string(),
        totals: finish_usage_bucket(&total_row, all_lat, all_ft, sampled),
        groups,
    }
}

/// Usage report response grouped by model, agent, agent_type, task, or day.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageReport {
    pub scope: AnalyticsScopeMetadata,
    pub group_by: String,
    pub totals: UsageBucket,
    pub groups: Vec<UsageBucket>,
}

/// Per-tool summary metrics (exact SQL counts + sampled duration percentiles & retries).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSummaryRow {
    pub tool_name: String,
    pub catalog_tool_id: Option<String>,
    pub calls: u64,
    pub completed: u64,
    pub failed: u64,
    pub denied: u64,
    pub unresolved: u64,
    pub retried: u64,
    pub duration_p50_ms: Option<i64>,
    pub duration_p95_ms: Option<i64>,
}

/// High-level telemetry summary response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySummaryReport {
    pub scope: AnalyticsScopeMetadata,
    pub counts: SummaryCounts,
    pub usage_totals: UsageBucket,
    pub top_models: Vec<UsageBucket>,
    pub top_tools: Vec<ToolSummaryRow>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummaryCounts {
    pub turns: u64,
    pub actions: u64,
    pub completed_actions: u64,
    pub failed_actions: u64,
    pub denied_actions: u64,
    pub unresolved_actions: u64,
    pub retried_actions: u64,
    pub spans: u64,
    pub distinct_traces: u64,
    pub distinct_tasks: u64,
    pub distinct_agents: u64,
}

/// Diagnostic observation item (strictly structural/categorical — zero person free text).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryObservation {
    pub kind: String,
    pub severity: String,
    pub title: String,
    pub summary: String,
    pub metrics: Value,
}

/// Repeated multi-step tool sequence candidate for skill extraction (categorical tool names only).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillCandidate {
    pub tool_sequence: Vec<String>,
    pub occurrences: u64,
    pub distinct_tasks: u64,
    pub agent_types: Vec<String>,
}

/// Observations & skill candidates report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationsReport {
    pub scope: AnalyticsScopeMetadata,
    pub observations: Vec<TelemetryObservation>,
    pub skill_candidates: Vec<SkillCandidate>,
}

/// Trace summary item for trace list queries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceSummaryRow {
    pub trace_id: String,
    pub root_span_name: String,
    pub service_name: Option<String>,
    pub team_id: Option<String>,
    pub visibility_scope: VisibilityScope,
    pub owner_canonical_user_id: Option<String>,
    pub top_level_task_id: Option<String>,
    pub task_id: Option<String>,
    pub agent_id: Option<String>,
    pub started_at: String,
    pub duration_ms: i64,
    pub span_count: usize,
    pub error_spans: usize,
}

/// Audience-projected span inside a trace waterfall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectedSpan {
    pub span_row_id: String,
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub service_name: Option<String>,
    pub scope_name: Option<String>,
    pub name: String,
    pub kind: i32,
    pub start_time_unix_nano: i64,
    pub end_time_unix_nano: i64,
    pub duration_ms: i64,
    pub status_code: i32,
    pub status_message: Option<String>,
    pub created_at: String,
    pub team_id: Option<String>,
    pub owner_canonical_user_id: Option<String>,
    pub visibility_scope: VisibilityScope,
    pub top_level_task_id: Option<String>,
    pub task_id: Option<String>,
    pub agent_id: Option<String>,
    pub attributes: Value,
    pub events: Vec<Value>,
    pub resource: Value,
    pub depth: usize,
}

pub fn project_span(span: &TelemetrySpan, audience: &AudienceView, depth: usize) -> ProjectedSpan {
    let allow_free = audience.allows_free_text(
        span.visibility_scope,
        span.owner_canonical_user_id.as_deref(),
    );
    let allow_id = audience.allows_identity_fields(
        span.visibility_scope,
        span.owner_canonical_user_id.as_deref(),
    );

    let attributes = if allow_id {
        span.attributes.clone()
    } else if let Value::Object(map) = &span.attributes {
        let mut filtered = Map::new();
        for (k, v) in map {
            if k.contains("owner") || k.contains("conversation") || k.contains("session") {
                continue;
            }
            filtered.insert(k.clone(), v.clone());
        }
        Value::Object(filtered)
    } else {
        Value::Object(Map::new())
    };

    ProjectedSpan {
        span_row_id: span.span_row_id.clone(),
        trace_id: span.trace_id.clone(),
        span_id: span.span_id.clone(),
        parent_span_id: span.parent_span_id.clone(),
        service_name: span.service_name.clone(),
        scope_name: span.scope_name.clone(),
        name: span.name.clone(),
        kind: span.kind,
        start_time_unix_nano: span.start_time_unix_nano,
        end_time_unix_nano: span.end_time_unix_nano,
        duration_ms: span.duration_ms,
        status_code: span.status_code,
        status_message: if allow_free {
            span.status_message.clone()
        } else {
            None
        },
        created_at: span.created_at.clone(),
        team_id: span.team_id.clone(),
        owner_canonical_user_id: if allow_id {
            span.owner_canonical_user_id.clone()
        } else {
            None
        },
        visibility_scope: span.visibility_scope,
        top_level_task_id: span.top_level_task_id.clone(),
        task_id: span.task_id.clone(),
        agent_id: span.agent_id.clone(),
        attributes,
        events: if allow_free {
            span.events.clone()
        } else {
            Vec::new()
        },
        resource: span.resource.clone(),
        depth,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceListReport {
    pub scope: AnalyticsScopeMetadata,
    pub traces: Vec<TraceSummaryRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceDetailReport {
    pub trace_id: String,
    pub span_count: usize,
    pub returned_span_count: usize,
    pub truncated: bool,
    pub total_duration_ms: i64,
    pub spans: Vec<ProjectedSpan>,
}

pub fn summarize_traces(
    spans: &[TelemetrySpan],
    audience: &AudienceView,
    limit: usize,
) -> Vec<TraceSummaryRow> {
    let mut by_trace: HashMap<&str, Vec<&TelemetrySpan>> = HashMap::new();
    for sp in spans {
        by_trace.entry(sp.trace_id.as_str()).or_default().push(sp);
    }

    let mut rows: Vec<TraceSummaryRow> = Vec::with_capacity(by_trace.len());
    for (trace_id, mut group) in by_trace {
        group.sort_by(|a, b| {
            a.start_time_unix_nano
                .cmp(&b.start_time_unix_nano)
                .then_with(|| a.span_id.cmp(&b.span_id))
        });
        let ids: HashSet<&str> = group.iter().map(|s| s.span_id.as_str()).collect();
        let root = group
            .iter()
            .find(|s| {
                s.parent_span_id
                    .as_deref()
                    .is_none_or(|pid| !ids.contains(pid))
            })
            .copied()
            .unwrap_or(group[0]);

        let min_start = group
            .iter()
            .map(|s| s.start_time_unix_nano)
            .min()
            .unwrap_or(0);
        let max_end = group
            .iter()
            .map(|s| s.end_time_unix_nano)
            .max()
            .unwrap_or(min_start);
        let duration_ms = ((max_end.saturating_sub(min_start)) / 1_000_000)
            .max(root.duration_ms)
            .max(0);
        let error_spans = group.iter().filter(|s| s.status_code == 2).count();
        let scope = group
            .iter()
            .map(|s| s.visibility_scope)
            .find(|v| *v == VisibilityScope::PrivateUnowned)
            .unwrap_or(root.visibility_scope);
        let owner = group
            .iter()
            .find_map(|s| s.owner_canonical_user_id.as_deref());
        let allow_id = audience.allows_identity_fields(scope, owner);

        rows.push(TraceSummaryRow {
            trace_id: trace_id.to_string(),
            root_span_name: root.name.clone(),
            service_name: root.service_name.clone(),
            team_id: group.iter().find_map(|s| s.team_id.clone()),
            visibility_scope: scope,
            owner_canonical_user_id: if allow_id {
                owner.map(ToString::to_string)
            } else {
                None
            },
            top_level_task_id: group.iter().find_map(|s| s.top_level_task_id.clone()),
            task_id: group.iter().find_map(|s| s.task_id.clone()),
            agent_id: group.iter().find_map(|s| s.agent_id.clone()),
            started_at: root.created_at.clone(),
            duration_ms,
            span_count: group.len(),
            error_spans,
        });
    }
    rows.sort_by(|a, b| {
        b.started_at
            .cmp(&a.started_at)
            .then_with(|| a.trace_id.cmp(&b.trace_id))
    });
    rows.truncate(limit);
    rows
}

fn order_spans_depth_first(spans: &[TelemetrySpan], audience: &AudienceView) -> Vec<ProjectedSpan> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<&TelemetrySpan> = spans.iter().collect();
    sorted.sort_by(|a, b| {
        a.start_time_unix_nano
            .cmp(&b.start_time_unix_nano)
            .then_with(|| a.span_id.cmp(&b.span_id))
    });
    let id_set: HashSet<&str> = sorted.iter().map(|s| s.span_id.as_str()).collect();
    let mut children: HashMap<&str, Vec<&TelemetrySpan>> = HashMap::new();
    let mut roots: Vec<&TelemetrySpan> = Vec::new();
    for sp in &sorted {
        if let Some(pid) = sp.parent_span_id.as_deref()
            && id_set.contains(pid)
            && pid != sp.span_id
        {
            children.entry(pid).or_default().push(sp);
        } else {
            roots.push(sp);
        }
    }

    let mut out = Vec::with_capacity(sorted.len());
    let mut visited: HashSet<&str> = HashSet::new();
    // C115: iterative DFS with an explicit stack so a deep parent chain (e.g. 5,000 spans)
    // can never overflow a Tokio worker thread's 2 MiB stack.
    let mut stack: Vec<(&TelemetrySpan, usize)> = Vec::new();
    for start in roots.into_iter().chain(sorted) {
        if visited.contains(start.span_id.as_str()) {
            continue;
        }
        stack.push((start, 0));
        while let Some((sp, depth)) = stack.pop() {
            if !visited.insert(sp.span_id.as_str()) {
                continue;
            }
            out.push(project_span(sp, audience, depth));
            if let Some(kids) = children.get(sp.span_id.as_str()) {
                for kid in kids.iter().rev() {
                    if !visited.contains(kid.span_id.as_str()) {
                        stack.push((kid, depth.saturating_add(1)));
                    }
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineEntry {
    pub kind: String,
    pub timestamp: String,
    pub id: String,
    pub task_id: Option<String>,
    pub top_level_task_id: Option<String>,
    pub agent_id: Option<String>,
    pub agent_name: Option<String>,
    pub status: Option<String>,
    pub duration_ms: Option<i64>,
    pub title: String,
    pub detail: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineReport {
    pub scope: AnalyticsScopeMetadata,
    pub items: Vec<TimelineEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnsReport {
    pub scope: AnalyticsScopeMetadata,
    pub turns: Vec<ProjectedTurn>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionsReport {
    pub scope: AnalyticsScopeMetadata,
    pub actions: Vec<CorrelatedAction>,
}

// ---------------------------------------------------------------------------
// High-level async query entrypoints (exact SQL aggregates + bounded samples)
// ---------------------------------------------------------------------------

pub async fn query_summary(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<TelemetrySummaryReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;

    // C94 & C104: Exact SQL aggregations across the entire window/scope (skip error/denial breakdowns for summary).
    let sql_usage = store
        .aggregate_turn_usage_sql(win.filter.clone(), UsageGroupBy::Model)
        .await?;
    let sql_actions = store
        .aggregate_action_outcomes_sql(win.filter.clone(), false)
        .await?;
    let sql_spans = store.aggregate_span_counts_sql(win.filter.clone()).await?;

    // Bounded samples ONLY for latency percentiles & retry counts.
    let sample_turns = store.list_turns(win.filter.clone()).await?;
    let sample_action_events = store
        .list_actions_grouped(win.filter.clone(), 1_500)
        .await?;
    let sample_actions = correlate_actions(
        &sample_action_events,
        audience,
        win.meta.through_sequence.is_some(),
    );

    let usage = build_usage_report_from_sql(
        &sql_usage.groups,
        &sample_turns,
        UsageGroupBy::Model,
        win.meta.clone(),
    );
    win.meta.percentiles_sampled =
        usage.scope.percentiles_sampled || sql_actions.total_actions > sample_actions.len() as u64;

    let mut per_tool_durations: HashMap<String, Vec<i64>> = HashMap::new();
    let mut per_tool_retries: HashMap<String, u64> = HashMap::new();
    let mut total_retried: u64 = 0;
    for act in &sample_actions {
        if let Some(d) = act.duration_ms {
            per_tool_durations
                .entry(act.tool_name.clone())
                .or_default()
                .push(d);
        }
        if act.is_retry {
            *per_tool_retries.entry(act.tool_name.clone()).or_insert(0) += 1;
            total_retried += 1;
        }
    }

    let mut top_tools: Vec<ToolSummaryRow> = sql_actions
        .tools
        .iter()
        .map(|t| {
            let mut durs = per_tool_durations.remove(&t.tool_name).unwrap_or_default();
            let p50 = percentile_i64(&mut durs, 0.50);
            let p95 = percentile_i64(&mut durs, 0.95);
            ToolSummaryRow {
                tool_name: t.tool_name.clone(),
                catalog_tool_id: t.catalog_tool_id.clone(),
                calls: t.calls,
                completed: t.completed,
                failed: t.failed,
                denied: t.denied,
                unresolved: t.unresolved,
                retried: per_tool_retries.get(&t.tool_name).copied().unwrap_or(0),
                duration_p50_ms: p50,
                duration_p95_ms: p95,
            }
        })
        .collect();
    top_tools.truncate(20);

    let distinct_traces = sql_usage.distinct_traces.max(sql_spans.distinct_traces);
    let distinct_tasks = sql_usage.distinct_tasks.max(sql_actions.distinct_tasks);
    let distinct_agents = sql_usage
        .distinct_agents
        .max(sql_actions.distinct_agents)
        .max(sql_spans.distinct_agents);

    Ok(TelemetrySummaryReport {
        scope: win.meta,
        counts: SummaryCounts {
            turns: usage.totals.turn_count,
            actions: sql_actions.total_actions,
            completed_actions: sql_actions.completed_actions,
            failed_actions: sql_actions.failed_actions,
            denied_actions: sql_actions.denied_actions,
            unresolved_actions: sql_actions.unresolved_actions,
            retried_actions: total_retried,
            spans: sql_spans.spans,
            distinct_traces,
            distinct_tasks,
            distinct_agents,
        },
        usage_totals: usage.totals,
        top_models: usage.groups.into_iter().take(15).collect(),
        top_tools,
    })
}

pub async fn query_usage(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<UsageReport, AnalyticsError> {
    let group_by = parse_usage_group_by(req.group_by.as_deref(), audience)?;
    let win = resolve_analytics_window(store, audience, req).await?;
    let sql_usage = store
        .aggregate_turn_usage_sql(win.filter.clone(), group_by)
        .await?;
    let sample_turns = store.list_turns(win.filter.clone()).await?;
    Ok(build_usage_report_from_sql(
        &sql_usage.groups,
        &sample_turns,
        group_by,
        win.meta,
    ))
}

pub async fn query_turns(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<TurnsReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;
    let mut filter = win.filter.clone();
    filter.limit = win.result_limit;
    let turns = store.list_turns(filter).await?;
    if turns.len() >= win.result_limit {
        win.meta.truncated = true;
    }
    let projected = turns.iter().map(|t| project_turn(t, audience)).collect();
    Ok(TurnsReport {
        scope: win.meta,
        turns: projected,
    })
}

pub async fn query_actions(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<ActionsReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;
    // C94: Fetch whole action groups by distinct action_id so no action is split at the limit!
    let action_events = store
        .list_actions_grouped(win.filter.clone(), win.result_limit)
        .await?;
    let actions = correlate_actions(
        &action_events,
        audience,
        win.meta.through_sequence.is_some(),
    );
    if actions.len() >= win.result_limit {
        win.meta.truncated = true;
    }
    Ok(ActionsReport {
        scope: win.meta,
        actions,
    })
}

pub async fn query_observations(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<ObservationsReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;

    // Exact SQL totals for failures, denials, unresolved, failovers, and coverage gaps (C94, C104).
    let sql_usage = store
        .aggregate_turn_usage_sql(win.filter.clone(), UsageGroupBy::Model)
        .await?;
    let sql_actions = store
        .aggregate_action_outcomes_sql(win.filter.clone(), true)
        .await?;

    // Bounded whole-action sample for retries, duration percentiles, and skill candidates.
    let sample_action_events = store
        .list_actions_grouped(win.filter.clone(), 1_500)
        .await?;
    let sample_actions = correlate_actions(
        &sample_action_events,
        audience,
        win.meta.through_sequence.is_some(),
    );
    if sql_actions.total_actions > sample_actions.len() as u64 {
        win.meta.percentiles_sampled = true;
    }

    let mut observations: Vec<TelemetryObservation> = Vec::new();

    // 1. Repeated tool failures (exact SQL counts)
    let mut err_by_tool: HashMap<&str, BTreeMap<String, u64>> = HashMap::new();
    for row in &sql_actions.error_kinds {
        err_by_tool
            .entry(row.tool_name.as_str())
            .or_default()
            .insert(row.error_kind.clone(), row.count);
    }
    for tool in &sql_actions.tools {
        let failure_rate = if tool.calls > 0 {
            tool.failed as f64 / tool.calls as f64
        } else {
            0.0
        };
        if tool.failed >= 2 || (tool.calls >= 3 && failure_rate >= 0.25) {
            let error_kinds = err_by_tool
                .get(tool.tool_name.as_str())
                .cloned()
                .unwrap_or_default();
            observations.push(TelemetryObservation {
                kind: "repeated_tool_failures".into(),
                severity: if failure_rate >= 0.5 {
                    "high"
                } else {
                    "medium"
                }
                .into(),
                title: format!(
                    "Tool '{}' failed {} of {} calls",
                    tool.tool_name, tool.failed, tool.calls
                ),
                summary: format!(
                    "Tool '{}' has a {:.0}% failure rate across {} correlated call(s).",
                    tool.tool_name,
                    failure_rate * 100.0,
                    tool.calls
                ),
                metrics: serde_json::json!({
                    "tool_name": tool.tool_name,
                    "calls": tool.calls,
                    "failed": tool.failed,
                    "failure_rate": ((failure_rate * 1000.0).round() / 1000.0),
                    "error_kinds": error_kinds,
                }),
            });
        }
    }

    // 2. Access denial hotspots (exact SQL counts; categorical only — never denial_reason free text)
    let mut ops_by_tool: HashMap<&str, BTreeSet<String>> = HashMap::new();
    for row in &sql_actions.denial_ops {
        ops_by_tool
            .entry(row.tool_name.as_str())
            .or_default()
            .insert(row.operation_name.clone());
    }
    for tool in &sql_actions.tools {
        if tool.denied >= 2 {
            let ops: Vec<String> = ops_by_tool
                .get(tool.tool_name.as_str())
                .map(|s| s.iter().cloned().collect())
                .unwrap_or_default();
            observations.push(TelemetryObservation {
                kind: "access_denial_hotspot".into(),
                severity: "medium".into(),
                title: format!("Tool '{}' denied {} times", tool.tool_name, tool.denied),
                summary: format!(
                    "Tool '{}' encountered {} access denials across {} total calls.",
                    tool.tool_name, tool.denied, tool.calls
                ),
                metrics: serde_json::json!({
                    "tool_name": tool.tool_name,
                    "catalog_tool_id": tool.catalog_tool_id,
                    "operations": ops,
                    "denied": tool.denied,
                    "calls": tool.calls,
                }),
            });
        }
    }

    // 3. Same-task retry loops (from correlated sample)
    let mut retries_by_tool: BTreeMap<String, u64> = BTreeMap::new();
    let mut durs_by_tool: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    for act in &sample_actions {
        if act.is_retry {
            *retries_by_tool.entry(act.tool_name.clone()).or_insert(0) += 1;
        }
        if let Some(d) = act.duration_ms {
            durs_by_tool
                .entry(act.tool_name.clone())
                .or_default()
                .push(d);
        }
    }
    for (tool_name, retried) in retries_by_tool {
        observations.push(TelemetryObservation {
            kind: "tool_retry_loop".into(),
            severity: if retried >= 3 { "high" } else { "low" }.into(),
            title: format!(
                "Tool '{tool_name}' retried {retried} times with identical input"
            ),
            summary: format!(
                "Detected {retried} same-task retry call(s) on '{tool_name}' following a prior failure or denial."
            ),
            metrics: serde_json::json!({
                "tool_name": tool_name,
                "retried": retried,
            }),
        });
    }

    // 4. Unresolved actions (exact SQL count)
    if sql_actions.unresolved_actions > 0 {
        let label = if win.meta.through_sequence.is_some() {
            "unresolved_at_freeze"
        } else {
            "unresolved"
        };
        observations.push(TelemetryObservation {
            kind: "unresolved_actions".into(),
            severity: "medium".into(),
            title: format!(
                "{} tool action(s) have no terminal phase",
                sql_actions.unresolved_actions
            ),
            summary: format!(
                "{} correlated tool call(s) are marked '{label}' without a completed, failed, or denied event.",
                sql_actions.unresolved_actions
            ),
            metrics: serde_json::json!({
                "unresolved_count": sql_actions.unresolved_actions,
                "status": label,
            }),
        });
    }

    // 5. Model failovers (exact SQL pairs — never failover_reason free text)
    for pair in &sql_usage.failover_pairs {
        observations.push(TelemetryObservation {
            kind: "model_failovers".into(),
            severity: if pair.count >= 3 { "high" } else { "medium" }.into(),
            title: format!(
                "{} failover(s) from {} to {}",
                pair.count, pair.from_model, pair.to_model
            ),
            summary: format!(
                "Observed {} provider/model failover transition(s) from '{}' to '{}'.",
                pair.count, pair.from_model, pair.to_model
            ),
            metrics: serde_json::json!({
                "from_model": pair.from_model,
                "to_model": pair.to_model,
                "count": pair.count,
            }),
        });
    }

    // 6. Missing or partial token usage coverage (exact SQL counts)
    for g in &sql_usage.groups {
        let missing_or_partial = g.missing_turns + g.partial_turns;
        if missing_or_partial > 0 {
            let coverage = if g.turn_count > 0 {
                ((g.observed_turns as f64 / g.turn_count as f64) * 1000.0).round() / 10.0
            } else {
                0.0
            };
            observations.push(TelemetryObservation {
                kind: "usage_coverage_gap".into(),
                severity: "low".into(),
                title: format!(
                    "Model '{}' has {missing_or_partial}/{} turns without full token usage",
                    g.group_key, g.turn_count
                ),
                summary: format!(
                    "Token usage coverage for '{}' is {:.1}% ({} observed, {} partial, {} missing).",
                    g.group_key, coverage, g.observed_turns, g.partial_turns, g.missing_turns
                ),
                metrics: serde_json::json!({
                    "model": g.group_key,
                    "observed_turns": g.observed_turns,
                    "partial_turns": g.partial_turns,
                    "missing_turns": g.missing_turns,
                    "usage_coverage_pct": coverage,
                }),
            });
        }
    }

    // 7. High-latency tools (p95 >= 5_000 ms)
    for (tool_name, mut durs) in durs_by_tool {
        let p50 = percentile_i64(&mut durs, 0.50);
        if let Some(p95) = percentile_i64(&mut durs, 0.95)
            && p95 >= 5_000
        {
            observations.push(TelemetryObservation {
                kind: "high_latency_tool".into(),
                severity: if p95 >= 15_000 { "high" } else { "medium" }.into(),
                title: format!("Tool '{tool_name}' p95 duration is {p95} ms"),
                summary: format!(
                    "Tool '{tool_name}' has p95 duration {p95} ms across {} sampled call(s).",
                    durs.len()
                ),
                metrics: serde_json::json!({
                    "tool_name": tool_name,
                    "duration_p50_ms": p50,
                    "duration_p95_ms": p95,
                    "sampled_calls": durs.len(),
                }),
            });
        }
    }

    // 8. Skill candidates: repeated 2..=3-step completed tool sequences across >= 2 distinct tasks
    let mut by_task: BTreeMap<String, Vec<&CorrelatedAction>> = BTreeMap::new();
    for act in &sample_actions {
        if act.final_status == "completed"
            && let Some(tid) = &act.task_id
        {
            by_task.entry(tid.clone()).or_default().push(act);
        }
    }
    #[derive(Default)]
    struct SeqAcc {
        occurrences: u64,
        tasks: BTreeSet<String>,
        agent_types: BTreeSet<String>,
    }
    let mut seq_map: BTreeMap<Vec<String>, SeqAcc> = BTreeMap::new();
    for (task_id, mut list) in by_task {
        list.sort_by(|a, b| a.started_at.cmp(&b.started_at));
        let names: Vec<String> = list.iter().map(|a| a.tool_name.clone()).collect();
        let types_in_task: BTreeSet<String> = list
            .iter()
            .filter_map(|a| a.named_agent_type.clone())
            .collect();
        for win_len in 2..=3 {
            if names.len() < win_len {
                continue;
            }
            for window in names.windows(win_len) {
                let seq = window.to_vec();
                let acc = seq_map.entry(seq).or_default();
                acc.occurrences += 1;
                acc.tasks.insert(task_id.clone());
                for t in &types_in_task {
                    acc.agent_types.insert(t.clone());
                }
            }
        }
    }
    let mut skill_candidates: Vec<SkillCandidate> = seq_map
        .into_iter()
        .filter(|(_, acc)| acc.tasks.len() >= 2)
        .map(|(tool_sequence, acc)| SkillCandidate {
            tool_sequence,
            occurrences: acc.occurrences,
            distinct_tasks: acc.tasks.len() as u64,
            agent_types: acc.agent_types.into_iter().collect(),
        })
        .collect();
    skill_candidates.sort_by(|a, b| {
        b.distinct_tasks
            .cmp(&a.distinct_tasks)
            .then_with(|| b.occurrences.cmp(&a.occurrences))
            .then_with(|| b.tool_sequence.len().cmp(&a.tool_sequence.len()))
            .then_with(|| a.tool_sequence.cmp(&b.tool_sequence))
    });
    skill_candidates.truncate(20);

    Ok(ObservationsReport {
        scope: win.meta,
        observations,
        skill_candidates,
    })
}

pub async fn query_timeline(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<TimelineReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;
    let mut turn_filter = win.filter.clone();
    turn_filter.limit = win.result_limit;
    let turns = store.list_turns(turn_filter).await?;
    let action_events = store
        .list_actions_grouped(win.filter.clone(), win.result_limit)
        .await?;
    let actions = correlate_actions(
        &action_events,
        audience,
        win.meta.through_sequence.is_some(),
    );

    let mut items: Vec<TimelineEntry> = Vec::new();
    // C98: For Person audience, collect ONLY task IDs from rows actually owned by that person
    // (visibility_scope == Person && owner == requested owner), NEVER team/system rows!
    let mut strictly_owned_tasks: BTreeSet<String> = BTreeSet::new();

    for t in &turns {
        if let AudienceView::Person { owner } = audience
            && t.visibility_scope == VisibilityScope::Person
            && t.owner_canonical_user_id.as_deref() == Some(owner.as_str())
        {
            if let Some(tid) = &t.task_id {
                strictly_owned_tasks.insert(tid.clone());
            }
            if let Some(rtid) = &t.top_level_task_id {
                strictly_owned_tasks.insert(rtid.clone());
            }
        }
        let proj = project_turn(t, audience);
        let title = format!(
            "Turn {} ({})",
            proj.model_id.as_deref().unwrap_or("unknown"),
            proj.outcome.as_deref().unwrap_or("completed")
        );
        items.push(TimelineEntry {
            kind: "turn".into(),
            timestamp: proj.created_at.clone(),
            id: proj.turn_id.clone(),
            task_id: proj.task_id.clone(),
            top_level_task_id: proj.top_level_task_id.clone(),
            agent_id: proj.agent_id.clone(),
            agent_name: proj.agent_name.clone(),
            status: proj.outcome.clone(),
            duration_ms: proj.latency_ms,
            title,
            detail: serde_json::to_value(&proj).unwrap_or(Value::Null),
        });
    }

    for act in &actions {
        if let AudienceView::Person { owner } = audience
            && act.visibility_scope == VisibilityScope::Person
            && act.owner_canonical_user_id.as_deref() == Some(owner.as_str())
        {
            if let Some(tid) = &act.task_id {
                strictly_owned_tasks.insert(tid.clone());
            }
            if let Some(rtid) = &act.top_level_task_id {
                strictly_owned_tasks.insert(rtid.clone());
            }
        }
        let title = format!("Action {} ({})", act.tool_name, act.final_status);
        items.push(TimelineEntry {
            kind: "action".into(),
            timestamp: act.started_at.clone(),
            id: act.action_id.clone(),
            task_id: act.task_id.clone(),
            top_level_task_id: act.top_level_task_id.clone(),
            agent_id: act.agent_id.clone(),
            agent_name: act.agent_name.clone(),
            status: Some(act.final_status.clone()),
            duration_ms: act.duration_ms,
            title,
            detail: serde_json::to_value(act).unwrap_or(Value::Null),
        });
    }

    // C98: Filter person activity events IN SQL via `task_ids` BEFORE `LIMIT`, so a busy team
    // never crowds out Alice's events and team/system/Bob summaries NEVER leak!
    let include_activity = match audience {
        AudienceView::Admin { .. } => true,
        AudienceView::Person { .. } => !strictly_owned_tasks.is_empty(),
        AudienceView::User | AudienceView::System => false,
    };
    if include_activity {
        let sql_task_ids: Vec<String> = if matches!(audience, AudienceView::Person { .. }) {
            strictly_owned_tasks.into_iter().take(200).collect()
        } else {
            Vec::new()
        };
        let ev_filter = RecentEventsFilter {
            limit: win.result_limit,
            team_id: win.filter.team_id.clone(),
            user_visible: if matches!(audience, AudienceView::Admin { .. }) {
                None
            } else {
                Some(true)
            },
            top_level_task_id: win.filter.top_level_task_id.clone(),
            task_id: win.filter.task_id.clone(),
            task_ids: sql_task_ids,
            conversation_id: win.filter.conversation_id.clone(),
            objective_id: None,
            agent_id: win.filter.agent_id.clone(),
            since: win.filter.since.clone(),
            until: win.filter.until.clone(),
            exclude_activity_types: vec!["thinking".into()],
            through_sequence: win.filter.through_sequence,
        };
        let activity_rows: Vec<TaskActivityEvent> = store.list_recent_events(ev_filter).await?;
        for ev in activity_rows {
            items.push(TimelineEntry {
                kind: "activity".into(),
                timestamp: ev.created_at.clone(),
                id: ev.activity_event_id.clone(),
                task_id: ev.task_id.clone(),
                top_level_task_id: ev.top_level_task_id.clone(),
                agent_id: ev.agent_id.clone(),
                agent_name: ev.agent_name.clone(),
                status: Some(ev.stage.as_str().to_string()),
                duration_ms: None,
                title: ev.summary.clone(),
                detail: serde_json::json!({
                    "activity_type": ev.activity_type,
                    "stage": ev.stage,
                    "detail": ev.detail,
                }),
            });
        }
    }

    items.sort_by(|a, b| {
        a.timestamp
            .cmp(&b.timestamp)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.id.cmp(&b.id))
    });
    if items.len() > win.result_limit {
        let start = items.len() - win.result_limit;
        items = items.split_off(start);
        win.meta.truncated = true;
    }

    Ok(TimelineReport {
        scope: win.meta,
        items,
    })
}

pub async fn query_traces(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<TraceListReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;
    let spans = store.list_spans(win.filter.clone()).await?;
    if spans.len() >= MAX_ANALYTICS_ROWS {
        win.meta.truncated = true;
    }
    let traces = summarize_traces(&spans, audience, win.result_limit);
    Ok(TraceListReport {
        scope: win.meta,
        traces,
    })
}

pub async fn query_trace_detail(
    store: &TelemetryStore,
    audience: &AudienceView,
    trace_id: &str,
    team_id: Option<String>,
    scope_id: Option<String>,
    through_sequence: Option<i64>,
    limit: Option<usize>,
) -> Result<Option<TraceDetailReport>, AnalyticsError> {
    let tid = trace_id.trim();
    if tid.is_empty() {
        return Err(AnalyticsError::BadRequest(
            "trace_id must not be empty.".into(),
        ));
    }
    let mut effective_team_id = clean_opt(team_id);
    let mut effective_through_seq = through_sequence;
    // F6: Honor scope_id on trace detail queries just like resolve_analytics_window.
    if let Some(sid) = clean_opt(scope_id) {
        let scope = store
            .get_scope(sid.clone())
            .await?
            .ok_or_else(|| AnalyticsError::NotFound(format!("Unknown telemetry scope: {sid}")))?;
        if let (Some(req_team), Some(scope_team)) = (&effective_team_id, &scope.team_id)
            && req_team != scope_team
        {
            return Err(AnalyticsError::BadRequest(format!(
                "Requested team_id '{req_team}' does not match scope team_id '{scope_team}'."
            )));
        }
        if effective_team_id.is_none() {
            effective_team_id = scope.team_id.clone();
        }
        effective_through_seq = Some(match effective_through_seq {
            Some(explicit) => explicit.min(scope.through_sequence),
            None => scope.through_sequence,
        });
    }
    let filter = TelemetryQueryFilter {
        team_id: effective_team_id,
        visibility: audience.visibility_filter(),
        through_sequence: effective_through_seq,
        trace_id: Some(tid.to_string()),
        limit: MAX_ANALYTICS_ROWS,
        ..TelemetryQueryFilter::default()
    };
    let spans = store.list_spans(filter).await?;
    if spans.is_empty() {
        return Ok(None);
    }
    let store_capped = spans.len() >= MAX_ANALYTICS_ROWS;
    let min_start = spans
        .iter()
        .map(|s| s.start_time_unix_nano)
        .min()
        .unwrap_or(0);
    let max_end = spans
        .iter()
        .map(|s| s.end_time_unix_nano)
        .max()
        .unwrap_or(min_start);
    let mut ordered = order_spans_depth_first(&spans, audience);
    let total_span_count = ordered.len();
    let max_span_dur = ordered.iter().map(|s| s.duration_ms).max().unwrap_or(0);
    let total_duration_ms = ((max_end.saturating_sub(min_start)) / 1_000_000)
        .max(max_span_dur)
        .max(0);
    // C116, C123: apply server-side span limit after depth-first ordering and also report
    // truncated=true when the store's MAX_ANALYTICS_ROWS cap was hit.
    let caller_truncated = if let Some(raw_limit) = limit {
        let cap = raw_limit.clamp(1, MAX_ANALYTICS_ROWS);
        if ordered.len() > cap {
            ordered.truncate(cap);
            true
        } else {
            false
        }
    } else {
        false
    };
    let truncated = store_capped || caller_truncated;
    let returned_span_count = ordered.len();
    Ok(Some(TraceDetailReport {
        trace_id: tid.to_string(),
        span_count: total_span_count,
        returned_span_count,
        truncated,
        total_duration_ms,
        spans: ordered,
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::models::{TaskActivityStage, TaskActivityType};
    use crate::retention::format_utc_iso;
    use crate::storage::sqlite::SqliteStore;
    use serde_json::json;
    use tempfile::TempDir;

    fn mk_action(
        action_id: &str,
        tool_name: &str,
        phase: ActionPhase,
        attempt: u32,
        created_at: &str,
        scope: VisibilityScope,
        owner: Option<&str>,
    ) -> TelemetryActionEvent {
        let mut ev = TelemetryActionEvent {
            action_event_id: String::new(),
            action_id: action_id.into(),
            raw_tool_use_id: Some(format!("tu_{action_id}")),
            input_fingerprint: Some(format!("fp_{tool_name}_1")),
            ingest_seq: None,
            created_at: created_at.into(),
            team_id: Some("team_a".into()),
            owner_canonical_user_id: owner.map(ToString::to_string),
            visibility_scope: scope,
            conversation_id: Some("conv_1".into()),
            top_level_task_id: Some("root_1".into()),
            task_id: Some("task_1".into()),
            parent_task_id: None,
            objective_id: None,
            agent_id: Some("agent_1".into()),
            agent_name: Some("Worker-1".into()),
            named_agent_type: Some("ResearchAgent".into()),
            tool_name: tool_name.into(),
            catalog_tool_id: Some(format!("fn:{tool_name}")),
            operation_name: Some("run".into()),
            phase,
            status: Some(phase.as_str().into()),
            duration_ms: if phase.is_terminal() { Some(120) } else { None },
            error_kind: if phase == ActionPhase::Failed {
                Some("TimeoutError".into())
            } else {
                None
            },
            denial_reason: if phase == ActionPhase::Denied {
                Some("Needs approval".into())
            } else {
                None
            },
            attempt_number: attempt,
            redacted_input_preview: Some("{\"q\":\"hello\"}".into()),
            redacted_output_preview: if phase == ActionPhase::Completed {
                Some("ok".into())
            } else {
                None
            },
            debug_input_preview: Some("{\"q\":\"hello debug\"}".into()),
            debug_output_preview: if phase == ActionPhase::Completed {
                Some("ok debug".into())
            } else {
                None
            },
            input_bytes: Some(13),
            output_bytes: Some(2),
            redaction_applied: false,
            trace_id: Some("trace_1".into()),
            span_id: Some("span_1".into()),
            metadata: json!({"note": "private"}),
        };
        ev.normalize_and_validate(512, true, 4096).unwrap();
        ev
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_turn(
        turn_id: &str,
        created_at: &str,
        model: &str,
        usage_status: UsageStatus,
        in_tok: Option<i64>,
        out_tok: Option<i64>,
        latency_ms: Option<i64>,
        failover: bool,
    ) -> TelemetryTurnRecord {
        let mut t = TelemetryTurnRecord {
            turn_id: turn_id.into(),
            ingest_seq: None,
            created_at: created_at.into(),
            team_id: Some("team_a".into()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: Some("conv_1".into()),
            top_level_task_id: Some("root_1".into()),
            task_id: Some("task_1".into()),
            parent_task_id: None,
            objective_id: None,
            schedule_id: None,
            agent_id: Some("agent_1".into()),
            agent_name: Some("Worker-1".into()),
            named_agent_type: Some("ResearchAgent".into()),
            provider: Some("anthropic".into()),
            model_id: Some(model.into()),
            usage_status,
            input_tokens: in_tok,
            output_tokens: out_tok,
            total_tokens: match (in_tok, out_tok) {
                (Some(a), Some(b)) => Some(a + b),
                _ => None,
            },
            cache_read_tokens: in_tok.map(|v| v / 2),
            cache_write_tokens: Some(0),
            reasoning_tokens: Some(0),
            latency_ms,
            first_token_ms: latency_ms.map(|v| v / 4),
            cycle_count: Some(2),
            tool_call_count: Some(1),
            failover_occurred: failover,
            failover_from_model: failover.then(|| "anthropic/claude-sonnet-4".into()),
            failover_to_model: failover.then(|| "openai/gpt-5".into()),
            failover_reason: failover.then(|| "529 overloaded".into()),
            outcome: Some("completed".into()),
            error_kind: None,
            trace_id: Some("trace_1".into()),
            span_id: Some("span_1".into()),
            metadata: json!({"secret_note": "keep private"}),
        };
        t.normalize_and_validate(512).unwrap();
        t
    }

    #[test]
    fn time_bound_and_group_by_validation_rejects_bad_inputs() {
        assert_eq!(
            parse_time_bound("2026-12-15", false).unwrap(),
            "2026-12-15T00:00:00.000000+00:00"
        );
        assert_eq!(
            parse_time_bound("2026-12-15", true).unwrap(),
            "2026-12-15T23:59:59.999999+00:00"
        );
        assert_eq!(
            parse_time_bound("2026-12-15T14:00:00+02:00", false).unwrap(),
            "2026-12-15T12:00:00.000000+00:00"
        );
        assert!(parse_time_bound("yesterday", false).is_err());

        assert_eq!(
            parse_usage_group_by(Some("model"), &AudienceView::System).unwrap(),
            UsageGroupBy::Model
        );
        assert!(parse_usage_group_by(Some("task"), &AudienceView::System).is_err());
        assert!(parse_usage_group_by(Some("agent"), &AudienceView::System).is_err());
        assert!(
            parse_usage_group_by(
                Some("bogus"),
                &AudienceView::Admin {
                    include_debug: false
                }
            )
            .is_err()
        );
    }

    #[test]
    fn correlate_handles_highest_attempt_terminal_and_clears_retry_after_completion() {
        let now = Utc::now();
        let ts = |secs: i64| format_utc_iso(now + ChronoDuration::seconds(secs));

        // 1. Paused on attempt 1, completed on attempt 2 -> completed, attempt_count = 2
        let a1_p = mk_action(
            "act_replay",
            "shell",
            ActionPhase::Proposed,
            1,
            &ts(1),
            VisibilityScope::Person,
            Some("alice"),
        );
        let a1_s = mk_action(
            "act_replay",
            "shell",
            ActionPhase::Started,
            1,
            &ts(2),
            VisibilityScope::Person,
            Some("alice"),
        );
        let a2_s = mk_action(
            "act_replay",
            "shell",
            ActionPhase::Started,
            2,
            &ts(3),
            VisibilityScope::Person,
            Some("alice"),
        );
        let a2_c = mk_action(
            "act_replay",
            "shell",
            ActionPhase::Completed,
            2,
            &ts(4),
            VisibilityScope::Person,
            Some("alice"),
        );

        // 2. C100(3): Attempt 1 ended denied, attempt 2 started and NOT yet finished -> unresolved!
        let r1_d = mk_action(
            "act_restarted",
            "shell",
            ActionPhase::Denied,
            1,
            &ts(5),
            VisibilityScope::Person,
            Some("alice"),
        );
        let r2_s = mk_action(
            "act_restarted",
            "shell",
            ActionPhase::Started,
            2,
            &ts(6),
            VisibilityScope::Person,
            Some("alice"),
        );

        // 3. C100(4): A fails -> B succeeds (is_retry=true) -> C succeeds later (is_retry=false!)
        let f1_f = mk_action(
            "act_a",
            "web_fetch",
            ActionPhase::Failed,
            1,
            &ts(7),
            VisibilityScope::Person,
            Some("alice"),
        );
        let f2_c = mk_action(
            "act_b",
            "web_fetch",
            ActionPhase::Completed,
            1,
            &ts(8),
            VisibilityScope::Person,
            Some("alice"),
        );
        let f3_c = mk_action(
            "act_c",
            "web_fetch",
            ActionPhase::Completed,
            1,
            &ts(9),
            VisibilityScope::Person,
            Some("alice"),
        );

        let events = vec![a1_p, a1_s, a2_s, a2_c, r1_d, r2_s, f1_f, f2_c, f3_c];
        let rows = correlate_actions(
            &events,
            &AudienceView::Admin {
                include_debug: false,
            },
            true,
        );
        let by_id: HashMap<&str, &CorrelatedAction> =
            rows.iter().map(|r| (r.action_id.as_str(), r)).collect();

        assert_eq!(by_id["act_replay"].final_status, "completed");
        assert_eq!(by_id["act_replay"].attempt_count, 2);
        assert_eq!(by_id["act_restarted"].final_status, "unresolved_at_freeze");
        assert!(!by_id["act_a"].is_retry);
        assert!(by_id["act_b"].is_retry);
        assert_eq!(by_id["act_b"].retry_of_action_id.as_deref(), Some("act_a"));
        assert!(!by_id["act_c"].is_retry);
        assert!(by_id["act_c"].retry_of_action_id.is_none());
    }

    /// Seeds one provider per usage style and checks every cache hit figure. The live
    /// PostgreSQL test runs it too, so both backends prove the same arithmetic.
    pub(crate) async fn assert_cache_hit_figures_per_provider(store: &TelemetryStore, team: &str) {
        let ts = format_utc_iso(Utc::now() - ChronoDuration::hours(1));
        // (provider, input, output, total, cache read, cache write, expected hit ratio)
        type Row = (
            &'static str,
            i64,
            i64,
            i64,
            Option<i64>,
            Option<i64>,
            Option<f64>,
        );
        let rows: [Row; 9] = [
            // Cached tokens are already inside the input count.
            ("openai", 1000, 100, 1100, Some(900), None, Some(0.9)),
            // A reported zero is a real miss, not an unknown.
            ("openai-codex", 1000, 100, 1100, Some(0), Some(0), Some(0.0)),
            // The total also holds separately reported reasoning, not cached tokens.
            ("xai", 1000, 100, 1300, Some(500), None, Some(0.5)),
            // Stored before input counts were converted: cached tokens are on top.
            ("bedrock", 100, 100, 1200, Some(900), Some(100), Some(0.818)),
            // The same call stored after conversion gives the same figure.
            (
                "anthropic",
                1100,
                100,
                1200,
                Some(900),
                Some(100),
                Some(0.818),
            ),
            // Zero cache reads are left out for Gemini, also when another provider serves it.
            ("gemini", 500, 50, 550, None, None, Some(0.0)),
            ("proxy", 500, 50, 550, None, None, Some(0.0)),
            // Nothing was reported, so the figure is unknown.
            ("litellm", 400, 40, 440, None, None, None),
            // No usable total, but cached tokens cannot exceed an input that includes them.
            ("custom", 100, 10, 0, Some(300), None, Some(0.75)),
        ];
        let turns = rows
            .iter()
            .map(|&(provider, input, output, total, read, write, _)| {
                let mut turn = mk_turn(
                    &format!("{team}_{provider}"),
                    &ts,
                    if provider == "proxy" {
                        "google/Gemini-3"
                    } else {
                        "model"
                    },
                    UsageStatus::Observed,
                    Some(input),
                    Some(output),
                    Some(10),
                    false,
                );
                turn.team_id = Some(team.into());
                turn.provider = Some(provider.into());
                turn.total_tokens = Some(total);
                turn.cache_read_tokens = read;
                turn.cache_write_tokens = write;
                turn.into_checked(512).unwrap()
            })
            .collect();
        store.upsert_turns(turns).await.unwrap();

        let view = AudienceView::Admin {
            include_debug: false,
        };
        let req = AnalyticsRequest {
            team_id: Some(team.into()),
            group_by: Some("provider".into()),
            ..AnalyticsRequest::default()
        };
        let report = query_usage(store, &view, &req).await.unwrap();
        for (provider, .., expected) in rows {
            let group = report
                .groups
                .iter()
                .find(|g| g.group_key == provider)
                .unwrap();
            assert_eq!(group.cache_hit_ratio, expected, "{provider}");
        }
        // Every input count includes cached tokens; the unknown turn is left out of the ratio.
        assert_eq!(report.totals.input_tokens, 7_000);
        assert_eq!(report.totals.cache_measured_input_tokens, 6_600);
        assert_eq!(report.totals.cache_read_tokens, 3_500);
        assert_eq!(report.totals.cache_hit_ratio, Some(0.53));

        // Single turns show the same input counts.
        let listed = store
            .list_turns(TelemetryQueryFilter {
                team_id: Some(team.into()),
                ..TelemetryQueryFilter::default()
            })
            .await
            .unwrap();
        let listed_input: i64 = listed.iter().filter_map(|t| t.input_tokens).sum();
        assert_eq!(listed_input, report.totals.input_tokens);
    }

    #[tokio::test]
    async fn cache_hit_figures_count_cached_tokens_once_on_sqlite() {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("telemetry_cache.db");
        let store = TelemetryStore::Sqlite(SqliteStore::open_rw(&db).await.unwrap());
        assert_cache_hit_figures_per_provider(&store, "team_cache").await;
    }

    #[tokio::test]
    async fn c94_exact_sql_totals_exceed_5000_row_sample_cap_on_sqlite() {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("telemetry_big.db");
        let store = TelemetryStore::Sqlite(SqliteStore::open_rw(&db).await.unwrap());
        let now = Utc::now();
        let ts = format_utc_iso(now - ChronoDuration::hours(2));

        // Seed 6,000 turns (exceeds 5,000 sample cap!) in batches of 500
        for batch_idx in 0..12 {
            let mut batch = Vec::with_capacity(500);
            for i in 0..500 {
                let id = batch_idx * 500 + i;
                let t = mk_turn(
                    &format!("turn_{id:05}"),
                    &ts,
                    "claude-sonnet-4",
                    if id % 10 == 0 {
                        UsageStatus::Missing
                    } else {
                        UsageStatus::Observed
                    },
                    if id % 10 == 0 { None } else { Some(100) },
                    if id % 10 == 0 { None } else { Some(50) },
                    Some(200),
                    id % 100 == 0,
                )
                .into_checked(512)
                .unwrap();
                batch.push(t);
            }
            store.upsert_turns(batch).await.unwrap();
        }

        // Seed 2,000 four-phase actions (= 8,000 action rows > 5,000!): 1500 completed, 300 failed, 200 denied
        for batch_idx in 0..20 {
            let mut batch = Vec::with_capacity(400);
            for i in 0..100 {
                let id = batch_idx * 100 + i;
                let aid = format!("act_{id:04}");
                let terminal = if id < 1500 {
                    ActionPhase::Completed
                } else if id < 1800 {
                    ActionPhase::Failed
                } else {
                    ActionPhase::Denied
                };
                for phase in [
                    ActionPhase::Proposed,
                    ActionPhase::Allowed,
                    ActionPhase::Started,
                    terminal,
                ] {
                    batch.push(
                        mk_action(
                            &aid,
                            "shell",
                            phase,
                            1,
                            &ts,
                            VisibilityScope::Person,
                            Some("alice"),
                        )
                        .into_checked(512, false, 4096)
                        .unwrap(),
                    );
                }
            }
            store.upsert_actions(batch).await.unwrap();
        }

        let req = AnalyticsRequest {
            team_id: Some("team_a".into()),
            ..AnalyticsRequest::default()
        };
        let summary = query_summary(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &req,
        )
        .await
        .unwrap();
        assert_eq!(summary.counts.turns, 6_000);
        assert_eq!(summary.usage_totals.observed_turns, 5_400);
        assert_eq!(summary.usage_totals.missing_turns, 600);
        assert_eq!(summary.usage_totals.input_tokens, 540_000);
        assert_eq!(summary.usage_totals.output_tokens, 270_000);
        assert_eq!(summary.usage_totals.total_tokens, 810_000);
        assert_eq!(summary.usage_totals.failover_count, 60);
        assert!(summary.scope.percentiles_sampled);

        assert_eq!(summary.counts.actions, 2_000);
        assert_eq!(summary.counts.completed_actions, 1_500);
        assert_eq!(summary.counts.failed_actions, 300);
        assert_eq!(summary.counts.denied_actions, 200);
        assert_eq!(summary.counts.unresolved_actions, 0);
    }

    #[tokio::test]
    async fn c97_retention_aged_out_false_on_fresh_store_and_true_after_scope_deletion() {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("telemetry_ret.db");
        let store = TelemetryStore::Sqlite(SqliteStore::open_rw(&db).await.unwrap());
        let now = Utc::now();
        let t_old = format_utc_iso(now - ChronoDuration::days(2));
        let t_new = format_utc_iso(now - ChronoDuration::hours(1));

        store
            .upsert_turns(vec![
                mk_turn(
                    "t_old",
                    &t_old,
                    "claude-sonnet-4",
                    UsageStatus::Observed,
                    Some(100),
                    Some(20),
                    Some(200),
                    false,
                )
                .into_checked(512)
                .unwrap(),
                mk_turn(
                    "t_new",
                    &t_new,
                    "claude-sonnet-4",
                    UsageStatus::Observed,
                    Some(100),
                    Some(20),
                    Some(200),
                    false,
                )
                .into_checked(512)
                .unwrap(),
            ])
            .await
            .unwrap();

        // 1. Fresh store (rows 2 days old, default 7-day window, retention never deleted anything) -> FALSE!
        let fresh = query_summary(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &AnalyticsRequest {
                team_id: Some("team_a".into()),
                ..AnalyticsRequest::default()
            },
        )
        .await
        .unwrap();
        assert!(!fresh.scope.retention_aged_out);

        // 2. Saved scope recording lower bounds at creation -> FALSE before delete, TRUE after oldest row deleted!
        let bounds = capture_scope_lower_bounds(&store, Some("team_a"), None)
            .await
            .unwrap();
        let mut filters = Map::new();
        filters.insert(SCOPE_LOWER_BOUNDS_KEY.into(), Value::Object(bounds));
        let freeze_seq = store.current_max_seq().await.unwrap();
        let scope = store
            .create_scope(TelemetryScope {
                scope_id: "scope_c97".into(),
                name: "C97".into(),
                description: None,
                created_at: format_utc_iso(now),
                created_by: Some("admin".into()),
                team_id: Some("team_a".into()),
                through_sequence: freeze_seq,
                filters: Value::Object(filters),
            })
            .await
            .unwrap();

        let before_del = query_summary(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &AnalyticsRequest {
                team_id: Some("team_a".into()),
                scope_id: Some(scope.scope_id.clone()),
                ..AnalyticsRequest::default()
            },
        )
        .await
        .unwrap();
        assert!(!before_del.scope.retention_aged_out);

        // C107: Narrowing query-time --since on an undeleted saved scope MUST NOT report aged-out
        // (both when newer rows exist after --since and when zero rows exist after --since).
        for narrow_since in [
            (now - ChronoDuration::hours(12)).to_rfc3339_opts(SecondsFormat::Micros, false),
            (now + ChronoDuration::hours(1)).to_rfc3339_opts(SecondsFormat::Micros, false),
        ] {
            let narrowed = query_summary(
                &store,
                &AudienceView::Admin {
                    include_debug: false,
                },
                &AnalyticsRequest {
                    team_id: Some("team_a".into()),
                    scope_id: Some(scope.scope_id.clone()),
                    since: Some(narrow_since),
                    ..AnalyticsRequest::default()
                },
            )
            .await
            .unwrap();
            assert!(
                !narrowed.scope.retention_aged_out,
                "narrowing --since on an undeleted saved scope must report retention_aged_out=false"
            );
        }

        // Simulate retention deleting the oldest turn row!
        let deleted = store
            .delete_rows_by_pks(RetentionTable::TelemetryTurns, vec!["t_old".into()])
            .await
            .unwrap();
        assert_eq!(deleted, 1);

        let after_del = query_summary(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &AnalyticsRequest {
                team_id: Some("team_a".into()),
                scope_id: Some(scope.scope_id.clone()),
                ..AnalyticsRequest::default()
            },
        )
        .await
        .unwrap();
        assert!(after_del.scope.retention_aged_out);

        // 3. Frozen scope also verifies unresolved_at_freeze and post-freeze exclusion
        let t_post = format_utc_iso(now);
        store
            .upsert_activity_events(vec![TaskActivityEvent {
                activity_event_id: "evt_post".into(),
                message_class: "TaskActivityEvent".into(),
                created_at: t_post,
                sequence: 1,
                team_id: Some("team_a".into()),
                manager_agent_id: None,
                manager_name: None,
                top_level_task_id: Some("root_1".into()),
                task_id: Some("task_1".into()),
                parent_task_id: None,
                objective_id: None,
                objective_title: None,
                correlation_id: None,
                conversation_id: None,
                session_key: None,
                agent_id: None,
                agent_name: None,
                named_agent_type: None,
                activity_type: TaskActivityType::Completed,
                stage: TaskActivityStage::Completed,
                summary: "Post".into(),
                detail: None,
                user_visible: true,
                trace_id: None,
                span_id: None,
                details: json!({}),
            }])
            .await
            .unwrap();
        assert_eq!(after_del.counts.turns, 1);

        // 4. C101: Bounded scope with filters.since survives deletion of rows OLDER than since
        // (retention_aged_out stays FALSE), and flips TRUE only when a row INSIDE the scope is deleted.
        let t_ancient = format_utc_iso(now - ChronoDuration::days(45));
        let t_since = (now - ChronoDuration::days(7)).to_rfc3339_opts(SecondsFormat::Micros, false);
        let t_inside_1 = format_utc_iso(now - ChronoDuration::days(5));
        let t_inside_2 = format_utc_iso(now - ChronoDuration::days(1));
        store
            .upsert_turns(vec![
                mk_turn(
                    "t_ancient",
                    &t_ancient,
                    "claude-sonnet-4",
                    UsageStatus::Observed,
                    Some(10),
                    Some(5),
                    Some(100),
                    false,
                )
                .into_checked(512)
                .unwrap(),
                mk_turn(
                    "t_inside_1",
                    &t_inside_1,
                    "claude-sonnet-4",
                    UsageStatus::Observed,
                    Some(10),
                    Some(5),
                    Some(100),
                    false,
                )
                .into_checked(512)
                .unwrap(),
                mk_turn(
                    "t_inside_2",
                    &t_inside_2,
                    "claude-sonnet-4",
                    UsageStatus::Observed,
                    Some(10),
                    Some(5),
                    Some(100),
                    false,
                )
                .into_checked(512)
                .unwrap(),
            ])
            .await
            .unwrap();
        let bounded_bounds = capture_scope_lower_bounds(&store, Some("team_a"), Some(&t_since))
            .await
            .unwrap();
        let mut bounded_filters = Map::new();
        bounded_filters.insert("since".into(), Value::String(t_since.clone()));
        bounded_filters.insert(SCOPE_LOWER_BOUNDS_KEY.into(), Value::Object(bounded_bounds));
        let bounded_seq = store.current_max_seq().await.unwrap();
        let bounded_scope = store
            .create_scope(TelemetryScope {
                scope_id: "scope_c101_bounded".into(),
                name: "C101-bounded".into(),
                description: None,
                created_at: format_utc_iso(now),
                created_by: Some("admin".into()),
                team_id: Some("team_a".into()),
                through_sequence: bounded_seq,
                filters: Value::Object(bounded_filters),
            })
            .await
            .unwrap();

        // Deleting pre-since row `t_ancient` MUST NOT flip retention_aged_out to true!
        assert_eq!(
            store
                .delete_rows_by_pks(RetentionTable::TelemetryTurns, vec!["t_ancient".into()])
                .await
                .unwrap(),
            1
        );
        let after_pre_since_del = query_summary(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &AnalyticsRequest {
                team_id: Some("team_a".into()),
                scope_id: Some(bounded_scope.scope_id.clone()),
                ..AnalyticsRequest::default()
            },
        )
        .await
        .unwrap();
        assert!(
            !after_pre_since_del.scope.retention_aged_out,
            "pruning rows older than scope.since must not trigger retention_aged_out"
        );

        // Deleting `t_inside_1` (oldest row INSIDE the bounded scope) MUST flip retention_aged_out to true!
        assert_eq!(
            store
                .delete_rows_by_pks(RetentionTable::TelemetryTurns, vec!["t_inside_1".into()])
                .await
                .unwrap(),
            1
        );
        let after_in_scope_del = query_summary(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &AnalyticsRequest {
                team_id: Some("team_a".into()),
                scope_id: Some(bounded_scope.scope_id.clone()),
                ..AnalyticsRequest::default()
            },
        )
        .await
        .unwrap();
        assert!(
            after_in_scope_del.scope.retention_aged_out,
            "deleting oldest row inside bounded scope must flip retention_aged_out=true"
        );
    }

    #[tokio::test]
    async fn c115_c116_deep_span_chain_is_iterative_and_respects_limit() {
        let dir = TempDir::new().unwrap();
        let store = TelemetryStore::Sqlite(
            SqliteStore::open_rw(&dir.path().join("deep.db"))
                .await
                .unwrap(),
        );
        let trace_id = "dddddddddddddddddddddddddddddddd";
        let now_iso = format_utc_iso(Utc::now());
        let base_ns: i64 = 1_750_000_000_000_000_000;

        // Insert a 5,000-span linear parent chain in 500-span chunks (matching OTLP ingest).
        for chunk_start in (0usize..5_000).step_by(500) {
            let batch: Vec<crate::models::Checked<TelemetrySpan>> = (chunk_start
                ..(chunk_start + 500))
                .map(|i| {
                    let span_id = format!("{i:016x}");
                    let parent_span_id = if i == 0 {
                        None
                    } else {
                        Some(format!("{:016x}", i - 1))
                    };
                    TelemetrySpan {
                        span_row_id: format!("{trace_id}:{span_id}"),
                        ingest_seq: None,
                        trace_id: trace_id.to_string(),
                        span_id,
                        parent_span_id,
                        service_name: Some("ua".into()),
                        scope_name: Some("ua.test".into()),
                        name: format!("span_{i}"),
                        kind: 1,
                        start_time_unix_nano: base_ns + (i as i64) * 1_000_000,
                        end_time_unix_nano: base_ns + (i as i64 + 1) * 1_000_000,
                        duration_ms: 1,
                        status_code: 1,
                        status_message: None,
                        created_at: now_iso.clone(),
                        team_id: Some("team_a".into()),
                        owner_canonical_user_id: Some("alice".into()),
                        visibility_scope: VisibilityScope::Person,
                        top_level_task_id: None,
                        task_id: None,
                        agent_id: None,
                        attributes: serde_json::json!({}),
                        events: Vec::new(),
                        resource: serde_json::json!({}),
                    }
                    .into_checked()
                    .unwrap()
                })
                .collect();
            store.upsert_spans(batch).await.unwrap();
        }

        // Unbounded query must survive a 5,000-deep chain without stack overflow (C115).
        // Because 5,000 == MAX_ANALYTICS_ROWS, store_capped marks truncated=true (C123).
        let full = query_trace_detail(
            &store,
            &AudienceView::Person {
                owner: "alice".into(),
            },
            trace_id,
            Some("team_a".into()),
            None,
            None,
            None,
        )
        .await
        .unwrap()
        .expect("trace exists");
        assert_eq!(full.span_count, 5_000);
        assert_eq!(full.returned_span_count, 5_000);
        assert!(full.truncated);
        assert_eq!(full.spans.len(), 5_000);
        assert_eq!(full.spans.iter().map(|s| s.depth).max(), Some(4_999));

        // Bounded query cuts on the server while keeping total span_count intact (C116).
        let capped = query_trace_detail(
            &store,
            &AudienceView::Person {
                owner: "alice".into(),
            },
            trace_id,
            Some("team_a".into()),
            None,
            None,
            Some(40),
        )
        .await
        .unwrap()
        .expect("trace exists");
        assert_eq!(capped.span_count, 5_000);
        assert_eq!(capped.returned_span_count, 40);
        assert!(capped.truncated);
        assert_eq!(capped.spans.len(), 40);
        assert_eq!(capped.spans.first().unwrap().depth, 0);
        assert_eq!(capped.spans.last().unwrap().depth, 39);

        // Adding 100 more spans (5,100 total > MAX_ANALYTICS_ROWS) keeps truncated=true (C123).
        let extra: Vec<crate::models::Checked<TelemetrySpan>> = (5_000usize..5_100)
            .map(|i| {
                let span_id = format!("{i:016x}");
                TelemetrySpan {
                    span_row_id: format!("{trace_id}:{span_id}"),
                    ingest_seq: None,
                    trace_id: trace_id.to_string(),
                    span_id,
                    parent_span_id: Some(format!("{:016x}", i - 1)),
                    service_name: Some("ua".into()),
                    scope_name: Some("ua.test".into()),
                    name: format!("span_{i}"),
                    kind: 1,
                    start_time_unix_nano: base_ns + (i as i64) * 1_000_000,
                    end_time_unix_nano: base_ns + (i as i64 + 1) * 1_000_000,
                    duration_ms: 1,
                    status_code: 1,
                    status_message: None,
                    created_at: now_iso.clone(),
                    team_id: Some("team_a".into()),
                    owner_canonical_user_id: Some("alice".into()),
                    visibility_scope: VisibilityScope::Person,
                    top_level_task_id: None,
                    task_id: None,
                    agent_id: None,
                    attributes: serde_json::json!({}),
                    events: Vec::new(),
                    resource: serde_json::json!({}),
                }
                .into_checked()
                .unwrap()
            })
            .collect();
        store.upsert_spans(extra).await.unwrap();
        let over_cap = query_trace_detail(
            &store,
            &AudienceView::Person {
                owner: "alice".into(),
            },
            trace_id,
            Some("team_a".into()),
            None,
            None,
            None,
        )
        .await
        .unwrap()
        .expect("trace exists");
        assert_eq!(over_cap.span_count, MAX_ANALYTICS_ROWS);
        assert_eq!(over_cap.returned_span_count, MAX_ANALYTICS_ROWS);
        assert!(over_cap.truncated);
    }

    #[test]
    fn f8_correlate_actions_does_not_leak_prior_attempt_failure_or_output_onto_later_attempt() {
        let mut a1_fail: TelemetryActionEvent = serde_json::from_value(serde_json::json!({
            "action_id": "act_replay",
            "tool_name": "web_search",
            "phase": "failed",
            "attempt_number": 1,
            "created_at": "2026-04-22T12:00:01+00:00",
            "team_id": "team_a",
            "visibility_scope": "person",
            "owner_canonical_user_id": "alice",
            "duration_ms": 999,
            "error_kind": "TimeoutError",
            "denial_reason": "old denial",
            "redacted_output_preview": "attempt-1-error-output",
            "debug_output_preview": "attempt-1-debug-output",
            "output_bytes": 123
        }))
        .unwrap();
        a1_fail.normalize_and_validate(512, true, 4096).unwrap();

        // Case 1: attempt 2 completes with its own duration and no output preview -> attempt 1 failure fields MUST NOT leak.
        let mut a2_ok: TelemetryActionEvent = serde_json::from_value(serde_json::json!({
            "action_id": "act_replay",
            "tool_name": "web_search",
            "phase": "completed",
            "attempt_number": 2,
            "created_at": "2026-04-22T12:00:02+00:00",
            "team_id": "team_a",
            "visibility_scope": "person",
            "owner_canonical_user_id": "alice",
            "duration_ms": 42
        }))
        .unwrap();
        a2_ok.normalize_and_validate(512, true, 4096).unwrap();

        let correlated = correlate_actions(
            &[a1_fail.clone(), a2_ok],
            &AudienceView::Admin {
                include_debug: true,
            },
            false,
        );
        assert_eq!(correlated.len(), 1);
        let row = &correlated[0];
        assert_eq!(row.final_status, "completed");
        assert_eq!(row.attempt_count, 2);
        assert_eq!(row.duration_ms, Some(42));
        assert_eq!(row.error_kind, None);
        assert_eq!(row.denial_reason, None);
        assert_eq!(row.redacted_output_preview, None);
        assert_eq!(row.debug_output_preview, None);
        assert_eq!(row.output_bytes, None);

        // Case 2: attempt 2 started (unresolved) -> attempt 1 duration/error/output MUST NOT leak.
        let mut a2_start: TelemetryActionEvent = serde_json::from_value(serde_json::json!({
            "action_id": "act_replay",
            "tool_name": "web_search",
            "phase": "started",
            "attempt_number": 2,
            "created_at": "2026-04-22T12:00:02+00:00",
            "team_id": "team_a",
            "visibility_scope": "person",
            "owner_canonical_user_id": "alice"
        }))
        .unwrap();
        a2_start.normalize_and_validate(512, true, 4096).unwrap();

        let unresolved = correlate_actions(
            &[a1_fail, a2_start],
            &AudienceView::Admin {
                include_debug: true,
            },
            false,
        );
        assert_eq!(unresolved[0].final_status, "unresolved");
        assert_eq!(unresolved[0].duration_ms, None);
        assert_eq!(unresolved[0].error_kind, None);
        assert_eq!(unresolved[0].denial_reason, None);
        assert_eq!(unresolved[0].redacted_output_preview, None);
        assert_eq!(unresolved[0].output_bytes, None);
    }

    #[tokio::test]
    async fn f6_query_trace_detail_enforces_scope_watermark_and_missing_scope() {
        let dir = TempDir::new().unwrap();
        let store = TelemetryStore::Sqlite(
            SqliteStore::open_rw(&dir.path().join("scope_trace.db"))
                .await
                .unwrap(),
        );
        let trace_id = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
        let now_iso = format_utc_iso(Utc::now());
        let mk_span = |sid: &str, parent: Option<&str>, offset_ms: i64| {
            TelemetrySpan {
                span_row_id: format!("{trace_id}:{sid}"),
                ingest_seq: None,
                trace_id: trace_id.to_string(),
                span_id: sid.to_string(),
                parent_span_id: parent.map(ToString::to_string),
                service_name: Some("ua".into()),
                scope_name: None,
                name: format!("span_{sid}"),
                kind: 1,
                start_time_unix_nano: 1_750_000_000_000_000_000 + offset_ms * 1_000_000,
                end_time_unix_nano: 1_750_000_000_000_000_000 + (offset_ms + 10) * 1_000_000,
                duration_ms: 10,
                status_code: 1,
                status_message: None,
                created_at: now_iso.clone(),
                team_id: Some("team_a".into()),
                owner_canonical_user_id: Some("alice".into()),
                visibility_scope: VisibilityScope::Person,
                top_level_task_id: None,
                task_id: None,
                agent_id: None,
                attributes: serde_json::json!({}),
                events: vec![],
                resource: serde_json::json!({}),
            }
            .into_checked()
            .unwrap()
        };

        store
            .upsert_spans(vec![mk_span("0000000000000001", None, 0)])
            .await
            .unwrap();
        let freeze_seq = store.current_max_seq().await.unwrap();
        let scope = store
            .create_scope(TelemetryScope {
                scope_id: "scope_f6_trace".into(),
                name: "frozen_trace".into(),
                description: None,
                created_at: now_iso.clone(),
                created_by: Some("admin".into()),
                team_id: Some("team_a".into()),
                through_sequence: freeze_seq,
                filters: serde_json::json!({}),
            })
            .await
            .unwrap();
        // Ingest a second span AFTER the frozen scope watermark.
        store
            .upsert_spans(vec![mk_span(
                "0000000000000002",
                Some("0000000000000001"),
                20,
            )])
            .await
            .unwrap();

        let frozen = query_trace_detail(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            trace_id,
            Some("team_a".into()),
            Some(scope.scope_id.clone()),
            None,
            None,
        )
        .await
        .unwrap()
        .expect("trace exists at frozen watermark");
        assert_eq!(frozen.span_count, 1);
        assert_eq!(frozen.spans[0].span_id, "0000000000000001");

        // Unknown scope must return NotFound (never silently ignored).
        let err = query_trace_detail(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            trace_id,
            Some("team_a".into()),
            Some("scope_does_not_exist".into()),
            None,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, AnalyticsError::NotFound(_)));
    }
}

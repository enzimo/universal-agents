//! Backend-neutral telemetry analytics engine with strict audience visibility isolation (C05, C06, C07, C91).
//!
//! Shared by HTTP query APIs (`http.rs`), operator CLI (`cli.rs`), and upgraded web dashboards:
//! - Bounded default 7-day window and scan caps (`MAX_ANALYTICS_ROWS = 5_000`) so analytics
//!   queries stay fast and memory-bounded on large stores.
//! - Frozen-upper-bound analysis scopes (`COALESCE(ingest_seq, 0) <= through_sequence`) with
//!   explicit `oldest_retained_created_at`, `retention_aged_out`, and `"unresolved_at_freeze"`
//!   status for actions without a terminal phase at or before `through_sequence`.
//! - Unified tool-action correlation across phases (`proposed`/`allowed`/`denied`/`started`/
//!   `completed`/`failed`), handling interrupt/resume replays (`attempt_number` > 1) and detecting
//!   same-task retries by `(tool_name, input_fingerprint)`.
//! - Raw token usage & coverage grouping (`observed`/`partial`/`missing`, cache hit ratio, latency
//!   percentiles, failovers) with zero dollar pricing tables.
//! - Structural observations and multi-step `skill_candidates` safe for system-agent review.

use crate::models::{
    ActionPhase, TaskActivityEvent, TelemetryActionEvent, TelemetryScope, TelemetrySpan,
    TelemetryTurnRecord, UsageStatus, VisibilityScope,
};
use crate::retention::format_utc_iso;
use crate::storage::{
    RecentEventsFilter, RetentionTable, StorageError, TelemetryQueryFilter, TelemetryStore,
    TelemetryVisibilityFilter,
};
use chrono::{Duration as ChronoDuration, Utc};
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
/// Maximum raw rows scanned per table inside one analytics computation.
pub const MAX_ANALYTICS_ROWS: usize = 5_000;

/// Strict audience lens determining both SQL visibility filtering and per-row field projection (C05).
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
    pub trace_id: Option<String>,
    pub group_by: Option<String>,
    pub limit: Option<usize>,
}

/// Metadata documenting the effective time window, frozen upper bound, and retention coverage (C07).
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

/// Resolve scope watermarks, default 7-day window, team consistency, and retention age-out (C07).
pub async fn resolve_analytics_window(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<ResolvedWindow, AnalyticsError> {
    let mut team_id = clean_opt(req.team_id.clone());
    let mut since = clean_opt(req.since.clone());
    let mut until = clean_opt(req.until.clone());
    let mut through_sequence = req.through_sequence;
    let mut task_id = clean_opt(req.task_id.clone());
    let mut top_level_task_id = clean_opt(req.top_level_task_id.clone());
    let mut conversation_id = if matches!(audience, AudienceView::System | AudienceView::User) {
        // System/User audiences never filter by or reveal conversation IDs.
        None
    } else {
        clean_opt(req.conversation_id.clone())
    };
    let mut agent_id = clean_opt(req.agent_id.clone());
    let mut named_agent_type = clean_opt(req.named_agent_type.clone());
    let mut provider = clean_opt(req.provider.clone());
    let mut model_id = clean_opt(req.model_id.clone());
    let mut tool_name = clean_opt(req.tool_name.clone());
    let trace_id = clean_opt(req.trace_id.clone());

    let mut resolved_scope: Option<TelemetryScope> = None;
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
            if since.is_none() {
                since = take_str("since");
            }
            if until.is_none() {
                until = take_str("until");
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

    let has_specific_entity = task_id.is_some()
        || top_level_task_id.is_some()
        || conversation_id.is_some()
        || trace_id.is_some()
        || resolved_scope.is_some();
    if since.is_none() && !has_specific_entity {
        let default_since = Utc::now() - ChronoDuration::days(DEFAULT_ANALYTICS_WINDOW_DAYS);
        since = Some(format_utc_iso(default_since));
    }

    let mut oldest_retained: Option<String> = None;
    for table in RetentionTable::ALL {
        if let Some(ts) = store.oldest_row_timestamp(table).await? {
            oldest_retained = match oldest_retained {
                None => Some(ts),
                Some(cur) if ts < cur => Some(ts),
                Some(cur) => Some(cur),
            };
        }
    }

    // Check if retention has already aged out rows older than the requested lower bound or scope creation.
    let reference_lower = since
        .as_deref()
        .or_else(|| resolved_scope.as_ref().map(|s| s.created_at.as_str()));
    let retention_aged_out = match (reference_lower, oldest_retained.as_deref()) {
        (Some(lower), Some(oldest)) => oldest > lower,
        _ => false,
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

/// Correlated view of one tool call across all its lifecycle phases and attempts (C06, C07, C91).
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

/// Internal intermediate struct keeping `raw_fingerprint` for retry detection before audience stripping.
struct RawCorrelatedAction {
    action: CorrelatedAction,
    raw_fingerprint: Option<String>,
    latest_seq: i64,
}

/// Correlate raw `TelemetryActionEvent` rows into unified per-call actions with retry detection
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

        // Determine if ANY event (especially on the latest replay attempt, C91(3)) reached a terminal phase.
        let latest_terminal = group.iter().rev().find(|e| e.phase.is_terminal()).copied();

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

        // Choose strictest scope if events ever disagree (fail closed to PrivateUnowned).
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

        let duration_ms = group.iter().rev().find_map(|e| e.duration_ms);
        let input_bytes = group.iter().find_map(|e| e.input_bytes);
        let output_bytes = group.iter().rev().find_map(|e| e.output_bytes);
        let redaction_applied = group.iter().any(|e| e.redaction_applied);

        let action = CorrelatedAction {
            action_id: action_id.to_string(),
            raw_tool_use_id: first_some(|e| e.raw_tool_use_id.as_deref()),
            // C91(4): input_fingerprint is owner-private / admin-only free-text class.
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
            error_kind: last_some(|e| e.error_kind.as_deref()),
            denial_reason: if allow_free {
                last_some(|e| e.denial_reason.as_deref())
            } else {
                None
            },
            is_retry: false,
            retry_of_action_id: None,
            redacted_input_preview: if allow_free {
                first_some(|e| e.redacted_input_preview.as_deref())
            } else {
                None
            },
            redacted_output_preview: if allow_free {
                last_some(|e| e.redacted_output_preview.as_deref())
            } else {
                None
            },
            debug_input_preview: if allow_debug {
                first_some(|e| e.debug_input_preview.as_deref())
            } else {
                None
            },
            debug_output_preview: if allow_debug {
                last_some(|e| e.debug_output_preview.as_deref())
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

    // Chronological order for same-task retry detection (C06).
    correlated.sort_by(|a, b| {
        a.action
            .started_at
            .cmp(&b.action.started_at)
            .then_with(|| a.latest_seq.cmp(&b.latest_seq))
            .then_with(|| a.action.action_id.cmp(&b.action.action_id))
    });

    // Track most recent failed/denied action per (task_id, tool_name, raw_fingerprint).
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
            if matches!(item.action.final_status.as_str(), "failed" | "denied") {
                last_failed.insert(key, item.action.action_id.clone());
            }
        }
    }

    // Return newest-first for API display consistency.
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

/// Raw token usage & latency bucket (no dollar pricing tables).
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
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub reasoning_tokens: i64,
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
}

#[derive(Default)]
struct UsageAcc {
    provider: Option<String>,
    model_id: Option<String>,
    turn_count: u64,
    observed_turns: u64,
    partial_turns: u64,
    missing_turns: u64,
    input_tokens: i64,
    output_tokens: i64,
    total_tokens: i64,
    cache_read_tokens: i64,
    cache_write_tokens: i64,
    reasoning_tokens: i64,
    failover_count: u64,
    failed_turns: u64,
    paused_turns: u64,
    cancelled_turns: u64,
    total_tool_calls: i64,
    cycle_sum: i64,
    cycle_samples: u64,
    latencies: Vec<i64>,
    first_tokens: Vec<i64>,
}

impl UsageAcc {
    fn add(&mut self, turn: &TelemetryTurnRecord) {
        if self.provider.is_none() {
            self.provider = turn.provider.clone();
        }
        if self.model_id.is_none() {
            self.model_id = turn.model_id.clone();
        }
        self.turn_count += 1;
        match turn.usage_status {
            UsageStatus::Observed => self.observed_turns += 1,
            UsageStatus::Partial => self.partial_turns += 1,
            UsageStatus::Missing => self.missing_turns += 1,
        }
        self.input_tokens = self
            .input_tokens
            .saturating_add(turn.input_tokens.unwrap_or(0));
        self.output_tokens = self
            .output_tokens
            .saturating_add(turn.output_tokens.unwrap_or(0));
        let turn_total = turn.total_tokens.unwrap_or_else(|| {
            turn.input_tokens
                .unwrap_or(0)
                .saturating_add(turn.output_tokens.unwrap_or(0))
        });
        self.total_tokens = self.total_tokens.saturating_add(turn_total);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(turn.cache_read_tokens.unwrap_or(0));
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(turn.cache_write_tokens.unwrap_or(0));
        self.reasoning_tokens = self
            .reasoning_tokens
            .saturating_add(turn.reasoning_tokens.unwrap_or(0));
        if turn.failover_occurred {
            self.failover_count += 1;
        }
        match turn.outcome.as_deref() {
            Some("failed") => self.failed_turns += 1,
            Some("paused") => self.paused_turns += 1,
            Some("cancelled") => self.cancelled_turns += 1,
            _ => {}
        }
        self.total_tool_calls = self
            .total_tool_calls
            .saturating_add(turn.tool_call_count.unwrap_or(0));
        if let Some(c) = turn.cycle_count {
            self.cycle_sum = self.cycle_sum.saturating_add(c);
            self.cycle_samples += 1;
        }
        if let Some(lat) = turn.latency_ms {
            self.latencies.push(lat);
        }
        if let Some(ft) = turn.first_token_ms {
            self.first_tokens.push(ft);
        }
    }

    fn finish(mut self, group_key: String) -> UsageBucket {
        let coverage = if self.turn_count > 0 {
            ((self.observed_turns as f64 / self.turn_count as f64) * 1000.0).round() / 10.0
        } else {
            0.0
        };
        let cache_denom = self.cache_read_tokens.saturating_add(self.input_tokens);
        let cache_hit_ratio = if cache_denom > 0 && self.cache_read_tokens > 0 {
            Some(((self.cache_read_tokens as f64 / cache_denom as f64) * 1000.0).round() / 1000.0)
        } else {
            None
        };
        let avg_cycles = if self.cycle_samples > 0 {
            Some(((self.cycle_sum as f64 / self.cycle_samples as f64) * 100.0).round() / 100.0)
        } else {
            None
        };
        let latency_p50_ms = percentile_i64(&mut self.latencies, 0.50);
        let latency_p95_ms = percentile_i64(&mut self.latencies, 0.95);
        let latency_max_ms = self.latencies.iter().copied().max();
        let first_token_p50_ms = percentile_i64(&mut self.first_tokens, 0.50);
        let first_token_p95_ms = percentile_i64(&mut self.first_tokens, 0.95);
        UsageBucket {
            group_key,
            provider: self.provider,
            model_id: self.model_id,
            turn_count: self.turn_count,
            observed_turns: self.observed_turns,
            partial_turns: self.partial_turns,
            missing_turns: self.missing_turns,
            usage_coverage_pct: coverage,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            total_tokens: self.total_tokens,
            cache_read_tokens: self.cache_read_tokens,
            cache_write_tokens: self.cache_write_tokens,
            reasoning_tokens: self.reasoning_tokens,
            cache_hit_ratio,
            failover_count: self.failover_count,
            failed_turns: self.failed_turns,
            paused_turns: self.paused_turns,
            cancelled_turns: self.cancelled_turns,
            total_tool_calls: self.total_tool_calls,
            avg_cycles_per_turn: avg_cycles,
            latency_p50_ms,
            latency_p95_ms,
            latency_max_ms,
            first_token_p50_ms,
            first_token_p95_ms,
        }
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

pub fn aggregate_usage(
    turns: &[TelemetryTurnRecord],
    group_by: &str,
    scope: AnalyticsScopeMetadata,
) -> UsageReport {
    let normalized_group = match group_by.trim().to_ascii_lowercase().as_str() {
        "agent" => "agent",
        "agent_type" | "named_agent_type" => "agent_type",
        "task" => "task",
        "day" | "date" => "day",
        _ => "model",
    };

    let mut total_acc = UsageAcc::default();
    let mut grouped: BTreeMap<String, UsageAcc> = BTreeMap::new();
    for turn in turns {
        total_acc.add(turn);
        let key = match normalized_group {
            "agent" => turn
                .agent_name
                .clone()
                .or_else(|| turn.agent_id.clone())
                .unwrap_or_else(|| "unknown".into()),
            "agent_type" => turn
                .named_agent_type
                .clone()
                .unwrap_or_else(|| "unknown".into()),
            "task" => turn
                .top_level_task_id
                .clone()
                .or_else(|| turn.task_id.clone())
                .unwrap_or_else(|| "unknown".into()),
            "day" => turn.created_at.get(..10).unwrap_or("unknown").to_string(),
            _ => match (&turn.provider, &turn.model_id) {
                (Some(p), Some(m)) => format!("{p}/{m}"),
                (None, Some(m)) => m.clone(),
                (Some(p), None) => format!("{p}/unknown"),
                (None, None) => "unknown".into(),
            },
        };
        grouped.entry(key).or_default().add(turn);
    }

    let mut groups: Vec<UsageBucket> = grouped.into_iter().map(|(k, acc)| acc.finish(k)).collect();
    groups.sort_by(|a, b| {
        b.total_tokens
            .cmp(&a.total_tokens)
            .then_with(|| b.turn_count.cmp(&a.turn_count))
            .then_with(|| a.group_key.cmp(&b.group_key))
    });

    UsageReport {
        scope,
        group_by: normalized_group.to_string(),
        totals: total_acc.finish("all".into()),
        groups,
    }
}

/// Per-tool summary metrics (categorical only — safe for all audiences).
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

fn summarize_tools(actions: &[CorrelatedAction]) -> Vec<ToolSummaryRow> {
    #[derive(Default)]
    struct ToolAcc {
        catalog_tool_id: Option<String>,
        calls: u64,
        completed: u64,
        failed: u64,
        denied: u64,
        unresolved: u64,
        retried: u64,
        durations: Vec<i64>,
    }
    let mut map: BTreeMap<String, ToolAcc> = BTreeMap::new();
    for act in actions {
        let entry = map.entry(act.tool_name.clone()).or_default();
        if entry.catalog_tool_id.is_none() {
            entry.catalog_tool_id = act.catalog_tool_id.clone();
        }
        entry.calls += 1;
        match act.final_status.as_str() {
            "completed" => entry.completed += 1,
            "failed" => entry.failed += 1,
            "denied" => entry.denied += 1,
            _ => entry.unresolved += 1,
        }
        if act.is_retry {
            entry.retried += 1;
        }
        if let Some(d) = act.duration_ms {
            entry.durations.push(d);
        }
    }
    let mut rows: Vec<ToolSummaryRow> = map
        .into_iter()
        .map(|(tool_name, mut acc)| {
            let p50 = percentile_i64(&mut acc.durations, 0.50);
            let p95 = percentile_i64(&mut acc.durations, 0.95);
            ToolSummaryRow {
                tool_name,
                catalog_tool_id: acc.catalog_tool_id,
                calls: acc.calls,
                completed: acc.completed,
                failed: acc.failed,
                denied: acc.denied,
                unresolved: acc.unresolved,
                retried: acc.retried,
                duration_p50_ms: p50,
                duration_p95_ms: p95,
            }
        })
        .collect();
    rows.sort_by(|a, b| {
        b.calls
            .cmp(&a.calls)
            .then_with(|| a.tool_name.cmp(&b.tool_name))
    });
    rows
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

pub fn build_observations(
    turns: &[TelemetryTurnRecord],
    actions: &[CorrelatedAction],
    scope: AnalyticsScopeMetadata,
) -> ObservationsReport {
    let mut observations: Vec<TelemetryObservation> = Vec::new();
    let tools = summarize_tools(actions);

    // 1. Repeated tool failures
    for tool in &tools {
        let failure_rate = if tool.calls > 0 {
            tool.failed as f64 / tool.calls as f64
        } else {
            0.0
        };
        if tool.failed >= 2 || (tool.calls >= 3 && failure_rate >= 0.25) {
            let mut error_kinds: BTreeMap<String, u64> = BTreeMap::new();
            for act in actions
                .iter()
                .filter(|a| a.tool_name == tool.tool_name && a.final_status == "failed")
            {
                let ek = act
                    .error_kind
                    .clone()
                    .unwrap_or_else(|| "unknown_error".into());
                *error_kinds.entry(ek).or_insert(0) += 1;
            }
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

    // 2. Access denial hotspots (categorical tool/operation only — never denial_reason free text)
    for tool in &tools {
        if tool.denied >= 2 {
            let mut ops: BTreeSet<String> = BTreeSet::new();
            for act in actions
                .iter()
                .filter(|a| a.tool_name == tool.tool_name && a.final_status == "denied")
            {
                if let Some(op) = &act.operation_name {
                    ops.insert(op.clone());
                }
            }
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
                    "operations": ops.into_iter().collect::<Vec<_>>(),
                    "denied": tool.denied,
                    "calls": tool.calls,
                }),
            });
        }
    }

    // 3. Same-task retry loops
    for tool in &tools {
        if tool.retried >= 1 {
            observations.push(TelemetryObservation {
                kind: "tool_retry_loop".into(),
                severity: if tool.retried >= 3 { "high" } else { "low" }.into(),
                title: format!("Tool '{}' retried {} times with identical input", tool.tool_name, tool.retried),
                summary: format!(
                    "Detected {} same-task retry call(s) on '{}' following a prior failure or denial.",
                    tool.retried, tool.tool_name
                ),
                metrics: serde_json::json!({
                    "tool_name": tool.tool_name,
                    "retried": tool.retried,
                    "calls": tool.calls,
                }),
            });
        }
    }

    // 4. Unresolved actions
    let unresolved_count: u64 = tools.iter().map(|t| t.unresolved).sum();
    if unresolved_count > 0 {
        let label = if scope.through_sequence.is_some() {
            "unresolved_at_freeze"
        } else {
            "unresolved"
        };
        observations.push(TelemetryObservation {
            kind: "unresolved_actions".into(),
            severity: "medium".into(),
            title: format!("{unresolved_count} tool action(s) have no terminal phase"),
            summary: format!(
                "{unresolved_count} correlated tool call(s) are marked '{label}' without a completed, failed, or denied event."
            ),
            metrics: serde_json::json!({
                "unresolved_count": unresolved_count,
                "status": label,
            }),
        });
    }

    // 5. Model failovers (categorical from->to only — never failover_reason free text)
    let mut failover_pairs: BTreeMap<(String, String), u64> = BTreeMap::new();
    for turn in turns.iter().filter(|t| t.failover_occurred) {
        let from = turn
            .failover_from_model
            .clone()
            .unwrap_or_else(|| "unknown".into());
        let to = turn
            .failover_to_model
            .clone()
            .or_else(|| turn.model_id.clone())
            .unwrap_or_else(|| "unknown".into());
        *failover_pairs.entry((from, to)).or_insert(0) += 1;
    }
    for ((from_model, to_model), count) in failover_pairs {
        observations.push(TelemetryObservation {
            kind: "model_failovers".into(),
            severity: if count >= 3 { "high" } else { "medium" }.into(),
            title: format!("{count} failover(s) from {from_model} to {to_model}"),
            summary: format!(
                "Observed {count} provider/model failover transition(s) from '{from_model}' to '{to_model}'."
            ),
            metrics: serde_json::json!({
                "from_model": from_model,
                "to_model": to_model,
                "count": count,
            }),
        });
    }

    // 6. Missing or partial token usage coverage
    let usage = aggregate_usage(turns, "model", scope.clone());
    for bucket in &usage.groups {
        let missing_or_partial = bucket.missing_turns + bucket.partial_turns;
        if missing_or_partial > 0 {
            observations.push(TelemetryObservation {
                kind: "usage_coverage_gap".into(),
                severity: "low".into(),
                title: format!(
                    "Model '{}' has {missing_or_partial}/{} turns without full token usage",
                    bucket.group_key, bucket.turn_count
                ),
                summary: format!(
                    "Token usage coverage for '{}' is {:.1}% ({} observed, {} partial, {} missing).",
                    bucket.group_key,
                    bucket.usage_coverage_pct,
                    bucket.observed_turns,
                    bucket.partial_turns,
                    bucket.missing_turns
                ),
                metrics: serde_json::json!({
                    "model": bucket.group_key,
                    "observed_turns": bucket.observed_turns,
                    "partial_turns": bucket.partial_turns,
                    "missing_turns": bucket.missing_turns,
                    "usage_coverage_pct": bucket.usage_coverage_pct,
                }),
            });
        }
    }

    // 7. High-latency tools (p95 >= 5_000 ms)
    for tool in &tools {
        if let Some(p95) = tool.duration_p95_ms
            && p95 >= 5_000
        {
            observations.push(TelemetryObservation {
                kind: "high_latency_tool".into(),
                severity: if p95 >= 15_000 { "high" } else { "medium" }.into(),
                title: format!("Tool '{}' p95 duration is {p95} ms", tool.tool_name),
                summary: format!(
                    "Tool '{}' has p95 duration {p95} ms across {} call(s).",
                    tool.tool_name, tool.calls
                ),
                metrics: serde_json::json!({
                    "tool_name": tool.tool_name,
                    "duration_p50_ms": tool.duration_p50_ms,
                    "duration_p95_ms": p95,
                    "calls": tool.calls,
                }),
            });
        }
    }

    // 8. Skill candidates: repeated 2..=3-step completed tool sequences across >= 2 distinct tasks
    let mut by_task: BTreeMap<String, Vec<&CorrelatedAction>> = BTreeMap::new();
    for act in actions {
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

    ObservationsReport {
        scope,
        observations,
        skill_candidates,
    }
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

    // Strip any conversation/owner attributes on non-identity audiences (defense-in-depth).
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
        // C05: span status_message is free text (owner + admin only).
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

/// Trace list report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceListReport {
    pub scope: AnalyticsScopeMetadata,
    pub traces: Vec<TraceSummaryRow>,
}

/// Single trace waterfall report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceDetailReport {
    pub trace_id: String,
    pub span_count: usize,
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
    fn dfs<'a>(
        sp: &'a TelemetrySpan,
        depth: usize,
        children: &HashMap<&'a str, Vec<&'a TelemetrySpan>>,
        visited: &mut HashSet<&'a str>,
        audience: &AudienceView,
        out: &mut Vec<ProjectedSpan>,
    ) {
        if !visited.insert(sp.span_id.as_str()) {
            return;
        }
        out.push(project_span(sp, audience, depth));
        if let Some(kids) = children.get(sp.span_id.as_str()) {
            for kid in kids {
                dfs(
                    kid,
                    depth.saturating_add(1),
                    children,
                    visited,
                    audience,
                    out,
                );
            }
        }
    }
    for root in roots {
        dfs(root, 0, &children, &mut visited, audience, &mut out);
    }
    // Guard against disconnected cycles.
    for sp in sorted {
        if !visited.contains(sp.span_id.as_str()) {
            dfs(sp, 0, &children, &mut visited, audience, &mut out);
        }
    }
    out
}

/// Unified timeline item (chronological across turns, correlated actions, and activity events).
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

/// Turns list report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnsReport {
    pub scope: AnalyticsScopeMetadata,
    pub turns: Vec<ProjectedTurn>,
}

/// Actions list report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionsReport {
    pub scope: AnalyticsScopeMetadata,
    pub actions: Vec<CorrelatedAction>,
}

// ---------------------------------------------------------------------------
// High-level async query entrypoints shared by HTTP and CLI
// ---------------------------------------------------------------------------

pub async fn query_summary(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<TelemetrySummaryReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;
    let turns = store.list_turns(win.filter.clone()).await?;
    let action_events = store.list_actions(win.filter.clone()).await?;
    let spans = store.list_spans(win.filter.clone()).await?;
    if turns.len() >= MAX_ANALYTICS_ROWS
        || action_events.len() >= MAX_ANALYTICS_ROWS
        || spans.len() >= MAX_ANALYTICS_ROWS
    {
        win.meta.truncated = true;
    }

    let actions = correlate_actions(
        &action_events,
        audience,
        win.meta.through_sequence.is_some(),
    );
    let usage = aggregate_usage(&turns, "model", win.meta.clone());
    let top_tools = summarize_tools(&actions);

    let mut distinct_traces: HashSet<&str> = HashSet::new();
    let mut distinct_tasks: HashSet<&str> = HashSet::new();
    let mut distinct_agents: HashSet<&str> = HashSet::new();
    for t in &turns {
        if let Some(tr) = &t.trace_id {
            distinct_traces.insert(tr);
        }
        if let Some(tk) = t.top_level_task_id.as_deref().or(t.task_id.as_deref()) {
            distinct_tasks.insert(tk);
        }
        if let Some(a) = &t.agent_id {
            distinct_agents.insert(a);
        }
    }
    for s in &spans {
        distinct_traces.insert(&s.trace_id);
        if let Some(a) = &s.agent_id {
            distinct_agents.insert(a);
        }
    }
    for a in &actions {
        if let Some(tk) = a.top_level_task_id.as_deref().or(a.task_id.as_deref()) {
            distinct_tasks.insert(tk);
        }
        if let Some(ag) = &a.agent_id {
            distinct_agents.insert(ag);
        }
    }

    let completed_actions = actions
        .iter()
        .filter(|a| a.final_status == "completed")
        .count() as u64;
    let failed_actions = actions
        .iter()
        .filter(|a| a.final_status == "failed")
        .count() as u64;
    let denied_actions = actions
        .iter()
        .filter(|a| a.final_status == "denied")
        .count() as u64;
    let unresolved_actions = actions
        .iter()
        .filter(|a| {
            matches!(
                a.final_status.as_str(),
                "unresolved" | "unresolved_at_freeze"
            )
        })
        .count() as u64;
    let retried_actions = actions.iter().filter(|a| a.is_retry).count() as u64;

    Ok(TelemetrySummaryReport {
        scope: win.meta,
        counts: SummaryCounts {
            turns: turns.len() as u64,
            actions: actions.len() as u64,
            completed_actions,
            failed_actions,
            denied_actions,
            unresolved_actions,
            retried_actions,
            spans: spans.len() as u64,
            distinct_traces: distinct_traces.len() as u64,
            distinct_tasks: distinct_tasks.len() as u64,
            distinct_agents: distinct_agents.len() as u64,
        },
        usage_totals: usage.totals,
        top_models: usage.groups.into_iter().take(15).collect(),
        top_tools: top_tools.into_iter().take(20).collect(),
    })
}

pub async fn query_usage(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<UsageReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;
    let turns = store.list_turns(win.filter.clone()).await?;
    if turns.len() >= MAX_ANALYTICS_ROWS {
        win.meta.truncated = true;
    }
    let group_by = req.group_by.as_deref().unwrap_or("model");
    Ok(aggregate_usage(&turns, group_by, win.meta))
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
    let action_events = store.list_actions(win.filter.clone()).await?;
    if action_events.len() >= MAX_ANALYTICS_ROWS {
        win.meta.truncated = true;
    }
    let mut actions = correlate_actions(
        &action_events,
        audience,
        win.meta.through_sequence.is_some(),
    );
    if actions.len() > win.result_limit {
        actions.truncate(win.result_limit);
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
    let turns = store.list_turns(win.filter.clone()).await?;
    let action_events = store.list_actions(win.filter.clone()).await?;
    if turns.len() >= MAX_ANALYTICS_ROWS || action_events.len() >= MAX_ANALYTICS_ROWS {
        win.meta.truncated = true;
    }
    let actions = correlate_actions(
        &action_events,
        audience,
        win.meta.through_sequence.is_some(),
    );
    Ok(build_observations(&turns, &actions, win.meta))
}

pub async fn query_timeline(
    store: &TelemetryStore,
    audience: &AudienceView,
    req: &AnalyticsRequest,
) -> Result<TimelineReport, AnalyticsError> {
    let mut win = resolve_analytics_window(store, audience, req).await?;
    let turns = store.list_turns(win.filter.clone()).await?;
    let action_events = store.list_actions(win.filter.clone()).await?;
    if turns.len() >= MAX_ANALYTICS_ROWS || action_events.len() >= MAX_ANALYTICS_ROWS {
        win.meta.truncated = true;
    }
    let actions = correlate_actions(
        &action_events,
        audience,
        win.meta.through_sequence.is_some(),
    );

    let mut items: Vec<TimelineEntry> = Vec::new();
    let mut owned_tasks: HashSet<String> = HashSet::new();

    for t in &turns {
        if let Some(tid) = &t.task_id {
            owned_tasks.insert(tid.clone());
        }
        if let Some(rtid) = &t.top_level_task_id {
            owned_tasks.insert(rtid.clone());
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
        if let Some(tid) = &act.task_id {
            owned_tasks.insert(tid.clone());
        }
        if let Some(rtid) = &act.top_level_task_id {
            owned_tasks.insert(rtid.clone());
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

    // Activity events carry free-text summary/detail and have no owner column:
    // include only for Admin (non-THINKING) or for Person restricted to task_ids owned by that person!
    let include_activity = match audience {
        AudienceView::Admin { .. } => true,
        AudienceView::Person { .. } => !owned_tasks.is_empty(),
        AudienceView::User | AudienceView::System => false,
    };
    if include_activity {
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
            if matches!(audience, AudienceView::Person { .. }) {
                let matches_owned = ev
                    .task_id
                    .as_deref()
                    .is_some_and(|tid| owned_tasks.contains(tid))
                    || ev
                        .top_level_task_id
                        .as_deref()
                        .is_some_and(|tid| owned_tasks.contains(tid));
                if !matches_owned {
                    continue;
                }
            }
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
    through_sequence: Option<i64>,
) -> Result<Option<TraceDetailReport>, AnalyticsError> {
    let tid = trace_id.trim();
    if tid.is_empty() {
        return Err(AnalyticsError::BadRequest(
            "trace_id must not be empty.".into(),
        ));
    }
    let filter = TelemetryQueryFilter {
        team_id: clean_opt(team_id),
        visibility: audience.visibility_filter(),
        through_sequence,
        trace_id: Some(tid.to_string()),
        limit: MAX_ANALYTICS_ROWS,
        ..TelemetryQueryFilter::default()
    };
    let spans = store.list_spans(filter).await?;
    if spans.is_empty() {
        return Ok(None);
    }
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
    let ordered = order_spans_depth_first(&spans, audience);
    let max_span_dur = ordered.iter().map(|s| s.duration_ms).max().unwrap_or(0);
    let total_duration_ms = ((max_end.saturating_sub(min_start)) / 1_000_000)
        .max(max_span_dur)
        .max(0);
    Ok(Some(TraceDetailReport {
        trace_id: tid.to_string(),
        span_count: ordered.len(),
        total_duration_ms,
        spans: ordered,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{TaskActivityStage, TaskActivityType};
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
    fn correlate_handles_replays_retries_unresolved_at_freeze_and_fingerprint_privacy() {
        let now = Utc::now();
        let ts = |secs: i64| format_utc_iso(now + ChronoDuration::seconds(secs));

        // 1. Paused on attempt 1, completed on attempt 2 -> resolved completed, attempt_count = 2 (C91(3))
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

        // 2. Failed action followed by same-task retry with identical (tool_name, input_fingerprint) (C06)
        let f1_s = mk_action(
            "act_fail_1",
            "web_fetch",
            ActionPhase::Started,
            1,
            &ts(5),
            VisibilityScope::Person,
            Some("alice"),
        );
        let f1_f = mk_action(
            "act_fail_1",
            "web_fetch",
            ActionPhase::Failed,
            1,
            &ts(6),
            VisibilityScope::Person,
            Some("alice"),
        );
        let f2_s = mk_action(
            "act_retry_2",
            "web_fetch",
            ActionPhase::Started,
            1,
            &ts(7),
            VisibilityScope::Person,
            Some("alice"),
        );
        let f2_c = mk_action(
            "act_retry_2",
            "web_fetch",
            ActionPhase::Completed,
            1,
            &ts(8),
            VisibilityScope::Person,
            Some("alice"),
        );

        // 3. Action without terminal phase -> unresolved_at_freeze when frozen=true (C07)
        let u1_s = mk_action(
            "act_inflight",
            "read_file",
            ActionPhase::Started,
            1,
            &ts(9),
            VisibilityScope::Person,
            Some("alice"),
        );

        let events = vec![a1_p, a1_s, a2_s, a2_c, f1_s, f1_f, f2_s, f2_c, u1_s];

        let admin_rows = correlate_actions(
            &events,
            &AudienceView::Admin {
                include_debug: true,
            },
            true,
        );
        let by_id: HashMap<&str, &CorrelatedAction> = admin_rows
            .iter()
            .map(|r| (r.action_id.as_str(), r))
            .collect();

        assert_eq!(by_id["act_replay"].final_status, "completed");
        assert_eq!(by_id["act_replay"].attempt_count, 2);
        assert!(by_id["act_replay"].debug_input_preview.is_some());
        assert!(by_id["act_replay"].input_fingerprint.is_some());

        assert_eq!(by_id["act_fail_1"].final_status, "failed");
        assert!(!by_id["act_fail_1"].is_retry);
        assert_eq!(by_id["act_retry_2"].final_status, "completed");
        assert!(by_id["act_retry_2"].is_retry);
        assert_eq!(
            by_id["act_retry_2"].retry_of_action_id.as_deref(),
            Some("act_fail_1")
        );

        assert_eq!(by_id["act_inflight"].final_status, "unresolved_at_freeze");

        // System audience STILL detects retry (categorical!) while stripping input_fingerprint, previews, owner, and conversation_id (C91(4))!
        let sys_rows = correlate_actions(&events, &AudienceView::System, false);
        let sys_by_id: HashMap<&str, &CorrelatedAction> =
            sys_rows.iter().map(|r| (r.action_id.as_str(), r)).collect();
        assert!(sys_by_id["act_retry_2"].is_retry);
        assert!(sys_by_id["act_retry_2"].input_fingerprint.is_none());
        assert!(sys_by_id["act_retry_2"].redacted_input_preview.is_none());
        assert!(sys_by_id["act_retry_2"].debug_input_preview.is_none());
        assert!(sys_by_id["act_retry_2"].owner_canonical_user_id.is_none());
        assert!(sys_by_id["act_retry_2"].conversation_id.is_none());
        assert_eq!(sys_by_id["act_inflight"].final_status, "unresolved");
    }

    #[test]
    fn usage_grouping_and_observations_including_skill_candidates() {
        let now = Utc::now();
        let ts = |secs: i64| format_utc_iso(now + ChronoDuration::seconds(secs));

        let turns = vec![
            mk_turn(
                "t1",
                &ts(1),
                "claude-sonnet-4",
                UsageStatus::Observed,
                Some(1000),
                Some(200),
                Some(400),
                false,
            ),
            mk_turn(
                "t2",
                &ts(2),
                "claude-sonnet-4",
                UsageStatus::Missing,
                None,
                None,
                Some(800),
                true,
            ),
        ];
        let scope = AnalyticsScopeMetadata {
            scope_id: None,
            scope_name: None,
            through_sequence: None,
            since: None,
            until: None,
            oldest_retained_created_at: None,
            retention_aged_out: false,
            truncated: false,
            upper_bound_guarantee: "live".into(),
        };
        let usage = aggregate_usage(&turns, "model", scope.clone());
        assert_eq!(usage.totals.turn_count, 2);
        assert_eq!(usage.totals.observed_turns, 1);
        assert_eq!(usage.totals.missing_turns, 1);
        assert_eq!(usage.totals.usage_coverage_pct, 50.0);
        assert_eq!(usage.totals.input_tokens, 1000);
        assert_eq!(usage.totals.output_tokens, 200);
        assert_eq!(usage.totals.failover_count, 1);

        // Two distinct tasks both execute read_file -> grep_search -> apply_patch -> skill candidate!
        let mut events = Vec::new();
        for (task_idx, task_id) in ["task_a", "task_b"].iter().enumerate() {
            for (step_idx, tool) in ["read_file", "grep_search", "apply_patch"]
                .iter()
                .enumerate()
            {
                let mut ev = mk_action(
                    &format!("act_{task_idx}_{step_idx}"),
                    tool,
                    ActionPhase::Completed,
                    1,
                    &ts((task_idx * 10 + step_idx) as i64),
                    VisibilityScope::Team,
                    None,
                );
                ev.task_id = Some((*task_id).to_string());
                events.push(ev);
            }
        }
        let correlated = correlate_actions(&events, &AudienceView::System, false);
        let obs = build_observations(&turns, &correlated, scope);
        assert!(obs.observations.iter().any(|o| o.kind == "model_failovers"));
        assert!(
            obs.observations
                .iter()
                .any(|o| o.kind == "usage_coverage_gap")
        );
        assert!(obs.skill_candidates.iter().any(|sc| sc.tool_sequence
            == vec!["read_file", "grep_search", "apply_patch"]
            && sc.distinct_tasks == 2));
    }

    #[tokio::test]
    async fn frozen_scope_excludes_post_freeze_rows_and_reports_retention_age_out() {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("telemetry.db");
        let store = TelemetryStore::Sqlite(SqliteStore::open_rw(&db).await.unwrap());
        let now = Utc::now();
        let t0 = format_utc_iso(now - ChronoDuration::minutes(10));
        let t1 = format_utc_iso(now - ChronoDuration::minutes(5));

        // Pre-freeze turn + started action (without completion yet)
        let turn1 = mk_turn(
            "turn_pre",
            &t0,
            "claude-sonnet-4",
            UsageStatus::Observed,
            Some(500),
            Some(100),
            Some(300),
            false,
        )
        .into_checked(512)
        .unwrap();
        store.upsert_turns(vec![turn1]).await.unwrap();
        let act_start = mk_action(
            "act_freeze",
            "shell",
            ActionPhase::Started,
            1,
            &t0,
            VisibilityScope::Person,
            Some("alice"),
        )
        .into_checked(512, false, 4096)
        .unwrap();
        store.upsert_actions(vec![act_start]).await.unwrap();
        let freeze_seq = store.current_max_seq().await.unwrap();

        let scope = store
            .create_scope(TelemetryScope {
                scope_id: "scope_frozen_1".into(),
                name: "Freeze test".into(),
                description: None,
                created_at: t0.clone(),
                created_by: Some("admin".into()),
                team_id: Some("team_a".into()),
                through_sequence: freeze_seq,
                filters: json!({}),
            })
            .await
            .unwrap();

        // Post-freeze turn + completion of act_freeze + activity event
        let turn2 = mk_turn(
            "turn_post",
            &t1,
            "claude-sonnet-4",
            UsageStatus::Observed,
            Some(900),
            Some(300),
            Some(500),
            false,
        )
        .into_checked(512)
        .unwrap();
        store.upsert_turns(vec![turn2]).await.unwrap();
        let act_done = mk_action(
            "act_freeze",
            "shell",
            ActionPhase::Completed,
            1,
            &t1,
            VisibilityScope::Person,
            Some("alice"),
        )
        .into_checked(512, false, 4096)
        .unwrap();
        store.upsert_actions(vec![act_done]).await.unwrap();
        store
            .upsert_activity_events(vec![TaskActivityEvent {
                activity_event_id: "evt_post".into(),
                message_class: "TaskActivityEvent".into(),
                created_at: t1.clone(),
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
                conversation_id: Some("conv_1".into()),
                session_key: None,
                agent_id: Some("agent_1".into()),
                agent_name: Some("Worker-1".into()),
                named_agent_type: Some("ResearchAgent".into()),
                activity_type: TaskActivityType::Completed,
                stage: TaskActivityStage::Completed,
                summary: "Post-freeze completion".into(),
                detail: None,
                user_visible: true,
                trace_id: None,
                span_id: None,
                details: json!({}),
            }])
            .await
            .unwrap();

        // Query at frozen scope: ONLY pre-freeze turn appears, act_freeze is unresolved_at_freeze!
        let frozen_req = AnalyticsRequest {
            team_id: Some("team_a".into()),
            scope_id: Some(scope.scope_id.clone()),
            ..AnalyticsRequest::default()
        };
        let frozen_summary = query_summary(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &frozen_req,
        )
        .await
        .unwrap();
        assert_eq!(frozen_summary.counts.turns, 1);
        assert_eq!(frozen_summary.counts.unresolved_actions, 1);
        assert_eq!(frozen_summary.scope.through_sequence, Some(freeze_seq));
        assert_eq!(
            frozen_summary.scope.upper_bound_guarantee,
            "frozen_upper_bound"
        );

        let frozen_actions = query_actions(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &frozen_req,
        )
        .await
        .unwrap();
        assert_eq!(frozen_actions.actions.len(), 1);
        assert_eq!(
            frozen_actions.actions[0].final_status,
            "unresolved_at_freeze"
        );

        // Live query sees BOTH turns and act_freeze as completed!
        let live_summary = query_summary(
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
        assert_eq!(live_summary.counts.turns, 2);
        assert_eq!(live_summary.counts.completed_actions, 1);
        assert_eq!(live_summary.counts.unresolved_actions, 0);

        // Requesting `since` older than oldest_retained_created_at sets retention_aged_out = true!
        let old_since = format_utc_iso(now - ChronoDuration::days(30));
        let aged_summary = query_summary(
            &store,
            &AudienceView::Admin {
                include_debug: false,
            },
            &AnalyticsRequest {
                team_id: Some("team_a".into()),
                since: Some(old_since),
                ..AnalyticsRequest::default()
            },
        )
        .await
        .unwrap();
        assert!(aged_summary.scope.retention_aged_out);
    }
}

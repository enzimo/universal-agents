//! Wire contracts and storage models for activity events, turns, tool actions, OTLP spans,
//! and frozen-upper-bound analysis scopes.

use crate::redaction::{
    MAX_SPAN_ATTRIBUTES_JSON_BYTES, MAX_SPAN_RESOURCE_JSON_BYTES, MAX_SPAN_STATUS_MESSAGE_CHARS,
    filter_otlp_attributes, filter_otlp_events, is_allowed_otlp_attribute_key,
    is_allowed_otlp_resource_key, redact_sensitive_text, sanitize_preview, strip_nul,
    truncate_chars,
};
use chrono::{DateTime, Duration as ChronoDuration, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fmt;
use uuid::Uuid;

/// Maximum serialized byte size for `metadata_json` on turns and actions (C24).
pub const MAX_METADATA_JSON_BYTES: usize = 4 * 1024;
/// Maximum character length for a stored OTLP span name (C24).
pub const MAX_SPAN_NAME_CHARS: usize = 256;
/// Maximum character length for identifier columns (C37).
pub const MAX_ID_CHARS: usize = 256;
/// Maximum character length for redacted label columns (C37).
pub const MAX_LABEL_CHARS: usize = 256;
/// Maximum allowed forward clock skew before clamping `created_at` to collector UTC time (C33).
const MAX_FUTURE_CLOCK_SKEW_SECS: i64 = 300;
const MAX_METADATA_ARRAY_LEN: usize = 64;
const MAX_METADATA_SKIPPED_KEYS: usize = 16;

/// Type-level proof that a telemetry record passed `normalize_and_validate` (C24).
///
/// The inner value is private and can only be constructed through the model's `into_checked`
/// constructor so storage `upsert_*` methods can never accidentally persist unchecked inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct Checked<T>(T);

impl<T> Checked<T> {
    pub fn inner(&self) -> &T {
        &self.0
    }

    pub fn into_inner(self) -> T {
        self.0
    }
}

/// Parse RFC 3339 timestamp, clamp far-future clock skew (>5 min ahead of collector UTC),
/// and format in fixed UTC `+00:00` form matching Python `datetime.now(timezone.utc).isoformat()`.
/// Returns `(normalized_timestamp, was_clamped)`.
fn normalize_rfc3339_utc(field: &str, raw: &str) -> Result<(String, bool), ValidationError> {
    let parsed = DateTime::parse_from_rfc3339(raw.trim()).map_err(|_| {
        ValidationError(format!(
            "{field} must be a valid RFC 3339 timestamp (got invalid value)"
        ))
    })?;
    let utc = parsed.with_timezone(&Utc);
    let now = Utc::now();
    let max_allowed = now + ChronoDuration::seconds(MAX_FUTURE_CLOCK_SKEW_SECS);
    if utc > max_allowed {
        return Ok((now.to_rfc3339_opts(SecondsFormat::Micros, false), true));
    }
    Ok((utc.to_rfc3339_opts(SecondsFormat::Micros, false), false))
}

/// Normalize `TaskActivityEvent.created_at` to canonical UTC `+00:00` with future-skew clamping (F10),
/// preserving whole-second `+00:00` formatting when `subsec_micros == 0` to match Python `datetime.isoformat()`.
fn normalize_activity_rfc3339_utc(
    field: &str,
    raw: &str,
) -> Result<(String, bool), ValidationError> {
    let parsed = DateTime::parse_from_rfc3339(raw.trim())
        .map_err(|_| ValidationError(format!("{field} must be a valid RFC 3339 timestamp.")))?;
    let utc = parsed.with_timezone(&Utc);
    let now = Utc::now();
    let max_allowed = now + ChronoDuration::seconds(MAX_FUTURE_CLOCK_SKEW_SECS);
    let (effective, clamped) = if utc > max_allowed {
        (now, true)
    } else {
        (utc, false)
    };
    let fmt = if effective.timestamp_subsec_micros() == 0 {
        SecondsFormat::Secs
    } else {
        SecondsFormat::Micros
    };
    Ok((effective.to_rfc3339_opts(fmt, false), clamped))
}

/// Maximum allowed length for a metadata object key name at any depth (C38).
const MAX_METADATA_KEY_LEN: usize = 64;

fn validate_key_id(field: &str, raw: &str) -> Result<String, ValidationError> {
    let cleaned = strip_nul(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return Err(ValidationError(format!("{field} must not be empty")));
    }
    if trimmed.chars().count() > MAX_ID_CHARS {
        return Err(ValidationError(format!(
            "{field} exceeds maximum length of {MAX_ID_CHARS} characters"
        )));
    }
    Ok(trimmed.to_string())
}

fn is_valid_metadata_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_METADATA_KEY_LEN
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn sanitize_opt_id(opt: &mut Option<String>) {
    if let Some(raw) = opt.take() {
        let cleaned = strip_nul(&raw);
        let trimmed = cleaned.trim();
        if !trimmed.is_empty() {
            *opt = Some(truncate_chars(trimmed, MAX_ID_CHARS));
        }
    }
}

fn strip_nul_in_place(text: &mut String) {
    if text.contains('\0') {
        text.retain(|c| c != '\0');
    }
}

fn strip_nul_in_json_in_place(value: &mut Value) {
    match value {
        Value::String(s) => strip_nul_in_place(s),
        Value::Array(items) => {
            for item in items {
                strip_nul_in_json_in_place(item);
            }
        }
        Value::Object(map) => {
            let needs_key_rewrite = map.keys().any(|k| k.contains('\0'));
            if needs_key_rewrite {
                let taken = std::mem::take(map);
                for (k, mut v) in taken {
                    strip_nul_in_json_in_place(&mut v);
                    map.insert(strip_nul(&k).into_owned(), v);
                }
            } else {
                for v in map.values_mut() {
                    strip_nul_in_json_in_place(v);
                }
            }
        }
        _ => {}
    }
}

fn sanitize_opt_label(opt: &mut Option<String>) -> bool {
    if let Some(raw) = opt.take() {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let (clean, changed) = sanitize_preview(trimmed, MAX_LABEL_CHARS);
            *opt = Some(clean);
            return changed;
        }
    }
    false
}

fn redact_json_value(value: Value, budget: &mut usize) -> (Value, bool, bool) {
    match value {
        Value::String(s) => {
            if s.len() > *budget {
                // Avoid burning CPU redacting a multi-megabyte string or nested tree past budget (C33, C37).
                *budget = 0;
                return (Value::String("[truncated]".to_string()), false, true);
            }
            *budget = budget.saturating_sub(s.len());
            let (clean, changed) = redact_sensitive_text(&s);
            (Value::String(clean), changed, false)
        }
        Value::Array(items) => {
            let mut any_changed = false;
            let mut any_truncated = items.len() > MAX_METADATA_ARRAY_LEN;
            let mut out = Vec::with_capacity(items.len().min(MAX_METADATA_ARRAY_LEN));
            for item in items.into_iter().take(MAX_METADATA_ARRAY_LEN) {
                if *budget == 0 {
                    any_truncated = true;
                    break;
                }
                let (v, changed, trunc) = redact_json_value(item, budget);
                any_changed |= changed;
                any_truncated |= trunc;
                out.push(v);
            }
            (Value::Array(out), any_changed, any_truncated)
        }
        Value::Object(map) => {
            let mut any_changed = false;
            let mut any_truncated = false;
            let mut out = Map::new();
            for (k, v) in map {
                if !is_valid_metadata_key(&k) {
                    // C38: Drop arbitrary or oversized nested key names instead of copying them verbatim.
                    any_truncated = true;
                    continue;
                }
                if *budget == 0 {
                    any_truncated = true;
                    break;
                }
                *budget = budget.saturating_sub(k.len());
                let (rv, changed, trunc) = redact_json_value(v, budget);
                any_changed |= changed;
                any_truncated |= trunc;
                out.insert(k, rv);
            }
            (Value::Object(out), any_changed, any_truncated)
        }
        other => (other, false, false),
    }
}

/// Redact every string inside `metadata` and cap its serialized JSON byte size in O(n) using a
/// running byte budget, stripping sender-supplied `_`-prefixed keys, reserving room for both
/// `_truncated` and `_clock_skew_clamped`, and skipping oversized individual keys without dropping
/// later small keys (C24, C33, C37).
fn sanitize_metadata(value: Value) -> (Value, bool) {
    let mut map = match value {
        Value::Object(m) => m,
        Value::Null => return (Value::Object(Map::new()), false),
        _ => {
            let mut m = Map::new();
            m.insert("_truncated".to_string(), Value::Bool(true));
            return (Value::Object(m), false);
        }
    };

    // Reserve space for `,"_truncated":true` (18 bytes) + `,"_clock_skew_clamped":true` (27 bytes).
    const MARKER_RESERVE: usize = 64;
    let budget = MAX_METADATA_JSON_BYTES.saturating_sub(MARKER_RESERVE);

    let mut keys: Vec<String> = Vec::with_capacity(map.len());
    let mut any_truncated = false;
    for k in map.keys() {
        if k.starts_with('_') {
            // Strip sender-supplied collector markers silently (C37).
            continue;
        }
        if !is_valid_metadata_key(k) {
            // C38: Drop non-field-name keys at top level and mark _truncated.
            any_truncated = true;
            continue;
        }
        keys.push(k.clone());
    }
    keys.sort();

    let mut kept = Map::new();
    let mut running_bytes: usize = 2; // "{}"
    let mut any_redacted = false;
    let mut skipped_keys: usize = 0;

    for key in keys {
        let Some(raw_val) = map.remove(&key) else {
            continue;
        };
        let key_bytes = serde_json::to_string(&key).map_or(usize::MAX, |s| s.len());
        let sep = if kept.is_empty() { 0 } else { 1 };
        let overhead = sep + key_bytes + 1;
        if running_bytes.saturating_add(overhead).saturating_add(2) > budget {
            any_truncated = true;
            skipped_keys += 1;
            if skipped_keys >= MAX_METADATA_SKIPPED_KEYS {
                break;
            }
            continue;
        }
        let mut remaining_for_val = budget.saturating_sub(running_bytes + overhead);
        let (clean_val, redacted, truncated) = redact_json_value(raw_val, &mut remaining_for_val);
        any_redacted |= redacted;
        any_truncated |= truncated;
        let val_bytes = serde_json::to_string(&clean_val).map_or(usize::MAX, |s| s.len());
        let entry_bytes = overhead + val_bytes;
        if running_bytes.saturating_add(entry_bytes) > budget {
            any_truncated = true;
            skipped_keys += 1;
            if skipped_keys >= MAX_METADATA_SKIPPED_KEYS {
                break;
            }
            continue;
        }
        running_bytes += entry_bytes;
        kept.insert(key, clean_val);
    }

    if any_truncated {
        kept.insert("_truncated".to_string(), Value::Bool(true));
    }
    (Value::Object(kept), any_redacted)
}

/// Validation error returned when an ingested telemetry record violates required invariants (C18).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError(pub String);

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ValidationError {}

/// Curated activity categories matching `custom_messages.enums.TaskActivityType`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskActivityType {
    TaskStarted,
    Thinking,
    PlanUpdated,
    ObjectiveUpdated,
    ObjectiveWorkSessionUpdated,
    ToolPhase,
    Delegated,
    WorkerClaimed,
    WorkerReclaimed,
    WaitingOnAgent,
    WaitingOnUser,
    Resumed,
    Synthesizing,
    Completed,
    Failed,
    Cancelled,
}

impl TaskActivityType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TaskStarted => "task_started",
            Self::Thinking => "thinking",
            Self::PlanUpdated => "plan_updated",
            Self::ObjectiveUpdated => "objective_updated",
            Self::ObjectiveWorkSessionUpdated => "objective_work_session_updated",
            Self::ToolPhase => "tool_phase",
            Self::Delegated => "delegated",
            Self::WorkerClaimed => "worker_claimed",
            Self::WorkerReclaimed => "worker_reclaimed",
            Self::WaitingOnAgent => "waiting_on_agent",
            Self::WaitingOnUser => "waiting_on_user",
            Self::Resumed => "resumed",
            Self::Synthesizing => "synthesizing",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn from_db_str(raw: &str) -> Option<Self> {
        match raw {
            "task_started" => Some(Self::TaskStarted),
            "thinking" => Some(Self::Thinking),
            "plan_updated" => Some(Self::PlanUpdated),
            "objective_updated" => Some(Self::ObjectiveUpdated),
            "objective_work_session_updated" => Some(Self::ObjectiveWorkSessionUpdated),
            "tool_phase" => Some(Self::ToolPhase),
            "delegated" => Some(Self::Delegated),
            "worker_claimed" => Some(Self::WorkerClaimed),
            "worker_reclaimed" => Some(Self::WorkerReclaimed),
            "waiting_on_agent" => Some(Self::WaitingOnAgent),
            "waiting_on_user" => Some(Self::WaitingOnUser),
            "resumed" => Some(Self::Resumed),
            "synthesizing" => Some(Self::Synthesizing),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "cancelled" => Some(Self::Cancelled),
            _ => None,
        }
    }

    pub fn is_team_wide_excluded(&self) -> bool {
        matches!(self, Self::Thinking)
    }

    pub fn is_lead_step(&self) -> bool {
        matches!(
            self,
            Self::TaskStarted
                | Self::Thinking
                | Self::PlanUpdated
                | Self::ToolPhase
                | Self::Delegated
                | Self::WaitingOnAgent
                | Self::WaitingOnUser
                | Self::Resumed
                | Self::Synthesizing
        )
    }

    pub fn step_kind(&self) -> &'static str {
        match self {
            Self::Thinking => "thinking",
            Self::Delegated | Self::WaitingOnAgent => "delegation",
            _ => "step",
        }
    }
}

/// Lifecycle stages matching `custom_messages.enums.TaskActivityStage`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskActivityStage {
    Queued,
    Planning,
    Running,
    Delegating,
    Waiting,
    Synthesizing,
    Completed,
    Failed,
    Cancelled,
}

impl TaskActivityStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Planning => "planning",
            Self::Running => "running",
            Self::Delegating => "delegating",
            Self::Waiting => "waiting",
            Self::Synthesizing => "synthesizing",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn from_db_str(raw: &str) -> Option<Self> {
        match raw {
            "queued" => Some(Self::Queued),
            "planning" => Some(Self::Planning),
            "running" => Some(Self::Running),
            "delegating" => Some(Self::Delegating),
            "waiting" => Some(Self::Waiting),
            "synthesizing" => Some(Self::Synthesizing),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "cancelled" => Some(Self::Cancelled),
            _ => None,
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}

fn default_activity_event_id() -> String {
    format!("activity_evt_{}", Uuid::new_v4().simple())
}

fn default_message_class() -> String {
    "TaskActivityEvent".to_string()
}

fn default_now_iso() -> String {
    Utc::now().to_rfc3339()
}

fn default_true() -> bool {
    true
}

fn default_empty_object() -> Value {
    Value::Object(Map::new())
}

/// Wire contract matching `custom_messages.contracts.activity_v1.TaskActivityEvent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskActivityEvent {
    #[serde(default = "default_activity_event_id")]
    pub activity_event_id: String,
    #[serde(default = "default_message_class")]
    pub message_class: String,
    #[serde(default = "default_now_iso")]
    pub created_at: String,
    #[serde(default)]
    pub sequence: i64,
    #[serde(default)]
    pub team_id: Option<String>,
    #[serde(default)]
    pub manager_agent_id: Option<String>,
    #[serde(default)]
    pub manager_name: Option<String>,
    #[serde(default)]
    pub top_level_task_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub parent_task_id: Option<String>,
    #[serde(default)]
    pub objective_id: Option<String>,
    #[serde(default)]
    pub objective_title: Option<String>,
    #[serde(default)]
    pub correlation_id: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub session_key: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub agent_name: Option<String>,
    #[serde(default)]
    pub named_agent_type: Option<String>,
    pub activity_type: TaskActivityType,
    pub stage: TaskActivityStage,
    pub summary: String,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default = "default_true")]
    pub user_visible: bool,
    #[serde(default)]
    pub trace_id: Option<String>,
    #[serde(default)]
    pub span_id: Option<String>,
    #[serde(default = "default_empty_object")]
    pub details: Value,
}

impl TaskActivityEvent {
    /// Strip NUL characters (rejected by PostgreSQL TEXT columns) and validate cross-backend
    /// invariants (`activity_event_id`, RFC 3339 `created_at`, 32-bit `sequence`) (C70).
    pub fn sanitize_and_validate(&mut self) -> Result<(), ValidationError> {
        strip_nul_in_place(&mut self.activity_event_id);
        if self.activity_event_id.trim().is_empty() {
            return Err(ValidationError(
                "activity_event_id must not be empty.".into(),
            ));
        }
        strip_nul_in_place(&mut self.message_class);
        strip_nul_in_place(&mut self.created_at);
        let (normalized_ts, _clamped) =
            normalize_activity_rfc3339_utc("created_at", &self.created_at)?;
        self.created_at = normalized_ts;
        if i32::try_from(self.sequence).is_err() {
            return Err(ValidationError(format!(
                "sequence value {} exceeds 32-bit integer range.",
                self.sequence
            )));
        }
        for field in [
            &mut self.team_id,
            &mut self.manager_agent_id,
            &mut self.manager_name,
            &mut self.top_level_task_id,
            &mut self.task_id,
            &mut self.parent_task_id,
            &mut self.objective_id,
            &mut self.objective_title,
            &mut self.correlation_id,
            &mut self.conversation_id,
            &mut self.session_key,
            &mut self.agent_id,
            &mut self.agent_name,
            &mut self.named_agent_type,
            &mut self.detail,
            &mut self.trace_id,
            &mut self.span_id,
        ] {
            if let Some(val) = field.as_mut() {
                strip_nul_in_place(val);
            }
        }
        strip_nul_in_place(&mut self.summary);
        strip_nul_in_json_in_place(&mut self.details);
        Ok(())
    }

    /// Validate and sanitize this activity event into a type-checked `Checked<TaskActivityEvent>` (C83(3)).
    pub fn into_checked(mut self) -> Result<Checked<Self>, ValidationError> {
        self.sanitize_and_validate()?;
        Ok(Checked(self))
    }
}

/// Privacy visibility classification derived strictly from verified task identity (C05).
///
/// Unverified person work and unstamped traces are stamped `PrivateUnowned` so they can never
/// leak into `system` or `team` scopes or `/user` views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisibilityScope {
    Person,
    Team,
    System,
    PrivateUnowned,
}

impl VisibilityScope {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Person => "person",
            Self::Team => "team",
            Self::System => "system",
            Self::PrivateUnowned => "private_unowned",
        }
    }

    pub fn from_db_str(raw: &str) -> Self {
        match raw {
            "person" => Self::Person,
            "team" => Self::Team,
            "system" => Self::System,
            _ => Self::PrivateUnowned,
        }
    }
}

/// Enforce the C05/C18/C41 scope/owner/team invariant:
/// - `VisibilityScope::Person` requires a non-empty `owner_canonical_user_id`.
/// - `VisibilityScope::Team` requires `owner_canonical_user_id == None` AND a non-empty `team_id`.
/// - `VisibilityScope::System` requires `owner_canonical_user_id == None`.
///
/// Any inconsistent combination fails closed to `(VisibilityScope::PrivateUnowned, None)`.
pub fn normalize_scope_and_owner(
    scope: VisibilityScope,
    owner: Option<String>,
    has_team_id: bool,
) -> (VisibilityScope, Option<String>) {
    let trimmed_owner = owner.and_then(|s| {
        let cleaned = strip_nul(&s);
        let t = cleaned.trim();
        if t.is_empty() {
            None
        } else {
            Some(truncate_chars(t, MAX_ID_CHARS))
        }
    });
    match (scope, trimmed_owner, has_team_id) {
        (VisibilityScope::Person, Some(person), _) => (VisibilityScope::Person, Some(person)),
        (VisibilityScope::Team, None, true) => (VisibilityScope::Team, None),
        (VisibilityScope::System, None, _) => (VisibilityScope::System, None),
        _ => (VisibilityScope::PrivateUnowned, None),
    }
}

/// Explicit provider token-reporting coverage status (no dollar pricing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageStatus {
    Observed,
    Partial,
    Missing,
}

impl UsageStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Observed => "observed",
            Self::Partial => "partial",
            Self::Missing => "missing",
        }
    }

    pub fn from_db_str(raw: &str) -> Self {
        match raw {
            "observed" => Self::Observed,
            "partial" => Self::Partial,
            _ => Self::Missing,
        }
    }
}

/// Correlated tool-action lifecycle phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionPhase {
    Proposed,
    Allowed,
    Denied,
    Started,
    Completed,
    Failed,
}

impl ActionPhase {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Proposed => "proposed",
            Self::Allowed => "allowed",
            Self::Denied => "denied",
            Self::Started => "started",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }

    pub fn from_db_str(raw: &str) -> Option<Self> {
        match raw {
            "proposed" => Some(Self::Proposed),
            "allowed" => Some(Self::Allowed),
            "denied" => Some(Self::Denied),
            "started" => Some(Self::Started),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Denied | Self::Completed | Self::Failed)
    }

    /// Precedence rank used for deterministic read-time correlation when events arrive out of order.
    pub fn precedence(&self) -> u8 {
        match self {
            Self::Proposed => 1,
            Self::Allowed => 2,
            Self::Started => 3,
            Self::Denied => 4,
            Self::Failed => 5,
            Self::Completed => 6,
        }
    }
}

/// Deterministic primary key for a tool-action lifecycle event (C06).
///
/// Re-deliveries of the exact same `(action_id, phase, attempt_number)` are idempotent under
/// `INSERT OR IGNORE` / `ON CONFLICT DO NOTHING`, while interrupt/resume replays increment
/// `attempt_number` and persist cleanly.
pub fn deterministic_action_event_id(
    action_id: &str,
    phase: ActionPhase,
    attempt_number: u32,
) -> String {
    let key = format!("{action_id}:{}:{attempt_number}", phase.as_str());
    let digest = hex::encode(Sha256::digest(key.as_bytes()));
    format!("act_evt_{}", &digest[..32])
}

fn check_non_negative(field: &str, value: Option<i64>) -> Result<(), ValidationError> {
    if let Some(v) = value
        && v < 0
    {
        return Err(ValidationError(format!("{field} must not be negative")));
    }
    Ok(())
}

fn default_private_unowned() -> VisibilityScope {
    VisibilityScope::PrivateUnowned
}

fn default_missing_usage() -> UsageStatus {
    UsageStatus::Missing
}

fn default_attempt_number() -> u32 {
    1
}

/// Per-invocation model turn telemetry record (raw token counts, latency, failover).
///
/// `ingest_seq` is server-assigned only (`skip_deserializing`, C18).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryTurnRecord {
    pub turn_id: String,
    #[serde(skip_deserializing)]
    pub ingest_seq: Option<i64>,
    #[serde(default = "default_now_iso")]
    pub created_at: String,
    #[serde(default)]
    pub team_id: Option<String>,
    #[serde(default)]
    pub owner_canonical_user_id: Option<String>,
    #[serde(default = "default_private_unowned")]
    pub visibility_scope: VisibilityScope,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub top_level_task_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub parent_task_id: Option<String>,
    #[serde(default)]
    pub objective_id: Option<String>,
    #[serde(default)]
    pub schedule_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub agent_name: Option<String>,
    #[serde(default)]
    pub named_agent_type: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default = "default_missing_usage")]
    pub usage_status: UsageStatus,
    #[serde(default)]
    pub input_tokens: Option<i64>,
    #[serde(default)]
    pub output_tokens: Option<i64>,
    #[serde(default)]
    pub total_tokens: Option<i64>,
    #[serde(default)]
    pub cache_read_tokens: Option<i64>,
    #[serde(default)]
    pub cache_write_tokens: Option<i64>,
    #[serde(default)]
    pub reasoning_tokens: Option<i64>,
    #[serde(default)]
    pub latency_ms: Option<i64>,
    #[serde(default)]
    pub first_token_ms: Option<i64>,
    #[serde(default)]
    pub cycle_count: Option<i64>,
    #[serde(default)]
    pub tool_call_count: Option<i64>,
    #[serde(default)]
    pub failover_occurred: bool,
    #[serde(default)]
    pub failover_from_model: Option<String>,
    #[serde(default)]
    pub failover_to_model: Option<String>,
    #[serde(default)]
    pub failover_reason: Option<String>,
    #[serde(default)]
    pub outcome: Option<String>,
    #[serde(default)]
    pub error_kind: Option<String>,
    #[serde(default)]
    pub trace_id: Option<String>,
    #[serde(default)]
    pub span_id: Option<String>,
    #[serde(default = "default_empty_object")]
    pub metadata: Value,
}

impl TelemetryTurnRecord {
    /// Validate invariants, normalize `created_at` to UTC RFC 3339, redact free-text & metadata,
    /// and normalize scope/owner before persistence (C18, C24).
    pub fn normalize_and_validate(
        &mut self,
        preview_max_chars: usize,
    ) -> Result<(), ValidationError> {
        self.turn_id = validate_key_id("turn_id", &self.turn_id)?;
        self.ingest_seq = None;
        let (normalized_ts, clamped) = normalize_rfc3339_utc("created_at", &self.created_at)?;
        self.created_at = normalized_ts;

        check_non_negative("input_tokens", self.input_tokens)?;
        check_non_negative("output_tokens", self.output_tokens)?;
        check_non_negative("total_tokens", self.total_tokens)?;
        check_non_negative("cache_read_tokens", self.cache_read_tokens)?;
        check_non_negative("cache_write_tokens", self.cache_write_tokens)?;
        check_non_negative("reasoning_tokens", self.reasoning_tokens)?;
        check_non_negative("latency_ms", self.latency_ms)?;
        check_non_negative("first_token_ms", self.first_token_ms)?;
        check_non_negative("cycle_count", self.cycle_count)?;
        check_non_negative("tool_call_count", self.tool_call_count)?;

        // C37/C41: Sanitize team_id before normalizing scope so Team scope without team_id fails closed.
        // F1: Sanitize team_id and owner BEFORE normalizing scope so NUL-only owners fail closed.
        sanitize_opt_id(&mut self.team_id);
        sanitize_opt_id(&mut self.owner_canonical_user_id);
        let (scope, owner) = normalize_scope_and_owner(
            self.visibility_scope,
            self.owner_canonical_user_id.take(),
            self.team_id.is_some(),
        );
        self.visibility_scope = scope;
        self.owner_canonical_user_id = owner;

        // C37: Bound identifier columns and sanitize/redact label columns.
        sanitize_opt_id(&mut self.conversation_id);
        sanitize_opt_id(&mut self.top_level_task_id);
        sanitize_opt_id(&mut self.task_id);
        sanitize_opt_id(&mut self.parent_task_id);
        sanitize_opt_id(&mut self.objective_id);
        sanitize_opt_id(&mut self.schedule_id);
        sanitize_opt_id(&mut self.agent_id);
        sanitize_opt_id(&mut self.trace_id);
        sanitize_opt_id(&mut self.span_id);

        sanitize_opt_label(&mut self.agent_name);
        sanitize_opt_label(&mut self.named_agent_type);
        sanitize_opt_label(&mut self.provider);
        sanitize_opt_label(&mut self.model_id);
        sanitize_opt_label(&mut self.failover_from_model);
        sanitize_opt_label(&mut self.failover_to_model);
        sanitize_opt_label(&mut self.outcome);
        sanitize_opt_label(&mut self.error_kind);

        if let Some(reason) = self.failover_reason.as_deref() {
            let (clean, _) = sanitize_preview(reason, preview_max_chars);
            self.failover_reason = Some(clean);
        }
        let raw_meta = std::mem::replace(&mut self.metadata, Value::Object(Map::new()));
        let (mut clean_meta, _) = sanitize_metadata(raw_meta);
        if clamped && let Some(obj) = clean_meta.as_object_mut() {
            obj.insert("_clock_skew_clamped".to_string(), Value::Bool(true));
        }
        self.metadata = clean_meta;
        Ok(())
    }

    pub fn into_checked(
        mut self,
        preview_max_chars: usize,
    ) -> Result<Checked<Self>, ValidationError> {
        self.normalize_and_validate(preview_max_chars)?;
        Ok(Checked(self))
    }
}

/// Correlated tool-action lifecycle event (unified on `action_id` = `step_tool_call_id`).
///
/// Both `action_event_id` and `ingest_seq` are server-assigned only (`skip_deserializing`, C18).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryActionEvent {
    #[serde(skip_deserializing)]
    pub action_event_id: String,
    pub action_id: String,
    #[serde(default)]
    pub raw_tool_use_id: Option<String>,
    #[serde(default)]
    pub input_fingerprint: Option<String>,
    #[serde(skip_deserializing)]
    pub ingest_seq: Option<i64>,
    #[serde(default = "default_now_iso")]
    pub created_at: String,
    #[serde(default)]
    pub team_id: Option<String>,
    #[serde(default)]
    pub owner_canonical_user_id: Option<String>,
    #[serde(default = "default_private_unowned")]
    pub visibility_scope: VisibilityScope,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub top_level_task_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub parent_task_id: Option<String>,
    #[serde(default)]
    pub objective_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub agent_name: Option<String>,
    #[serde(default)]
    pub named_agent_type: Option<String>,
    pub tool_name: String,
    #[serde(default)]
    pub catalog_tool_id: Option<String>,
    #[serde(default)]
    pub operation_name: Option<String>,
    pub phase: ActionPhase,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub duration_ms: Option<i64>,
    #[serde(default)]
    pub error_kind: Option<String>,
    #[serde(default)]
    pub denial_reason: Option<String>,
    #[serde(default = "default_attempt_number")]
    pub attempt_number: u32,
    #[serde(default)]
    pub redacted_input_preview: Option<String>,
    #[serde(default)]
    pub redacted_output_preview: Option<String>,
    #[serde(default)]
    pub debug_input_preview: Option<String>,
    #[serde(default)]
    pub debug_output_preview: Option<String>,
    #[serde(default)]
    pub input_bytes: Option<i64>,
    #[serde(default)]
    pub output_bytes: Option<i64>,
    #[serde(default)]
    pub redaction_applied: bool,
    #[serde(default)]
    pub trace_id: Option<String>,
    #[serde(default)]
    pub span_id: Option<String>,
    #[serde(default = "default_empty_object")]
    pub metadata: Value,
}

impl TelemetryActionEvent {
    /// Validate invariants, normalize `created_at` to UTC RFC 3339, recompute deterministic
    /// `action_event_id`, normalize scope/owner, and apply server-side defense-in-depth redaction
    /// + preview/metadata size bounds (C06, C18, C24).
    pub fn normalize_and_validate(
        &mut self,
        preview_max_chars: usize,
        debug_preview_enabled: bool,
        debug_preview_max_chars: usize,
    ) -> Result<(), ValidationError> {
        self.action_id = validate_key_id("action_id", &self.action_id)?;
        if self.tool_name.trim().is_empty() {
            return Err(ValidationError("tool_name must not be empty".into()));
        }
        let (clean_tool, tool_redacted) = sanitize_preview(self.tool_name.trim(), MAX_LABEL_CHARS);
        self.tool_name = clean_tool;
        self.ingest_seq = None;
        let (normalized_ts, clamped) = normalize_rfc3339_utc("created_at", &self.created_at)?;
        self.created_at = normalized_ts;

        check_non_negative("duration_ms", self.duration_ms)?;
        check_non_negative("input_bytes", self.input_bytes)?;
        check_non_negative("output_bytes", self.output_bytes)?;

        self.attempt_number = self.attempt_number.max(1);
        if i32::try_from(self.attempt_number).is_err() {
            return Err(ValidationError(format!(
                "attempt_number value {} exceeds 32-bit integer range.",
                self.attempt_number
            )));
        }
        self.action_event_id =
            deterministic_action_event_id(&self.action_id, self.phase, self.attempt_number);

        // F1: Sanitize team_id and owner BEFORE normalizing scope so NUL-only owners fail closed.
        sanitize_opt_id(&mut self.team_id);
        sanitize_opt_id(&mut self.owner_canonical_user_id);
        let (scope, owner) = normalize_scope_and_owner(
            self.visibility_scope,
            self.owner_canonical_user_id.take(),
            self.team_id.is_some(),
        );
        self.visibility_scope = scope;
        self.owner_canonical_user_id = owner;

        // C37: Bound identifier columns and sanitize/redact label columns.
        sanitize_opt_id(&mut self.raw_tool_use_id);
        sanitize_opt_id(&mut self.input_fingerprint);
        sanitize_opt_id(&mut self.conversation_id);
        sanitize_opt_id(&mut self.top_level_task_id);
        sanitize_opt_id(&mut self.task_id);
        sanitize_opt_id(&mut self.parent_task_id);
        sanitize_opt_id(&mut self.objective_id);
        sanitize_opt_id(&mut self.agent_id);
        sanitize_opt_id(&mut self.trace_id);
        sanitize_opt_id(&mut self.span_id);

        let mut any_redacted = self.redaction_applied | tool_redacted;
        any_redacted |= sanitize_opt_label(&mut self.agent_name);
        any_redacted |= sanitize_opt_label(&mut self.named_agent_type);
        any_redacted |= sanitize_opt_label(&mut self.catalog_tool_id);
        any_redacted |= sanitize_opt_label(&mut self.operation_name);
        any_redacted |= sanitize_opt_label(&mut self.status);
        any_redacted |= sanitize_opt_label(&mut self.error_kind);

        if let Some(text) = self.redacted_input_preview.take() {
            let (clean, changed) = sanitize_preview(&text, preview_max_chars);
            any_redacted |= changed;
            self.redacted_input_preview = Some(clean);
        }
        if let Some(text) = self.redacted_output_preview.take() {
            let (clean, changed) = sanitize_preview(&text, preview_max_chars);
            any_redacted |= changed;
            self.redacted_output_preview = Some(clean);
        }
        if let Some(reason) = self.denial_reason.take() {
            let (clean, changed) = sanitize_preview(&reason, preview_max_chars);
            any_redacted |= changed;
            self.denial_reason = Some(clean);
        }
        if debug_preview_enabled {
            if let Some(text) = self.debug_input_preview.take() {
                let (clean, changed) = sanitize_preview(&text, debug_preview_max_chars);
                any_redacted |= changed;
                self.debug_input_preview = Some(clean);
            }
            if let Some(text) = self.debug_output_preview.take() {
                let (clean, changed) = sanitize_preview(&text, debug_preview_max_chars);
                any_redacted |= changed;
                self.debug_output_preview = Some(clean);
            }
        } else {
            self.debug_input_preview = None;
            self.debug_output_preview = None;
        }
        let raw_meta = std::mem::replace(&mut self.metadata, Value::Object(Map::new()));
        let (mut clean_meta, meta_redacted) = sanitize_metadata(raw_meta);
        if clamped && let Some(obj) = clean_meta.as_object_mut() {
            obj.insert("_clock_skew_clamped".to_string(), Value::Bool(true));
        }
        any_redacted |= meta_redacted;
        self.metadata = clean_meta;
        self.redaction_applied = any_redacted;
        Ok(())
    }

    pub fn into_checked(
        mut self,
        preview_max_chars: usize,
        debug_preview_enabled: bool,
        debug_preview_max_chars: usize,
    ) -> Result<Checked<Self>, ValidationError> {
        self.normalize_and_validate(
            preview_max_chars,
            debug_preview_enabled,
            debug_preview_max_chars,
        )?;
        Ok(Checked(self))
    }
}

/// Metadata-only local OTLP trace span stored in `telemetry_spans` (C01, C18).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySpan {
    pub span_row_id: String,
    #[serde(skip_deserializing)]
    pub ingest_seq: Option<i64>,
    pub trace_id: String,
    pub span_id: String,
    #[serde(default)]
    pub parent_span_id: Option<String>,
    #[serde(default)]
    pub service_name: Option<String>,
    #[serde(default)]
    pub scope_name: Option<String>,
    pub name: String,
    #[serde(default)]
    pub kind: i32,
    pub start_time_unix_nano: i64,
    pub end_time_unix_nano: i64,
    pub duration_ms: i64,
    #[serde(default)]
    pub status_code: i32,
    #[serde(default)]
    pub status_message: Option<String>,
    #[serde(default = "default_now_iso")]
    pub created_at: String,
    #[serde(default)]
    pub team_id: Option<String>,
    #[serde(default)]
    pub owner_canonical_user_id: Option<String>,
    #[serde(default = "default_private_unowned")]
    pub visibility_scope: VisibilityScope,
    #[serde(default)]
    pub top_level_task_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default = "default_empty_object")]
    pub attributes: Value,
    #[serde(default)]
    pub events: Vec<Value>,
    #[serde(default = "default_empty_object")]
    pub resource: Value,
}

impl TelemetrySpan {
    /// Enforce metadata-only OTLP filtering (C01, C15, C30), UTC RFC 3339 timestamp normalization
    /// (C24, C33), and owner/scope consistency before persistence.
    pub fn normalize_and_validate(&mut self) -> Result<(), ValidationError> {
        self.trace_id = validate_key_id("trace_id", &self.trace_id)?;
        self.span_id = validate_key_id("span_id", &self.span_id)?;
        if self.name.trim().is_empty() {
            return Err(ValidationError("span name must not be empty".into()));
        }
        self.span_row_id = format!("{}:{}", self.trace_id, self.span_id);
        self.ingest_seq = None;
        let (normalized_ts, _) = normalize_rfc3339_utc("created_at", &self.created_at)?;
        self.created_at = normalized_ts;
        let (clean_name, _) = sanitize_preview(self.name.trim(), MAX_SPAN_NAME_CHARS);
        self.name = clean_name;
        if let Some(msg) = self.status_message.take() {
            let (clean_msg, _) = sanitize_preview(&msg, MAX_SPAN_STATUS_MESSAGE_CHARS);
            self.status_message = Some(clean_msg);
        }
        self.duration_ms = self.duration_ms.max(0);
        // F1: Sanitize team_id and owner BEFORE normalizing scope so NUL-only owners fail closed.
        sanitize_opt_id(&mut self.team_id);
        sanitize_opt_id(&mut self.owner_canonical_user_id);
        let (scope, owner) = normalize_scope_and_owner(
            self.visibility_scope,
            self.owner_canonical_user_id.take(),
            self.team_id.is_some(),
        );
        self.visibility_scope = scope;
        self.owner_canonical_user_id = owner;

        // C37: Bound identifier columns and sanitize/redact service_name and scope_name.
        sanitize_opt_id(&mut self.parent_span_id);
        sanitize_opt_id(&mut self.top_level_task_id);
        sanitize_opt_id(&mut self.task_id);
        sanitize_opt_id(&mut self.agent_id);
        sanitize_opt_label(&mut self.service_name);
        sanitize_opt_label(&mut self.scope_name);

        // C30 / C83(4): Enforce strict allowlists and byte caps on attributes, events, and resource
        // directly inside Checked<TelemetrySpan>, and remove raw ownership/scope keys from
        // attributes_json once copied into dedicated columns so team/system queries never leak them.
        self.attributes = match &self.attributes {
            Value::Object(map) => {
                let mut filtered = filter_otlp_attributes(
                    map,
                    is_allowed_otlp_attribute_key,
                    MAX_SPAN_ATTRIBUTES_JSON_BYTES,
                );
                if let Some(obj) = filtered.as_object_mut() {
                    obj.remove("ua.owner_canonical_user_id");
                    obj.remove("ua.visibility_scope");
                }
                filtered
            }
            _ => Value::Object(Map::new()),
        };
        self.events = filter_otlp_events(&self.events);
        self.resource = match &self.resource {
            Value::Object(map) => filter_otlp_attributes(
                map,
                is_allowed_otlp_resource_key,
                MAX_SPAN_RESOURCE_JSON_BYTES,
            ),
            _ => Value::Object(Map::new()),
        };
        Ok(())
    }

    pub fn into_checked(mut self) -> Result<Checked<Self>, ValidationError> {
        self.normalize_and_validate()?;
        Ok(Checked(self))
    }
}

/// Frozen-upper-bound analysis scope (`COALESCE(ingest_seq, 0) <= through_sequence`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryScope {
    pub scope_id: String,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    pub created_at: String,
    #[serde(default)]
    pub created_by: Option<String>,
    #[serde(default)]
    pub team_id: Option<String>,
    pub through_sequence: i64,
    #[serde(default = "default_empty_object")]
    pub filters: Value,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn task_activity_event_deserializes_python_wire_shape() {
        let payload = json!({
            "activity_event_id": "evt-1",
            "message_class": "TaskActivityEvent",
            "created_at": "2026-04-22T12:00:00+00:00",
            "sequence": 7,
            "team_id": "team_test",
            "manager_agent_id": "mgr-1",
            "manager_name": "Lisa",
            "top_level_task_id": "root-1",
            "task_id": "root-1",
            "activity_type": "delegated",
            "stage": "delegating",
            "summary": "Subtask created.",
            "user_visible": true,
            "details": {"subtask_id": "child-1"}
        });
        let event: TaskActivityEvent = serde_json::from_value(payload).unwrap();
        assert_eq!(event.activity_type, TaskActivityType::Delegated);
        assert_eq!(event.stage, TaskActivityStage::Delegating);
        assert!(!event.stage.is_terminal());
        assert!(event.activity_type.is_lead_step());
        assert_eq!(event.activity_type.step_kind(), "delegation");
    }

    #[test]
    fn action_deserialization_ignores_client_supplied_event_id_and_ingest_seq_and_normalizes() {
        let payload = json!({
            "action_event_id": "client-chosen-id",
            "ingest_seq": i64::MAX,
            "action_id": "call_op_1",
            "tool_name": "file_read",
            "phase": "started",
            "attempt_number": 0,
            "visibility_scope": "team",
            "owner_canonical_user_id": "alice",
            "redacted_input_preview": "key sk-proj-1234567890abcdefghij",
            "debug_input_preview": "debug text"
        });
        let mut action: TelemetryActionEvent = serde_json::from_value(payload).unwrap();
        assert!(action.action_event_id.is_empty());
        assert_eq!(action.ingest_seq, None);

        action.normalize_and_validate(512, false, 4096).unwrap();
        assert_eq!(action.attempt_number, 1);
        assert_eq!(
            action.action_event_id,
            deterministic_action_event_id("call_op_1", ActionPhase::Started, 1)
        );
        // Mismatched (team + owner) fails closed to (PrivateUnowned, None).
        assert_eq!(action.visibility_scope, VisibilityScope::PrivateUnowned);
        assert_eq!(action.owner_canonical_user_id, None);
        // Debug preview dropped when disabled; secret redacted in preview.
        assert_eq!(action.debug_input_preview, None);
        assert!(action.redaction_applied);
        assert!(
            !action
                .redacted_input_preview
                .as_deref()
                .unwrap()
                .contains("sk-proj-1234567890")
        );
    }

    #[test]
    fn turn_validation_rejects_empty_id_and_negative_counts_and_normalizes_scope() {
        let mut empty: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "   ",
            "ingest_seq": 999
        }))
        .unwrap();
        assert_eq!(empty.ingest_seq, None);
        assert!(empty.normalize_and_validate(512).is_err());

        let mut negative: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-1",
            "input_tokens": -5
        }))
        .unwrap();
        assert!(negative.normalize_and_validate(512).is_err());

        // Person scope without owner fails closed to PrivateUnowned.
        let mut person_no_owner: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-2",
            "visibility_scope": "person"
        }))
        .unwrap();
        person_no_owner.normalize_and_validate(512).unwrap();
        assert_eq!(
            person_no_owner.visibility_scope,
            VisibilityScope::PrivateUnowned
        );
        assert_eq!(person_no_owner.owner_canonical_user_id, None);
    }

    #[test]
    fn checked_validation_enforces_rfc3339_utc_metadata_caps_and_span_sanitization() {
        // Non-RFC3339 created_at is rejected (cannot escape retention or sort order, C24).
        let bad_ts: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-bad-ts",
            "created_at": "9999-soon"
        }))
        .unwrap();
        assert!(bad_ts.into_checked(512).is_err());

        // Timezone offset is normalized to canonical UTC RFC 3339, and metadata is redacted + capped.
        let mut big_meta = Map::new();
        big_meta.insert("secret".into(), json!("token=sk-proj-1234567890abcdefghij"));
        for i in 0..50 {
            big_meta.insert(format!("k{i:02}"), json!("v".repeat(200)));
        }
        let turn: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-tz",
            "created_at": "2026-04-22T08:00:00-04:00",
            "metadata": Value::Object(big_meta)
        }))
        .unwrap();
        let checked = turn.into_checked(512).unwrap();
        assert_eq!(
            checked.inner().created_at,
            "2026-04-22T12:00:00.000000+00:00"
        );
        let meta_str = serde_json::to_string(&checked.inner().metadata).unwrap();
        assert!(meta_str.len() <= MAX_METADATA_JSON_BYTES);
        assert!(!meta_str.contains("sk-proj-1234567890"));
        assert_eq!(checked.inner().metadata["_truncated"], json!(true));

        // Non-object metadata and >64 list items set _truncated; far-future timestamp is clamped (C33).
        let skewed: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-skew",
            "created_at": "9999-12-31T23:59:59Z",
            "metadata": ["a", "b"]
        }))
        .unwrap();
        let checked_skew = skewed.into_checked(512).unwrap();
        assert!(!checked_skew.inner().created_at.starts_with("9999"));
        assert_eq!(checked_skew.inner().metadata["_truncated"], json!(true));
        assert_eq!(
            checked_skew.inner().metadata["_clock_skew_clamped"],
            json!(true)
        );

        let long_list: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-list",
            "created_at": "2026-04-22T12:00:00Z",
            "metadata": {"nums": (0..100).collect::<Vec<i32>>()}
        }))
        .unwrap();
        let checked_list = long_list.into_checked(512).unwrap();
        assert_eq!(
            checked_list.inner().metadata["nums"]
                .as_array()
                .unwrap()
                .len(),
            64
        );
        assert_eq!(checked_list.inner().metadata["_truncated"], json!(true));

        // C37: Skipping one oversized nested key still preserves later small keys, sender-supplied
        // `_` markers are stripped, and full metadata + clock-skew clamp stays <= MAX_METADATA_JSON_BYTES.
        let nested_big: Vec<Value> = (0..500).map(|_| json!("x".repeat(200))).collect();
        let skipped_turn: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-skip",
            "created_at": "2026-04-22T12:00:00Z",
            "metadata": {
                "a": nested_big,
                "b": "small",
                "c": 1,
                "_clock_skew_clamped": true,
                "_truncated": true
            }
        }))
        .unwrap();
        let checked_skip = skipped_turn.into_checked(512).unwrap();
        assert_eq!(checked_skip.inner().metadata["b"], json!("small"));
        assert_eq!(checked_skip.inner().metadata["c"], json!(1));
        assert_eq!(checked_skip.inner().metadata["_truncated"], json!(true));
        assert!(
            checked_skip
                .inner()
                .metadata
                .get("_clock_skew_clamped")
                .is_none()
        );

        // Full metadata + far-future timestamp stays strictly within MAX_METADATA_JSON_BYTES (C37).
        let mut full_meta = Map::new();
        for i in 0..80 {
            full_meta.insert(format!("f_{i:02}"), Value::String("v".repeat(120)));
        }
        let full_skew: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-full-skew",
            "created_at": "9999-12-31T23:59:59Z",
            "metadata": Value::Object(full_meta)
        }))
        .unwrap();
        let checked_full = full_skew.into_checked(512).unwrap();
        assert_eq!(checked_full.inner().metadata["_truncated"], json!(true));
        assert_eq!(
            checked_full.inner().metadata["_clock_skew_clamped"],
            json!(true)
        );
        assert!(
            serde_json::to_string(&checked_full.inner().metadata)
                .unwrap()
                .len()
                <= MAX_METADATA_JSON_BYTES
        );

        // Span attributes, events, resource, ids, labels, status_message, and name are filtered + capped (C24, C30, C35, C37).
        let span = TelemetrySpan {
            span_row_id: String::new(),
            ingest_seq: None,
            trace_id: "tr-1".into(),
            span_id: "sp-1".into(),
            parent_span_id: Some("p".repeat(500)),
            service_name: Some(format!("svc password=hunter2 {}", "s".repeat(500))),
            scope_name: Some("scope password=hunter2".into()),
            name: format!("tool {}", "a".repeat(400)),
            kind: 1,
            start_time_unix_nano: 0,
            end_time_unix_nano: 10,
            duration_ms: -5,
            status_code: 2,
            status_message: Some("Failed with password=hunter2 ".repeat(30)),
            created_at: "2026-04-22T12:00:00+00:00".into(),
            team_id: None,
            owner_canonical_user_id: None,
            visibility_scope: VisibilityScope::System,
            top_level_task_id: None,
            task_id: None,
            agent_id: None,
            attributes: json!({
                "gen_ai.prompt": "PRIVATE PROMPT password=hunter2",
                "big": "z".repeat(200_000),
                "gen_ai.request.model": "claude-sonnet-4"
            }),
            events: vec![
                json!({"name": "gen_ai.user.message", "attributes": {"content": "PRIVATE MESSAGE"}}),
                json!({"name": "exception", "time_unix_nano": "PRIVATE MESSAGE password=hunter2", "attributes": {"exception.type": "ValueError"}}),
            ],
            resource: json!({
                "process.command_line": "ua --secret=foo",
                "service.name": "ua-agent"
            }),
        };
        let checked_span = span.into_checked().unwrap();
        assert!(checked_span.inner().name.chars().count() <= MAX_SPAN_NAME_CHARS);
        assert_eq!(
            checked_span
                .inner()
                .parent_span_id
                .as_deref()
                .unwrap()
                .chars()
                .count(),
            MAX_ID_CHARS
        );
        let svc = checked_span.inner().service_name.as_deref().unwrap();
        assert!(svc.chars().count() <= MAX_LABEL_CHARS);
        assert!(!svc.contains("hunter2"));
        assert!(
            !checked_span
                .inner()
                .scope_name
                .as_deref()
                .unwrap()
                .contains("hunter2")
        );
        let msg = checked_span.inner().status_message.as_deref().unwrap();
        assert!(msg.chars().count() <= MAX_SPAN_STATUS_MESSAGE_CHARS);
        assert!(!msg.contains("hunter2"));
        assert_eq!(checked_span.inner().duration_ms, 0);
        let attrs_str = serde_json::to_string(&checked_span.inner().attributes).unwrap();
        assert!(attrs_str.len() <= MAX_SPAN_ATTRIBUTES_JSON_BYTES);
        assert!(!attrs_str.contains("PRIVATE PROMPT"));
        assert_eq!(
            checked_span.inner().attributes["gen_ai.request.model"],
            json!("claude-sonnet-4")
        );
        assert_eq!(checked_span.inner().events.len(), 1);
        assert_eq!(checked_span.inner().events[0]["name"], json!("exception"));
        assert!(
            checked_span.inner().events[0]
                .get("time_unix_nano")
                .is_none()
        );
        assert!(
            checked_span
                .inner()
                .resource
                .get("process.command_line")
                .is_none()
        );
        assert_eq!(
            checked_span.inner().resource["service.name"],
            json!("ua-agent")
        );
    }

    #[test]
    fn metadata_key_allowlist_overlong_key_refusal_label_limits_and_team_scope_guard() {
        // C38: Non-field-name metadata keys at top level and nested depths are dropped and mark _truncated.
        let bad_keys: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "turn-bad-keys",
            "created_at": "2026-04-22T12:00:00Z",
            "visibility_scope": "team",
            "team_id": null,
            "conversation_id": "c".repeat(400),
            "provider": "prov password=hunter2",
            "model_id": format!("model-{}", "m".repeat(400)),
            "metadata": {
                "password=hunter2 my card 4111 1111 1111 1111": 1,
                "n": {
                    "api_key=sk-proj-1234567890abcdefghij": 2,
                    "ok_nested.key-1": 3
                }
            }
        }))
        .unwrap();
        let checked_turn = bad_keys.into_checked(512).unwrap();
        // C41(3): Team scope without team_id fails closed to private_unowned.
        assert_eq!(
            checked_turn.inner().visibility_scope,
            VisibilityScope::PrivateUnowned
        );
        // C41(1): Turn optional IDs truncated and labels redacted + capped.
        assert_eq!(
            checked_turn
                .inner()
                .conversation_id
                .as_deref()
                .unwrap()
                .chars()
                .count(),
            MAX_ID_CHARS
        );
        assert!(
            !checked_turn
                .inner()
                .provider
                .as_deref()
                .unwrap()
                .contains("hunter2")
        );
        assert!(
            checked_turn
                .inner()
                .model_id
                .as_deref()
                .unwrap()
                .chars()
                .count()
                <= MAX_LABEL_CHARS
        );
        // C38 assertions:
        let meta_str = serde_json::to_string(&checked_turn.inner().metadata).unwrap();
        assert!(!meta_str.contains("hunter2"));
        assert!(!meta_str.contains("sk-proj-1234567890"));
        assert_eq!(
            checked_turn.inner().metadata["n"]["ok_nested.key-1"],
            json!(3)
        );
        assert_eq!(checked_turn.inner().metadata["_truncated"], json!(true));

        // C41(1,3): Action label redaction/capping + Team scope without team_id fails closed.
        let action: TelemetryActionEvent = serde_json::from_value(json!({
            "action_id": "act-1",
            "created_at": "2026-04-22T12:00:00Z",
            "visibility_scope": "team",
            "task_id": "t".repeat(400),
            "tool_name": "run password=hunter2",
            "operation_name": format!("op-{}", "o".repeat(400)),
            "status": "err password=hunter2",
            "phase": "failed"
        }))
        .unwrap();
        let checked_act = action.into_checked(512, false, 4096).unwrap();
        assert_eq!(
            checked_act.inner().visibility_scope,
            VisibilityScope::PrivateUnowned
        );
        assert_eq!(
            checked_act
                .inner()
                .task_id
                .as_deref()
                .unwrap()
                .chars()
                .count(),
            MAX_ID_CHARS
        );
        assert!(!checked_act.inner().tool_name.contains("hunter2"));
        assert!(
            !checked_act
                .inner()
                .status
                .as_deref()
                .unwrap()
                .contains("hunter2")
        );
        assert!(
            checked_act
                .inner()
                .operation_name
                .as_deref()
                .unwrap()
                .chars()
                .count()
                <= MAX_LABEL_CHARS
        );

        // C41(2): Key IDs longer than MAX_ID_CHARS are refused (never truncated into collisions).
        let long_id = "k".repeat(MAX_ID_CHARS + 1);
        let long_turn: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": long_id,
            "created_at": "2026-04-22T12:00:00Z"
        }))
        .unwrap();
        assert!(long_turn.into_checked(512).is_err());

        let long_action: TelemetryActionEvent = serde_json::from_value(json!({
            "action_id": "a".repeat(MAX_ID_CHARS + 1),
            "tool_name": "read",
            "phase": "started",
            "created_at": "2026-04-22T12:00:00Z"
        }))
        .unwrap();
        assert!(long_action.into_checked(512, false, 4096).is_err());

        let long_span = TelemetrySpan {
            span_row_id: String::new(),
            ingest_seq: None,
            trace_id: "t".repeat(MAX_ID_CHARS + 1),
            span_id: "sp-1".into(),
            parent_span_id: None,
            service_name: None,
            scope_name: None,
            name: "op".into(),
            kind: 1,
            start_time_unix_nano: 0,
            end_time_unix_nano: 1,
            duration_ms: 0,
            status_code: 0,
            status_message: None,
            created_at: "2026-04-22T12:00:00Z".into(),
            team_id: None,
            owner_canonical_user_id: None,
            visibility_scope: VisibilityScope::Team,
            top_level_task_id: None,
            task_id: None,
            agent_id: None,
            attributes: json!({}),
            events: vec![],
            resource: json!({}),
        };
        assert!(long_span.clone().into_checked().is_err());
        let mut teamless_span = long_span;
        teamless_span.trace_id = "tr-ok".into();
        let checked_teamless = teamless_span.into_checked().unwrap();
        assert_eq!(
            checked_teamless.inner().visibility_scope,
            VisibilityScope::PrivateUnowned
        );
    }

    #[test]
    fn deterministic_action_event_id_distinguishes_attempts_and_phases() {
        let a1 = deterministic_action_event_id("call_op_1", ActionPhase::Started, 1);
        let a1_dup = deterministic_action_event_id("call_op_1", ActionPhase::Started, 1);
        let a2 = deterministic_action_event_id("call_op_1", ActionPhase::Started, 2);
        let a1_done = deterministic_action_event_id("call_op_1", ActionPhase::Completed, 1);
        assert_eq!(a1, a1_dup);
        assert_ne!(a1, a2);
        assert_ne!(a1, a1_done);
    }

    #[test]
    fn f1_nul_only_owner_fails_closed_across_turns_actions_and_spans() {
        let ts = "2026-04-22T12:00:00+00:00";

        let turn: TelemetryTurnRecord = serde_json::from_value(json!({
            "turn_id": "t_nul_owner",
            "created_at": ts,
            "team_id": "team_a",
            "visibility_scope": "person",
            "owner_canonical_user_id": "\u{0000}"
        }))
        .unwrap();
        let checked_turn = turn.into_checked(512).unwrap();
        assert_eq!(
            checked_turn.inner().visibility_scope,
            VisibilityScope::PrivateUnowned
        );
        assert_eq!(checked_turn.inner().owner_canonical_user_id, None);

        let action: TelemetryActionEvent = serde_json::from_value(json!({
            "action_id": "act_nul_owner",
            "tool_name": "web_search",
            "phase": "started",
            "created_at": ts,
            "team_id": "team_a",
            "visibility_scope": "person",
            "owner_canonical_user_id": " \u{0000}\u{0000} "
        }))
        .unwrap();
        let checked_action = action.into_checked(512, false, 4096).unwrap();
        assert_eq!(
            checked_action.inner().visibility_scope,
            VisibilityScope::PrivateUnowned
        );
        assert_eq!(checked_action.inner().owner_canonical_user_id, None);

        let span = TelemetrySpan {
            span_row_id: String::new(),
            ingest_seq: None,
            trace_id: "11111111111111111111111111111111".into(),
            span_id: "2222222222222222".into(),
            parent_span_id: None,
            service_name: None,
            scope_name: None,
            name: "op".into(),
            kind: 1,
            start_time_unix_nano: 1_000,
            end_time_unix_nano: 2_000,
            duration_ms: 1,
            status_code: 0,
            status_message: None,
            created_at: ts.into(),
            team_id: Some("team_a".into()),
            owner_canonical_user_id: Some("\0".into()),
            visibility_scope: VisibilityScope::Person,
            top_level_task_id: None,
            task_id: None,
            agent_id: None,
            attributes: json!({}),
            events: vec![],
            resource: json!({}),
        };
        let checked_span = span.into_checked().unwrap();
        assert_eq!(
            checked_span.inner().visibility_scope,
            VisibilityScope::PrivateUnowned
        );
        assert_eq!(checked_span.inner().owner_canonical_user_id, None);
    }

    #[test]
    fn f10_activity_event_created_at_normalizes_utc_and_clamps_future_skew() {
        let mut z_ev: TaskActivityEvent = serde_json::from_value(json!({
            "activity_event_id": "ev_z",
            "created_at": "2026-04-22T12:00:00Z",
            "sequence": 1,
            "activity_type": "completed",
            "stage": "completed",
            "summary": "ok"
        }))
        .unwrap();
        z_ev.sanitize_and_validate().unwrap();
        assert_eq!(z_ev.created_at, "2026-04-22T12:00:00+00:00");

        let mut offset_ev: TaskActivityEvent = serde_json::from_value(json!({
            "activity_event_id": "ev_off",
            "created_at": "2026-04-22T17:30:00.123456+05:30",
            "sequence": 2,
            "activity_type": "completed",
            "stage": "completed",
            "summary": "ok"
        }))
        .unwrap();
        offset_ev.sanitize_and_validate().unwrap();
        assert_eq!(offset_ev.created_at, "2026-04-22T12:00:00.123456+00:00");

        let mut future_ev: TaskActivityEvent = serde_json::from_value(json!({
            "activity_event_id": "ev_future",
            "created_at": "2099-01-01T00:00:00Z",
            "sequence": 3,
            "activity_type": "completed",
            "stage": "completed",
            "summary": "ok"
        }))
        .unwrap();
        future_ev.sanitize_and_validate().unwrap();
        let parsed = DateTime::parse_from_rfc3339(&future_ev.created_at)
            .unwrap()
            .with_timezone(&Utc);
        assert!((parsed - Utc::now()).num_seconds().abs() <= 10);
        assert!(future_ev.created_at.ends_with("+00:00"));
    }
}

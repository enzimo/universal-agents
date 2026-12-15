//! Wire contracts and storage models for activity events, turns, tool actions, OTLP spans,
//! and frozen-upper-bound analysis scopes.

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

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

/// Per-invocation model turn telemetry record (raw token counts, latency, failover).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryTurnRecord {
    pub turn_id: String,
    #[serde(default)]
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

fn default_private_unowned() -> VisibilityScope {
    VisibilityScope::PrivateUnowned
}

fn default_missing_usage() -> UsageStatus {
    UsageStatus::Missing
}

fn default_attempt_number() -> u32 {
    1
}

/// Correlated tool-action lifecycle event (unified on `action_id` = `step_tool_call_id`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryActionEvent {
    #[serde(default)]
    pub action_event_id: String,
    pub action_id: String,
    #[serde(default)]
    pub raw_tool_use_id: Option<String>,
    #[serde(default)]
    pub input_fingerprint: Option<String>,
    #[serde(default)]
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
    /// Fill `action_event_id` deterministically when empty.
    pub fn ensure_event_id(&mut self) {
        if self.action_event_id.trim().is_empty() {
            let attempt = self.attempt_number.max(1);
            self.attempt_number = attempt;
            self.action_event_id =
                deterministic_action_event_id(&self.action_id, self.phase, attempt);
        }
    }
}

/// Metadata-only local OTLP trace span stored in `telemetry_spans` (C01).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySpan {
    pub span_row_id: String,
    #[serde(default)]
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
    fn deterministic_action_event_id_distinguishes_attempts_and_phases() {
        let a1 = deterministic_action_event_id("call_op_1", ActionPhase::Started, 1);
        let a1_dup = deterministic_action_event_id("call_op_1", ActionPhase::Started, 1);
        let a2 = deterministic_action_event_id("call_op_1", ActionPhase::Started, 2);
        let a1_done = deterministic_action_event_id("call_op_1", ActionPhase::Completed, 1);
        assert_eq!(a1, a1_dup);
        assert_ne!(a1, a2);
        assert_ne!(a1, a1_done);
        assert!(a1.starts_with("act_evt_"));
    }

    #[test]
    fn unknown_visibility_defaults_to_private_unowned() {
        assert_eq!(
            VisibilityScope::from_db_str("unexpected"),
            VisibilityScope::PrivateUnowned
        );
        assert_eq!(
            VisibilityScope::from_db_str("person"),
            VisibilityScope::Person
        );
        assert_eq!(
            VisibilityScope::from_db_str("system"),
            VisibilityScope::System
        );
        assert_eq!(VisibilityScope::from_db_str("team"), VisibilityScope::Team);
    }
}

//! HTTP service for `ua-telemetry`: ingest, user/admin activity APIs, SSE streams, and baseline
//! dashboard HTML with full parity to the retired Python `activity_collector/service.py`.

use crate::auth::CollectorAuth;
use crate::config::CollectorRuntimeConfig;
use crate::models::{TaskActivityEvent, TaskActivityStage, TaskActivityType};
use crate::retention::format_utc_iso;
use crate::storage::{LeadProgressQuery, RecentEventsFilter, StorageError, TelemetryStore};
use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Query, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Json, Response};
use axum::routing::{get, post};
use base64::Engine;
use chrono::{Duration as ChronoDuration, Utc};
use futures_core::Stream;
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{broadcast, watch};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;
use tokio_stream::wrappers::{BroadcastStream, WatchStream};

/// Exact 1 MiB HTTP body cap matching Python's `ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES`.
pub const ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES: usize = 1_048_576;
pub const CONVERSATION_PROGRESS_DEFAULT_LIMIT: usize = 30;
pub const CONVERSATION_PROGRESS_MAX_LIMIT: usize = 100;
pub const CONVERSATION_PROGRESS_ROOT_LOOKUP_HOURS: i64 = 24;
const DEFAULT_MANAGER_NAMED_AGENT_TYPE: &str = "TeamArchitect";
const SSE_CHANNEL_CAPACITY: usize = 64;
const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);
/// Maximum time `serve_http` waits for open connections to drain after shutdown is signalled (C62).
const HTTP_SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

const TEAM_WIDE_EXCLUDED_ACTIVITY_TYPES: &[&str] = &["thinking"];

const LEAD_STEP_ACTIVITY_TYPES: &[TaskActivityType] = &[
    TaskActivityType::TaskStarted,
    TaskActivityType::Thinking,
    TaskActivityType::PlanUpdated,
    TaskActivityType::ToolPhase,
    TaskActivityType::Delegated,
    TaskActivityType::WaitingOnAgent,
    TaskActivityType::WaitingOnUser,
    TaskActivityType::Resumed,
    TaskActivityType::Synthesizing,
];

const FAVICON_ICO_BYTES: &[u8] = include_bytes!("favicon.ico");
static FAVICON_LINK_TAG: OnceLock<String> = OnceLock::new();

fn favicon_link_tag() -> &'static str {
    FAVICON_LINK_TAG
        .get_or_init(|| {
            let encoded = base64::engine::general_purpose::STANDARD.encode(FAVICON_ICO_BYTES);
            format!(r#"<link rel="icon" href="data:image/x-icon;base64,{encoded}" sizes="any">"#)
        })
        .as_str()
}

/// Live ingest counters reported by `GET /api/admin/health`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CollectorMetrics {
    pub ingest_requests: u64,
    pub ingested_events: u64,
    pub duplicate_or_ignored_events: u64,
    pub last_ingest_at: Option<String>,
}

/// Bounded broadcast hub for `/api/stream/user` and `/api/stream/admin` SSE subscribers.
#[derive(Debug)]
pub struct SseBroadcaster {
    user_tx: broadcast::Sender<String>,
    admin_tx: broadcast::Sender<String>,
}

impl Default for SseBroadcaster {
    fn default() -> Self {
        Self::new()
    }
}

impl SseBroadcaster {
    pub fn new() -> Self {
        let (user_tx, _) = broadcast::channel(SSE_CHANNEL_CAPACITY);
        let (admin_tx, _) = broadcast::channel(SSE_CHANNEL_CAPACITY);
        Self { user_tx, admin_tx }
    }

    pub fn subscribe_user(&self) -> broadcast::Receiver<String> {
        self.user_tx.subscribe()
    }

    pub fn subscribe_admin(&self) -> broadcast::Receiver<String> {
        self.admin_tx.subscribe()
    }

    pub fn publish_refresh(&self) {
        let payload = json!({
            "type": "refresh",
            "timestamp": format_utc_iso(Utc::now()),
        })
        .to_string();
        let _ = self.user_tx.send(payload.clone());
        let _ = self.admin_tx.send(payload);
    }
}

/// Shared application state for the HTTP server.
pub struct AppState {
    pub config: CollectorRuntimeConfig,
    pub store: TelemetryStore,
    pub auth: CollectorAuth,
    pub metrics: Mutex<CollectorMetrics>,
    pub broadcaster: SseBroadcaster,
    sse_shutdown_tx: watch::Sender<bool>,
}

impl AppState {
    pub fn new(config: CollectorRuntimeConfig, store: TelemetryStore) -> Self {
        let auth = CollectorAuth::from_runtime_config(&config);
        let (sse_shutdown_tx, _) = watch::channel(false);
        Self {
            config,
            store,
            auth,
            metrics: Mutex::new(CollectorMetrics::default()),
            broadcaster: SseBroadcaster::new(),
            sse_shutdown_tx,
        }
    }

    /// Signal all open SSE streams to terminate cleanly (called automatically by `serve_http` on
    /// shutdown, C62).
    pub fn close_sse_streams(&self) {
        let _ = self.sse_shutdown_tx.send(true);
    }

    fn record_ingest(&self, inserted: usize, received: usize) {
        let mut metrics = self
            .metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        metrics.ingest_requests += 1;
        metrics.ingested_events += inserted as u64;
        metrics.duplicate_or_ignored_events += received.saturating_sub(inserted) as u64;
        metrics.last_ingest_at = Some(format_utc_iso(Utc::now()));
    }

    fn snapshot_metrics(&self) -> CollectorMetrics {
        self.metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn trace_url(&self, trace_id: Option<&str>) -> Option<String> {
        let trace_id = trace_id.map(str::trim).filter(|s| !s.is_empty())?;
        let base = self
            .config
            .manifest
            .otel_trace_base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        if base.contains("{trace_id}") {
            Some(base.replace("{trace_id}", trace_id))
        } else {
            Some(format!("{}/{}", base.trim_end_matches('/'), trace_id))
        }
    }
}

/// Build the full Axum HTTP router with auth middleware and body size limits.
pub fn build_router(state: Arc<AppState>) -> Router {
    let user_path = state.auth.user_url_path().to_string();
    let admin_path = state.auth.admin_url_path().to_string();

    let mut router = Router::new()
        .route("/healthz", get(handle_healthz))
        .route("/api/activity/events", post(handle_single_event))
        .route("/api/activity/batch", post(handle_batch_events))
        .route("/api/user/team-summary", get(handle_user_summary))
        .route(
            "/api/user/recent-activity",
            get(handle_user_recent_activity),
        )
        .route("/api/user/objectives", get(handle_user_objectives))
        .route(
            "/api/user/conversation-progress",
            get(handle_user_conversation_progress),
        )
        .route("/api/admin/agents", get(handle_admin_agents))
        .route("/api/admin/tasks", get(handle_admin_tasks))
        .route("/api/admin/objectives", get(handle_admin_objectives))
        .route("/api/admin/activity", get(handle_admin_activity))
        .route("/api/admin/health", get(handle_admin_health))
        .route("/api/stream/user", get(handle_user_stream))
        .route("/api/stream/admin", get(handle_admin_stream))
        .route(&user_path, get(handle_user_page));

    if admin_path != user_path {
        router = router.route(&admin_path, get(handle_admin_page));
    }

    router
        .layer(DefaultBodyLimit::max(
            ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES,
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            auth_middleware,
        ))
        .with_state(state)
}

/// Serve the HTTP router on `listener` until `shutdown` signals `true`, terminating open SSE
/// streams immediately and capping total post-signal drain time (C62).
pub async fn serve_http(
    state: Arc<AppState>,
    listener: TcpListener,
    mut shutdown: watch::Receiver<bool>,
) -> std::io::Result<()> {
    let sse_state = Arc::clone(&state);
    let router = build_router(state);
    let (drain_tx, mut drain_rx) = watch::channel(false);
    let mut serve_fut = Box::pin(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                if *drain_rx.borrow() {
                    return;
                }
                while drain_rx.changed().await.is_ok() {
                    if *drain_rx.borrow() {
                        break;
                    }
                }
            })
            .await
    });

    let wait_shutdown = async {
        if *shutdown.borrow() {
            return;
        }
        while shutdown.changed().await.is_ok() {
            if *shutdown.borrow() {
                break;
            }
        }
    };

    tokio::select! {
        res = &mut serve_fut => return res,
        () = wait_shutdown => {}
    }

    // End every open SSE stream so axum's graceful shutdown drains cleanly instead of hanging,
    // and enforce a hard upper bound in case a non-SSE peer keeps a socket open (C62).
    sse_state.close_sse_streams();
    let _ = drain_tx.send(true);
    match tokio::time::timeout(HTTP_SHUTDOWN_DRAIN_TIMEOUT, serve_fut).await {
        Ok(res) => res,
        Err(_) => {
            tracing::warn!(
                event = "http_shutdown_drain_timeout",
                timeout_secs = HTTP_SHUTDOWN_DRAIN_TIMEOUT.as_secs(),
                "HTTP server exceeded graceful drain timeout; closing remaining connections"
            );
            Ok(())
        }
    }
}

async fn auth_middleware(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let path = req.uri().path();
    if let Some(audience) = state.auth.classify_audience(path)
        && let Err(rejection) = state.auth.verify_headers(audience, req.headers())
    {
        return rejection.into_response();
    }
    next.run(req).await
}

fn storage_err_response(err: StorageError) -> Response {
    match err {
        StorageError::Unavailable(msg) | StorageError::LockTimeout(msg) => {
            tracing::warn!(event = "http_storage_unavailable", error = %msg);
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "Telemetry storage is temporarily unavailable.",
            )
                .into_response()
        }
        StorageError::InvalidArgument(msg) => (StatusCode::BAD_REQUEST, msg).into_response(),
        other => {
            tracing::error!(event = "http_storage_error", error = %other);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal telemetry storage error.",
            )
                .into_response()
        }
    }
}

async fn handle_healthz() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({ "status": "ok" })))
}

async fn handle_single_event(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let mut event: TaskActivityEvent = match serde_json::from_slice(&body) {
        Ok(ev) => ev,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("Invalid TaskActivityEvent payload: {err}"),
            )
                .into_response();
        }
    };
    if let Err(err) = event.sanitize_and_validate() {
        return (StatusCode::BAD_REQUEST, err.to_string()).into_response();
    }
    let should_broadcast = !event.activity_type.is_team_wide_excluded();
    let inserted = match state
        .store
        .upsert_sanitized_activity_events(vec![event])
        .await
    {
        Ok(n) => n,
        Err(err) => return storage_err_response(err),
    };
    state.record_ingest(inserted, 1);
    if should_broadcast {
        state.broadcaster.publish_refresh();
    }
    (
        StatusCode::ACCEPTED,
        Json(json!({ "accepted": 1, "inserted": inserted })),
    )
        .into_response()
}

async fn handle_batch_events(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let payload: Value = match serde_json::from_slice(&body) {
        Ok(val) => val,
        Err(err) => {
            return (StatusCode::BAD_REQUEST, format!("Invalid JSON body: {err}")).into_response();
        }
    };
    let Some(obj) = payload.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            "Batch payload must be a JSON object.",
        )
            .into_response();
    };
    let raw_events = match obj.get("events") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(_) => {
            return (StatusCode::BAD_REQUEST, "'events' must be a JSON array.").into_response();
        }
    };

    let batch_limit = state.config.manifest.batch_max_events;
    if raw_events.len() > batch_limit {
        tracing::warn!(
            event = "activity_batch_rejected_oversized",
            received = raw_events.len(),
            limit = batch_limit,
            "Rejecting oversized activity collector batch"
        );
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Activity event batch exceeds limit of {batch_limit}."),
        )
            .into_response();
    }

    let mut events = Vec::with_capacity(raw_events.len());
    for (idx, item) in raw_events.into_iter().enumerate() {
        match serde_json::from_value::<TaskActivityEvent>(item) {
            Ok(mut ev) => {
                if let Err(err) = ev.sanitize_and_validate() {
                    return (
                        StatusCode::BAD_REQUEST,
                        format!("Invalid TaskActivityEvent at index {idx}: {err}"),
                    )
                        .into_response();
                }
                events.push(ev);
            }
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    format!("Invalid TaskActivityEvent at index {idx}: {err}"),
                )
                    .into_response();
            }
        }
    }

    let received = events.len();
    // Skip dashboard SSE refreshes when every event in the batch is excluded from team-wide views
    // (e.g. THINKING-only batches).
    let should_broadcast = events
        .iter()
        .any(|ev| !ev.activity_type.is_team_wide_excluded());
    let inserted = match state.store.upsert_sanitized_activity_events(events).await {
        Ok(n) => n,
        Err(err) => return storage_err_response(err),
    };
    state.record_ingest(inserted, received);
    if should_broadcast {
        state.broadcaster.publish_refresh();
    }
    (
        StatusCode::ACCEPTED,
        Json(json!({ "accepted": received, "inserted": inserted })),
    )
        .into_response()
}

async fn list_team_wide_events(
    state: &AppState,
    limit: usize,
    user_visible: Option<bool>,
) -> Result<Vec<TaskActivityEvent>, StorageError> {
    // Exclude THINKING from every team-wide user/admin view so private request thoughts never
    // leak across users or crowd plan_progress notices.
    let mut events = state
        .store
        .list_recent_events(RecentEventsFilter {
            limit,
            team_id: Some(state.config.manifest.team_id.clone()),
            user_visible,
            top_level_task_id: None,
            objective_id: None,
            agent_id: None,
            exclude_activity_types: TEAM_WIDE_EXCLUDED_ACTIVITY_TYPES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            through_sequence: None,
        })
        .await?;
    events.reverse();
    Ok(events)
}

#[derive(Debug, Clone)]
struct CollectorAgentView {
    agent_id: String,
    name: Option<String>,
    named_agent_type: Option<String>,
    is_team_lead: bool,
    is_executing: bool,
    has_execution_capacity: bool,
    is_paused: Option<bool>,
    is_exiting: bool,
    top_level_queue_depth: Option<i64>,
    waiting_top_level_task_count: Option<i64>,
    deferred_message_count: Option<i64>,
    last_seen_at: Option<String>,
    latest_stage: Option<String>,
    latest_activity_type: Option<String>,
    active_task_ids: BTreeSet<String>,
}

fn is_terminal_stage_str(stage: &str) -> bool {
    TaskActivityStage::from_db_str(stage).is_some_and(|s| s.is_terminal())
}

/// Collect agents in first-seen insertion order (matching Python's dict insertion order, C64b).
fn list_agents(events: &[TaskActivityEvent]) -> Vec<CollectorAgentView> {
    let mut agents: Vec<CollectorAgentView> = Vec::new();
    let mut index_by_id: HashMap<String, usize> = HashMap::new();

    let ensure_agent = |agents: &mut Vec<CollectorAgentView>,
                        index_by_id: &mut HashMap<String, usize>,
                        agent_id: Option<&str>,
                        name: Option<&str>,
                        named_agent_type: Option<&str>,
                        is_team_lead: bool|
     -> Option<usize> {
        let stable_id = agent_id.map(str::trim).filter(|s| !s.is_empty())?;
        let idx = if let Some(&existing) = index_by_id.get(stable_id) {
            existing
        } else {
            let new_idx = agents.len();
            agents.push(CollectorAgentView {
                agent_id: stable_id.to_string(),
                name: name.map(str::to_string),
                named_agent_type: named_agent_type.map(str::to_string),
                is_team_lead,
                is_executing: false,
                has_execution_capacity: true,
                is_paused: None,
                is_exiting: false,
                top_level_queue_depth: None,
                waiting_top_level_task_count: None,
                deferred_message_count: None,
                last_seen_at: None,
                latest_stage: None,
                latest_activity_type: None,
                active_task_ids: BTreeSet::new(),
            });
            index_by_id.insert(stable_id.to_string(), new_idx);
            new_idx
        };
        let entry = &mut agents[idx];
        if let Some(n) = name.filter(|s| !s.is_empty()) {
            entry.name = Some(n.to_string());
        }
        if let Some(t) = named_agent_type.filter(|s| !s.is_empty()) {
            entry.named_agent_type = Some(t.to_string());
        }
        entry.is_team_lead = entry.is_team_lead || is_team_lead;
        Some(idx)
    };

    for event in events {
        let mgr_idx = ensure_agent(
            &mut agents,
            &mut index_by_id,
            event.manager_agent_id.as_deref(),
            event.manager_name.as_deref(),
            Some(DEFAULT_MANAGER_NAMED_AGENT_TYPE),
            true,
        );
        let emitter_is_lead = event.manager_agent_id.is_some()
            && event.agent_id.as_deref() == event.manager_agent_id.as_deref();
        let emitter_idx = ensure_agent(
            &mut agents,
            &mut index_by_id,
            event.agent_id.as_deref(),
            event.agent_name.as_deref(),
            event.named_agent_type.as_deref(),
            emitter_is_lead,
        );

        let task_id = event
            .top_level_task_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| event.task_id.as_deref().filter(|s| !s.is_empty()));

        for idx in [mgr_idx, emitter_idx].into_iter().flatten() {
            let agent = &mut agents[idx];
            agent.last_seen_at = Some(event.created_at.clone());
            agent.latest_stage = Some(event.stage.as_str().to_string());
            agent.latest_activity_type = Some(event.activity_type.as_str().to_string());
            if let Some(tid) = task_id {
                if event.stage.is_terminal() {
                    agent.active_task_ids.remove(tid);
                } else {
                    agent.active_task_ids.insert(tid.to_string());
                }
            }
        }
    }

    for agent in &mut agents {
        let active_count = agent.active_task_ids.len();
        agent.is_executing = active_count > 0;
        agent.has_execution_capacity = active_count == 0;
    }
    agents
}

/// Stable sort matching Python `sorted(items, key=lambda item: (item.is_team_lead is not True, item.name or ""))`
/// so ties preserve first-seen insertion order (C64b).
fn sorted_agent_refs(agents: &[CollectorAgentView]) -> Vec<&CollectorAgentView> {
    let mut out: Vec<&CollectorAgentView> = agents.iter().collect();
    out.sort_by(|a, b| {
        (!a.is_team_lead, a.name.as_deref().unwrap_or(""))
            .cmp(&(!b.is_team_lead, b.name.as_deref().unwrap_or("")))
    });
    out
}

fn build_task_states(state: &AppState, events: &[TaskActivityEvent]) -> Vec<Value> {
    struct TaskAccum {
        top_level_task_id: String,
        current_summary: String,
        current_detail: Option<String>,
        stage: String,
        manager_name: Option<String>,
        manager_agent_id: Option<String>,
        objective_id: Option<String>,
        objective_title: Option<String>,
        last_updated_at: String,
        latest_activity_type: String,
        latest_agent_name: Option<String>,
        latest_agent_id: Option<String>,
        events: Vec<Value>,
    }

    let mut map: HashMap<String, TaskAccum> = HashMap::new();
    for event in events {
        let Some(root_id) = event
            .top_level_task_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| event.task_id.as_deref().filter(|s| !s.is_empty()))
        else {
            continue;
        };
        let entry = map.entry(root_id.to_string()).or_insert_with(|| TaskAccum {
            top_level_task_id: root_id.to_string(),
            current_summary: event.summary.clone(),
            current_detail: event.detail.clone(),
            stage: event.stage.as_str().to_string(),
            manager_name: event.manager_name.clone(),
            manager_agent_id: event.manager_agent_id.clone(),
            objective_id: event.objective_id.clone(),
            objective_title: event.objective_title.clone(),
            last_updated_at: event.created_at.clone(),
            latest_activity_type: event.activity_type.as_str().to_string(),
            latest_agent_name: event.agent_name.clone(),
            latest_agent_id: event.agent_id.clone(),
            events: Vec::new(),
        });
        entry.current_summary = event.summary.clone();
        entry.current_detail = event.detail.clone();
        entry.stage = event.stage.as_str().to_string();
        if event.manager_name.as_deref().is_some_and(|s| !s.is_empty()) {
            entry.manager_name = event.manager_name.clone();
        }
        if event
            .manager_agent_id
            .as_deref()
            .is_some_and(|s| !s.is_empty())
        {
            entry.manager_agent_id = event.manager_agent_id.clone();
        }
        if event.objective_id.as_deref().is_some_and(|s| !s.is_empty()) {
            entry.objective_id = event.objective_id.clone();
        }
        if event
            .objective_title
            .as_deref()
            .is_some_and(|s| !s.is_empty())
        {
            entry.objective_title = event.objective_title.clone();
        }
        entry.last_updated_at = event.created_at.clone();
        entry.latest_activity_type = event.activity_type.as_str().to_string();
        entry.latest_agent_name = event.agent_name.clone();
        entry.latest_agent_id = event.agent_id.clone();
        entry.events.push(json!({
            "created_at": event.created_at,
            "summary": event.summary,
            "detail": event.detail,
            "activity_type": event.activity_type.as_str(),
            "stage": event.stage.as_str(),
            "agent_name": event.agent_name,
            "agent_id": event.agent_id,
            "objective_id": event.objective_id,
            "objective_title": event.objective_title,
            "trace_id": event.trace_id,
            "trace_url": state.trace_url(event.trace_id.as_deref()),
            "details": event.details,
        }));
    }

    let mut ordered: Vec<TaskAccum> = map.into_values().collect();
    ordered.sort_by(|a, b| b.last_updated_at.cmp(&a.last_updated_at));
    ordered
        .into_iter()
        .map(|item| {
            let is_terminal = is_terminal_stage_str(&item.stage);
            json!({
                "top_level_task_id": item.top_level_task_id,
                "current_summary": item.current_summary,
                "current_detail": item.current_detail,
                "stage": item.stage,
                "manager_name": item.manager_name,
                "manager_agent_id": item.manager_agent_id,
                "objective_id": item.objective_id,
                "objective_title": item.objective_title,
                "last_updated_at": item.last_updated_at,
                "latest_activity_type": item.latest_activity_type,
                "latest_agent_name": item.latest_agent_name,
                "latest_agent_id": item.latest_agent_id,
                "is_terminal": is_terminal,
                "events": item.events,
            })
        })
        .collect()
}

fn build_objective_states(events: &[TaskActivityEvent]) -> Vec<Value> {
    struct ObjAccum {
        objective_id: String,
        objective_title: Option<String>,
        last_updated_at: String,
        latest_summary: String,
        latest_activity_type: String,
        latest_stage: String,
        task_ids: BTreeSet<String>,
        event_count: usize,
        objective: Option<Map<String, Value>>,
        plan: Option<Map<String, Value>>,
        work_policy: Value,
        work_sessions: Vec<Value>,
        checkpoints: Vec<Value>,
    }

    let mut map: HashMap<String, ObjAccum> = HashMap::new();
    for event in events {
        let Some(obj_id) = event.objective_id.as_deref().filter(|s| !s.is_empty()) else {
            continue;
        };
        let entry = map.entry(obj_id.to_string()).or_insert_with(|| ObjAccum {
            objective_id: obj_id.to_string(),
            objective_title: event.objective_title.clone(),
            last_updated_at: event.created_at.clone(),
            latest_summary: event.summary.clone(),
            latest_activity_type: event.activity_type.as_str().to_string(),
            latest_stage: event.stage.as_str().to_string(),
            task_ids: BTreeSet::new(),
            event_count: 0,
            objective: None,
            plan: None,
            work_policy: Value::Null,
            work_sessions: Vec::new(),
            checkpoints: Vec::new(),
        });
        if event
            .objective_title
            .as_deref()
            .is_some_and(|s| !s.is_empty())
        {
            entry.objective_title = event.objective_title.clone();
        }
        entry.last_updated_at = event.created_at.clone();
        entry.latest_summary = event.summary.clone();
        entry.latest_activity_type = event.activity_type.as_str().to_string();
        entry.latest_stage = event.stage.as_str().to_string();
        entry.event_count += 1;

        if let Some(details) = event.details.as_object() {
            let objective_map = details
                .get("objective")
                .and_then(Value::as_object)
                .or_else(|| {
                    (details.get("message_class").and_then(Value::as_str) == Some("Objective"))
                        .then_some(details)
                });
            if let Some(obj) = objective_map {
                entry.objective = Some(obj.clone());
                if let Some(title) = obj
                    .get("title")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    entry.objective_title = Some(title.to_string());
                }
            }

            let plan_map = details.get("plan").and_then(Value::as_object).or_else(|| {
                (details.get("message_class").and_then(Value::as_str) == Some("Plan"))
                    .then_some(details)
            });
            if let Some(plan) = plan_map {
                entry.plan = Some(plan.clone());
            }

            if let Some(work) = details.get("objective_work").and_then(Value::as_object) {
                entry.work_policy = work.get("policy").cloned().unwrap_or(Value::Null);
                entry.work_sessions = work
                    .get("sessions")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                entry.checkpoints = work
                    .get("checkpoints")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
            }
        }

        if let Some(tid) = event
            .top_level_task_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| event.task_id.as_deref().filter(|s| !s.is_empty()))
        {
            entry.task_ids.insert(tid.to_string());
        }
    }

    let mut ordered: Vec<ObjAccum> = map.into_values().collect();
    ordered.sort_by(|a, b| b.last_updated_at.cmp(&a.last_updated_at));
    ordered
        .into_iter()
        .map(|s| {
            let non_empty = |map: Option<&Map<String, Value>>, key: &str| -> Option<Value> {
                map.and_then(|m| m.get(key)).and_then(|v| match v {
                    Value::Null => None,
                    Value::String(st) if st.is_empty() => None,
                    other => Some(other.clone()),
                })
            };
            let status = non_empty(s.objective.as_ref(), "status")
                .unwrap_or_else(|| Value::String(s.latest_stage.clone()));
            let progress_summary = non_empty(s.objective.as_ref(), "progress_summary")
                .unwrap_or_else(|| Value::String(s.latest_summary.clone()));
            let current_focus = non_empty(s.objective.as_ref(), "current_focus")
                .or_else(|| non_empty(s.plan.as_ref(), "current_focus"))
                .unwrap_or(Value::Null);
            let success_criteria = s
                .objective
                .as_ref()
                .and_then(|m| m.get("success_criteria"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let subgoals = s
                .plan
                .as_ref()
                .and_then(|m| {
                    m.get("plan_steps")
                        .and_then(Value::as_array)
                        .filter(|a| !a.is_empty())
                        .or_else(|| m.get("plan_items").and_then(Value::as_array))
                })
                .cloned()
                .unwrap_or_default();
            let horizon = s
                .objective
                .as_ref()
                .and_then(|m| m.get("horizon"))
                .cloned()
                .unwrap_or(Value::Null);
            let priority = s
                .objective
                .as_ref()
                .and_then(|m| m.get("priority"))
                .cloned()
                .unwrap_or(Value::Null);
            let desired_outcome = s
                .objective
                .as_ref()
                .and_then(|m| m.get("desired_outcome"))
                .cloned()
                .unwrap_or(Value::Null);
            let why = s
                .objective
                .as_ref()
                .and_then(|m| m.get("why"))
                .cloned()
                .unwrap_or(Value::Null);
            json!({
                "objective_id": s.objective_id,
                "objective_title": s.objective_title,
                "last_updated_at": s.last_updated_at,
                "latest_summary": s.latest_summary,
                "latest_activity_type": s.latest_activity_type,
                "latest_stage": s.latest_stage,
                "task_ids": s.task_ids.into_iter().collect::<Vec<_>>(),
                "event_count": s.event_count,
                "objective": s.objective.map(Value::Object).unwrap_or(Value::Null),
                "plan": s.plan.map(Value::Object).unwrap_or(Value::Null),
                "work_policy": s.work_policy,
                "work_sessions": s.work_sessions,
                "checkpoints": s.checkpoints,
                "status": status,
                "horizon": horizon,
                "priority": priority,
                "desired_outcome": desired_outcome,
                "why": why,
                "progress_summary": progress_summary,
                "current_focus": current_focus,
                "success_criteria": success_criteria,
                "subgoals": subgoals,
            })
        })
        .collect()
}

fn build_team_summary(
    team_id: &str,
    agents: &[CollectorAgentView],
    events: &[TaskActivityEvent],
) -> Value {
    let active_agents: Vec<&CollectorAgentView> = agents.iter().filter(|a| !a.is_exiting).collect();
    let latest_event = events.last();
    let manager = active_agents.iter().copied().find(|a| a.is_team_lead);
    let manager_name = manager
        .and_then(|m| m.name.clone())
        .or_else(|| latest_event.and_then(|e| e.manager_name.clone()));
    let manager_agent_id = manager
        .map(|m| m.agent_id.clone())
        .or_else(|| latest_event.and_then(|e| e.manager_agent_id.clone()));

    let mut by_type: BTreeMap<String, usize> = BTreeMap::new();
    for status in &active_agents {
        let key = status
            .named_agent_type
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "unknown".to_string());
        *by_type.entry(key).or_insert(0) += 1;
    }

    let spawned_all: Vec<Value> = events
        .iter()
        .filter(|e| {
            matches!(
                e.activity_type,
                TaskActivityType::Delegated
                    | TaskActivityType::WorkerClaimed
                    | TaskActivityType::WorkerReclaimed
            )
        })
        .map(|e| {
            json!({
                "created_at": e.created_at,
                "summary": e.summary,
                "agent_name": e.agent_name,
                "named_agent_type": e.named_agent_type,
            })
        })
        .collect();
    let spawned_slice = &spawned_all[spawned_all.len().saturating_sub(12)..];

    let mut sorted_active = active_agents.clone();
    sorted_active.sort_by(|a, b| {
        (!a.is_team_lead, a.name.as_deref().unwrap_or(""))
            .cmp(&(!b.is_team_lead, b.name.as_deref().unwrap_or("")))
    });
    let active_workers: Vec<Value> = sorted_active
        .iter()
        .map(|status| {
            json!({
                "agent_id": status.agent_id,
                "name": status.name,
                "named_agent_type": status.named_agent_type,
                "is_executing": status.is_executing,
                "is_paused": status.is_paused,
                "top_level_queue_depth": status.top_level_queue_depth,
                "waiting_top_level_task_count": status.waiting_top_level_task_count,
                "deferred_message_count": status.deferred_message_count,
            })
        })
        .collect();

    json!({
        "team_id": team_id,
        "manager_name": manager_name,
        "manager_agent_id": manager_agent_id,
        "active_agent_count": active_agents.len(),
        "team_composition": by_type,
        "active_workers": active_workers,
        "spawned_or_reclaimed_workers": spawned_slice,
    })
}

async fn build_user_payload(state: &AppState) -> Result<Value, StorageError> {
    let events = list_team_wide_events(state, 400, Some(true)).await?;
    let agents = list_agents(&events);
    let task_states = build_task_states(state, &events);
    let objective_states = build_objective_states(&events);
    let active_tasks: Vec<Value> = task_states
        .into_iter()
        .filter(|t| {
            !t.get("is_terminal")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        })
        .collect();
    let recent_slice = &events[events.len().saturating_sub(30)..];
    let recent_activity: Vec<Value> = recent_slice
        .iter()
        .map(|e| {
            json!({
                "activity_event_id": e.activity_event_id,
                "created_at": e.created_at,
                "summary": e.summary,
                "detail": e.detail,
                "activity_type": e.activity_type.as_str(),
                "stage": e.stage.as_str(),
                "agent_name": e.agent_name,
                "session_key": e.session_key,
                "conversation_id": e.conversation_id,
                "top_level_task_id": e.top_level_task_id,
                "objective_id": e.objective_id,
                "objective_title": e.objective_title,
                "user_visible": e.user_visible,
                "details": e.details,
            })
        })
        .collect();
    Ok(json!({
        "team": build_team_summary(&state.config.manifest.team_id, &agents, &events),
        "objectives": objective_states,
        "tasks_in_progress": active_tasks,
        "recent_activity": recent_activity,
    }))
}

async fn build_admin_payload(state: &AppState) -> Result<Value, StorageError> {
    let events = list_team_wide_events(state, 600, None).await?;
    let agents = list_agents(&events);
    let task_states = build_task_states(state, &events);
    let objective_states = build_objective_states(&events);

    let agent_views: Vec<Value> = sorted_agent_refs(&agents)
        .into_iter()
        .map(|status| {
            let per_agent: Vec<Value> = events
                .iter()
                .filter(|e| e.agent_id.as_deref() == Some(status.agent_id.as_str()))
                .map(|e| {
                    json!({
                        "created_at": e.created_at,
                        "summary": e.summary,
                        "activity_type": e.activity_type.as_str(),
                        "stage": e.stage.as_str(),
                        "trace_id": e.trace_id,
                        "trace_url": state.trace_url(e.trace_id.as_deref()),
                    })
                })
                .collect();
            let recent = &per_agent[per_agent.len().saturating_sub(12)..];
            json!({
                "agent_id": status.agent_id,
                "name": status.name,
                "named_agent_type": status.named_agent_type,
                "is_team_lead": status.is_team_lead,
                "is_executing": status.is_executing,
                "has_execution_capacity": status.has_execution_capacity,
                "is_paused": status.is_paused,
                "is_exiting": status.is_exiting,
                "top_level_queue_depth": status.top_level_queue_depth,
                "waiting_top_level_task_count": status.waiting_top_level_task_count,
                "deferred_message_count": status.deferred_message_count,
                "diagnostic": {
                    "activity_source": "collector_events",
                    "active_task_count": status.active_task_ids.len(),
                    "latest_stage": status.latest_stage,
                    "latest_activity_type": status.latest_activity_type,
                },
                "last_seen_at": status.last_seen_at,
                "recent_activity": recent,
            })
        })
        .collect();

    let activity_slice = &events[events.len().saturating_sub(80)..];
    let activity: Vec<Value> = activity_slice
        .iter()
        .map(|e| {
            json!({
                "created_at": e.created_at,
                "summary": e.summary,
                "detail": e.detail,
                "activity_type": e.activity_type.as_str(),
                "stage": e.stage.as_str(),
                "agent_name": e.agent_name,
                "agent_id": e.agent_id,
                "top_level_task_id": e.top_level_task_id,
                "objective_id": e.objective_id,
                "objective_title": e.objective_title,
                "trace_id": e.trace_id,
                "trace_url": state.trace_url(e.trace_id.as_deref()),
                "details": e.details,
                "user_visible": e.user_visible,
            })
        })
        .collect();

    Ok(json!({
        "agents": agent_views,
        "objectives": objective_states,
        "tasks": task_states,
        "activity": activity,
    }))
}

/// Structural TeamLead-only filter (survives lead replacement/takeover).
fn is_lead_step_event(event: &TaskActivityEvent, root_task_id: &str) -> bool {
    if !LEAD_STEP_ACTIVITY_TYPES.contains(&event.activity_type) {
        return false;
    }
    if event.activity_type == TaskActivityType::Thinking {
        return event.task_id.as_deref() == Some(root_task_id);
    }
    if !event.user_visible {
        return false;
    }
    if event.activity_type == TaskActivityType::Delegated {
        return event.parent_task_id.as_deref() == Some(root_task_id);
    }
    event.task_id.as_deref() == Some(root_task_id)
}

fn step_kind(activity_type: &TaskActivityType) -> &'static str {
    match activity_type {
        TaskActivityType::Thinking => "thinking",
        TaskActivityType::Delegated | TaskActivityType::WaitingOnAgent => "delegation",
        _ => "step",
    }
}

async fn handle_user_summary(State(state): State<Arc<AppState>>) -> Response {
    match build_user_payload(&state).await {
        Ok(payload) => (StatusCode::OK, Json(payload)).into_response(),
        Err(err) => storage_err_response(err),
    }
}

async fn handle_user_recent_activity(State(state): State<Arc<AppState>>) -> Response {
    match build_user_payload(&state).await {
        Ok(payload) => (
            StatusCode::OK,
            Json(json!({ "recent_activity": payload["recent_activity"] })),
        )
            .into_response(),
        Err(err) => storage_err_response(err),
    }
}

async fn handle_user_objectives(State(state): State<Arc<AppState>>) -> Response {
    match build_user_payload(&state).await {
        Ok(payload) => (
            StatusCode::OK,
            Json(json!({ "objectives": payload["objectives"] })),
        )
            .into_response(),
        Err(err) => storage_err_response(err),
    }
}

async fn handle_user_conversation_progress(
    State(state): State<Arc<AppState>>,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    if params
        .get("conversation_id")
        .is_some_and(|s| s.contains('\0'))
        || params
            .get("top_level_task_id")
            .is_some_and(|s| s.contains('\0'))
    {
        return (
            StatusCode::BAD_REQUEST,
            "Query parameters must not contain NUL characters.",
        )
            .into_response();
    }
    let conversation_id = params
        .get("conversation_id")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let top_level_task_id = params
        .get("top_level_task_id")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if conversation_id.is_none() && top_level_task_id.is_none() {
        return (
            StatusCode::BAD_REQUEST,
            "At least one of top_level_task_id or conversation_id is required.",
        )
            .into_response();
    }

    let limit = match params
        .get("limit")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        None => CONVERSATION_PROGRESS_DEFAULT_LIMIT,
        Some(raw) => match raw.parse::<isize>() {
            Ok(parsed) => parsed.clamp(1, CONVERSATION_PROGRESS_MAX_LIMIT as isize) as usize,
            Err(_) => {
                return (StatusCode::BAD_REQUEST, "limit must be an integer.").into_response();
            }
        },
    };

    let team_id = state.config.manifest.team_id.clone();
    let resolved_root = match top_level_task_id {
        Some(root) => Some(root),
        None => match conversation_id.as_ref() {
            Some(conv) => {
                let cutoff = format_utc_iso(
                    Utc::now() - ChronoDuration::hours(CONVERSATION_PROGRESS_ROOT_LOOKUP_HOURS),
                );
                match state
                    .store
                    .find_latest_top_level_task_id(
                        conv.clone(),
                        Some(team_id.clone()),
                        Some(cutoff),
                    )
                    .await
                {
                    Ok(found) => found,
                    Err(err) => return storage_err_response(err),
                }
            }
            None => None,
        },
    };

    let Some(root_id) = resolved_root else {
        let mut resp = (
            StatusCode::OK,
            Json(json!({
                "conversation_id": conversation_id,
                "top_level_task_id": Value::Null,
                "stage": Value::Null,
                "is_terminal": false,
                "delegated_total": 0,
                "delegated_responded": 0,
                "steps": [],
            })),
        )
            .into_response();
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        return resp;
    };

    let mut lead_events = match state
        .store
        .list_lead_progress_events(LeadProgressQuery {
            top_level_task_id: root_id.clone(),
            lead_step_types: LEAD_STEP_ACTIVITY_TYPES
                .iter()
                .map(|t| t.as_str().to_string())
                .collect(),
            team_id: Some(team_id.clone()),
            conversation_id: conversation_id.clone(),
            limit,
        })
        .await
    {
        Ok(ev) => ev,
        Err(err) => return storage_err_response(err),
    };
    lead_events.reverse();

    let summary = match state
        .store
        .summarize_root_delegations(root_id.clone(), Some(team_id), conversation_id.clone())
        .await
    {
        Ok(s) => s,
        Err(err) => return storage_err_response(err),
    };

    let mut resolved_conversation = summary.conversation_id.or(conversation_id);
    let mut lead_steps: Vec<Value> = Vec::new();
    let mut prev_activity_type: Option<&TaskActivityType> = None;

    for event in &lead_events {
        if resolved_conversation.is_none()
            && event
                .conversation_id
                .as_deref()
                .is_some_and(|s| !s.is_empty())
        {
            resolved_conversation = event.conversation_id.clone();
        }
        if !is_lead_step_event(event, &root_id) {
            continue;
        }
        if event.activity_type == TaskActivityType::WaitingOnAgent
            && prev_activity_type == Some(&TaskActivityType::WaitingOnAgent)
        {
            // Collapse consecutive waiting_on_agent duplicates preserving earliest id & created_at.
            continue;
        }
        let tool_name = event
            .details
            .as_object()
            .and_then(|d| d.get("tool_name"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        lead_steps.push(json!({
            "id": event.activity_event_id,
            "created_at": event.created_at,
            "activity_type": event.activity_type.as_str(),
            "stage": event.stage.as_str(),
            "kind": step_kind(&event.activity_type),
            "summary": event.summary,
            "tool_name": tool_name,
        }));
        prev_activity_type = Some(&event.activity_type);
    }

    let steps_slice = &lead_steps[lead_steps.len().saturating_sub(limit)..];
    let root_is_terminal = summary.stage.as_deref().is_some_and(is_terminal_stage_str);
    let mut resp = (
        StatusCode::OK,
        Json(json!({
            "conversation_id": resolved_conversation,
            "top_level_task_id": root_id,
            "stage": summary.stage,
            "is_terminal": root_is_terminal,
            "delegated_total": summary.delegated_total,
            "delegated_responded": summary.delegated_responded,
            "steps": steps_slice,
        })),
    )
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

async fn handle_admin_agents(State(state): State<Arc<AppState>>) -> Response {
    match build_admin_payload(&state).await {
        Ok(payload) => {
            (StatusCode::OK, Json(json!({ "agents": payload["agents"] }))).into_response()
        }
        Err(err) => storage_err_response(err),
    }
}

async fn handle_admin_tasks(State(state): State<Arc<AppState>>) -> Response {
    match build_admin_payload(&state).await {
        Ok(payload) => (StatusCode::OK, Json(json!({ "tasks": payload["tasks"] }))).into_response(),
        Err(err) => storage_err_response(err),
    }
}

async fn handle_admin_objectives(State(state): State<Arc<AppState>>) -> Response {
    match build_admin_payload(&state).await {
        Ok(payload) => (
            StatusCode::OK,
            Json(json!({ "objectives": payload["objectives"] })),
        )
            .into_response(),
        Err(err) => storage_err_response(err),
    }
}

async fn handle_admin_activity(State(state): State<Arc<AppState>>) -> Response {
    match build_admin_payload(&state).await {
        Ok(payload) => (
            StatusCode::OK,
            Json(json!({ "activity": payload["activity"] })),
        )
            .into_response(),
        Err(err) => storage_err_response(err),
    }
}

async fn handle_admin_health(State(state): State<Arc<AppState>>) -> Response {
    let repo_health = match state.store.get_health().await {
        Ok(h) => h,
        Err(err) => return storage_err_response(err),
    };
    let collector_metrics = state.snapshot_metrics();
    (
        StatusCode::OK,
        Json(json!({
            "repository": repo_health,
            "collector": collector_metrics,
            "team_id": state.config.manifest.team_id,
        })),
    )
        .into_response()
}

type SseBoxStream = Pin<Box<dyn Stream<Item = Result<SseEvent, Infallible>> + Send>>;

enum SseSignal {
    Event(SseEvent),
    Shutdown,
}

fn make_sse_response(
    rx: broadcast::Receiver<String>,
    shutdown_rx: watch::Receiver<bool>,
) -> Response {
    let stream: SseBoxStream = if *shutdown_rx.borrow() {
        Box::pin(tokio_stream::empty())
    } else {
        let initial = tokio_stream::once(Ok::<SseEvent, Infallible>(
            SseEvent::default().data(r#"{"type":"ready"}"#),
        ));
        let updates = BroadcastStream::new(rx).filter_map(|item| match item {
            Ok(payload) => Some(SseSignal::Event(SseEvent::default().data(payload))),
            Err(BroadcastStreamRecvError::Lagged(_)) => {
                let payload = json!({
                    "type": "refresh",
                    "timestamp": format_utc_iso(Utc::now()),
                })
                .to_string();
                Some(SseSignal::Event(SseEvent::default().data(payload)))
            }
        });
        let shutdown_stream = WatchStream::new(shutdown_rx)
            .filter_map(|stopped| stopped.then_some(SseSignal::Shutdown));
        let live = updates.merge(shutdown_stream).map_while(|sig| match sig {
            SseSignal::Event(ev) => Some(Ok(ev)),
            SseSignal::Shutdown => None,
        });
        Box::pin(initial.chain(live))
    };
    let mut resp = Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(SSE_KEEPALIVE_INTERVAL))
        .into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp
}

async fn handle_user_stream(State(state): State<Arc<AppState>>) -> Response {
    let rx = state.broadcaster.subscribe_user();
    make_sse_response(rx, state.sse_shutdown_tx.subscribe())
}

async fn handle_admin_stream(State(state): State<Arc<AppState>>) -> Response {
    let rx = state.broadcaster.subscribe_admin();
    make_sse_response(rx, state.sse_shutdown_tx.subscribe())
}

async fn handle_user_page() -> Html<String> {
    Html(render_baseline_html(
        "Team Activity",
        "/api/user/team-summary",
        "/api/stream/user",
        "user",
    ))
}

async fn handle_admin_page() -> Html<String> {
    Html(render_baseline_html(
        "Team Admin",
        "/api/admin/activity",
        "/api/stream/admin",
        "admin",
    ))
}

/// Render the baseline `/user` and `/admin` HTML dashboards matching Python `service.py` (upgraded
/// with analytics/trace views in Phase 4 `dashboard.rs`).
pub fn render_baseline_html(
    title: &str,
    summary_endpoint: &str,
    stream_endpoint: &str,
    mode: &str,
) -> String {
    let favicon = favicon_link_tag();
    let mode_js = serde_json::to_string(mode).unwrap_or_else(|_| "\"user\"".into());
    let summary_js = serde_json::to_string(summary_endpoint).unwrap_or_else(|_| "\"\"".into());
    let stream_js = serde_json::to_string(stream_endpoint).unwrap_or_else(|_| "\"\"".into());
    format!(
        r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  {favicon}
  <style>
    :root {{
      --bg: #f2f5f7;
      --fg: #17212b;
      --muted: #637083;
      --panel: rgba(255,255,255,.88);
      --line: #d8e0e7;
      --accent: #176b87;
      --good: #1f7a55;
      --warn: #a56012;
    }}
    body {{ margin: 0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif; background: radial-gradient(circle at top left, #fff, var(--bg)); color: var(--fg); }}
    main {{ max-width: 1360px; margin: 0 auto; padding: 24px; }}
    h1, h2 {{ margin: 0 0 12px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }}
    .panel {{ background: var(--panel); backdrop-filter: blur(14px); border: 1px solid var(--line); border-radius: 14px; padding: 16px; box-shadow: 0 10px 30px rgba(18,37,54,.05); }}
    .wide {{ grid-column: 1 / -1; }}
    .objective-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 12px; }}
    .objective {{ border: 1px solid var(--line); border-radius: 12px; padding: 14px; background: rgba(255,255,255,.72); }}
    .row {{ display: flex; gap: 8px; align-items: center; justify-content: space-between; flex-wrap: wrap; }}
    .badge {{ display: inline-block; border: 1px solid var(--line); border-radius: 999px; padding: 2px 8px; font-size: 12px; color: var(--muted); }}
    .budget {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 10px; }}
    .metric {{ background: #edf3f6; border-radius: 8px; padding: 7px; font-size: 12px; }}
    .subgoals {{ list-style: none; padding: 0; }}
    .subgoals li {{ border-left: 3px solid var(--line); padding-left: 9px; }}
    .subgoals li[data-status="completed"] {{ border-color: var(--good); }}
    .subgoals li[data-status="in_progress"] {{ border-color: var(--accent); }}
    .muted {{ color: var(--muted); }}
    .mono {{ font-family: 'SFMono-Regular', Consolas, monospace; font-size: 12px; }}
    ul {{ padding-left: 18px; margin: 8px 0 0; }}
    li {{ margin: 6px 0; }}
    a {{ color: var(--accent); }}
    pre {{ white-space: pre-wrap; word-break: break-word; }}
  </style>
</head>
<body>
  <main>
    <h1>{title}</h1>
    <p class="muted">Live team activity dashboard. Refreshes automatically when new curated events arrive.</p>
    <div id="content" class="grid"></div>
  </main>
  <script>
    const mode = {mode_js};
    const summaryEndpoint = {summary_js};
    const streamEndpoint = {stream_js};
    function apiUrl(path) {{
      return new URL(path, window.location.origin).toString();
    }}

    function escapeHtml(value) {{
      return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }}

    function safeTraceLink(value) {{
      if (!value) return "";
      try {{
        const url = new URL(String(value), window.location.origin);
        if (url.protocol !== "http:" && url.protocol !== "https:") return "";
        return `<div><a href="${{escapeHtml(url.toString())}}" target="_blank" rel="noreferrer">trace</a></div>`;
      }} catch (_error) {{
        return "";
      }}
    }}

    function renderObjectives(objectives) {{
      return `<section class="panel wide"><div class="row"><h2>Objectives</h2><span class="muted">goals, subgoals, evidence, and bounded runs</span></div>
        <div class="objective-grid">${{(objectives || []).map(item => {{
          const policy = item.work_policy || null;
          const sessions = item.work_sessions || [];
          const latest = sessions[0] || null;
          const budget = latest?.budget || policy?.budget || {{}};
          const checkpointToolReserve = Number(budget.checkpoint_reserve_tool_calls || 0);
          const materialToolAllowance = Math.max(0, Number(budget.tool_calls || 0) - checkpointToolReserve);
          const checkpoints = item.checkpoints || [];
          return `<article class="objective">
            <div class="row"><strong>${{escapeHtml(item.objective_title || item.objective_id)}}</strong><span class="badge">${{escapeHtml(item.status || "unknown")}}</span></div>
            <div class="muted mono">${{escapeHtml(item.objective_id)}}</div>
            <p>${{escapeHtml(item.desired_outcome || item.latest_summary || "No desired outcome snapshot yet.")}}</p>
            <div><strong>Progress</strong>: ${{escapeHtml(item.progress_summary || "No evidence delta recorded.")}}</div>
            <div class="muted">Focus: ${{escapeHtml(item.current_focus || "-")}}</div>
            <ul class="subgoals">${{(item.subgoals || []).map(step => `<li data-status="${{escapeHtml(step.status || "planned")}}"><strong>${{escapeHtml(step.title || step.description || "Subgoal")}}</strong><div class="muted">${{escapeHtml(step.status || "planned")}}${{step.result_summary ? " • " + escapeHtml(step.result_summary) : ""}}</div></li>`).join("") || "<li>No current subgoals.</li>"}}</ul>
            ${{policy ? `<div class="row"><span class="badge">time-boxed: ${{escapeHtml(policy.profile_name)}} (${{escapeHtml(policy.profile_source || "configured")}})</span><span class="muted">next: ${{escapeHtml(policy.next_run_at || "scheduler pending")}}</span></div>` : `<span class="badge">continuous execution</span>`}}
            ${{latest ? `<div class="budget"><div class="metric">${{escapeHtml(latest.status)}}<br><span class="muted">session</span></div><div class="metric">${{escapeHtml(latest.total_tokens_used)}} / ${{escapeHtml(budget.total_tokens)}}<br><span class="muted">session tokens</span></div><div class="metric">${{escapeHtml(latest.turns_used)}} / ${{escapeHtml(budget.turns)}}<br><span class="muted">session turns</span></div><div class="metric">${{escapeHtml(latest.tool_calls_used)}} / ${{escapeHtml(budget.tool_calls)}}<br><span class="muted">session tool calls</span><br><span class="muted">${{escapeHtml(materialToolAllowance)}} work + ${{escapeHtml(checkpointToolReserve)}} checkpoint-only</span></div></div>` : ""}}
            ${{checkpoints[0] ? `<p class="muted"><strong>Latest checkpoint:</strong> ${{escapeHtml(checkpoints[0].health)}} — ${{escapeHtml(checkpoints[0].next_subgoal || checkpoints[0].act)}}</p>` : ""}}
          </article>`;
        }}).join("") || "<p>No Objective snapshots have been published.</p>"}}</div></section>`;
    }}

    function renderUser(payload) {{
      const team = payload.team || {{}};
      return `
        ${{renderObjectives(payload.objectives)}}
        <section class="panel">
          <h2>Team</h2>
          <div class="muted">Team: <span class="mono">${{escapeHtml(team.team_id || "-")}}</span></div>
          <div>Manager: ${{escapeHtml(team.manager_name || "-")}}</div>
          <div class="muted mono">${{escapeHtml(team.manager_agent_id || "")}}</div>
          <ul>${{Object.entries(team.team_composition || {{}}).map(([name,count]) => `<li>${{escapeHtml(name)}}: ${{escapeHtml(count)}}</li>`).join("")}}</ul>
        </section>
        <section class="panel">
          <h2>Tasks In Progress</h2>
          <ul>${{(payload.tasks_in_progress || []).map(task => `<li><strong>${{escapeHtml(task.current_summary)}}</strong><div class="muted">${{escapeHtml(task.stage)}} • ${{escapeHtml(task.last_updated_at)}}</div><div>${{escapeHtml(task.current_detail || "")}}</div></li>`).join("") || "<li>No active tasks.</li>"}}</ul>
        </section>
        <section class="panel">
          <h2>Workers</h2>
          <ul>${{(team.active_workers || []).map(worker => `<li><strong>${{escapeHtml(worker.name || worker.agent_id)}}</strong> (${{escapeHtml(worker.named_agent_type || "unknown")}})<div class="muted">executing=${{escapeHtml(worker.is_executing)}} queue=${{escapeHtml(worker.top_level_queue_depth ?? "-")}} waiting=${{escapeHtml(worker.waiting_top_level_task_count ?? "-")}}</div></li>`).join("") || "<li>No live workers.</li>"}}</ul>
        </section>
        <section class="panel">
          <h2>Recent Activity</h2>
          <ul>${{(payload.recent_activity || []).map(item => `<li><strong>${{escapeHtml(item.summary)}}</strong><div class="muted">${{escapeHtml(item.created_at)}} • ${{escapeHtml(item.agent_name || "-")}}</div><div>${{escapeHtml(item.detail || "")}}</div></li>`).join("") || "<li>No recent activity.</li>"}}</ul>
        </section>
      `;
    }}

    function renderAdmin(payload) {{
      return `
        ${{renderObjectives(payload.objectives)}}
        <section class="panel">
          <h2>Recent Admin Activity</h2>
          <ul>${{(payload.activity || []).map(item => `<li><strong>${{escapeHtml(item.summary)}}</strong><div class="muted">${{escapeHtml(item.created_at)}} • ${{escapeHtml(item.agent_name || "-")}} • ${{escapeHtml(item.stage)}}</div>${{safeTraceLink(item.trace_url)}}<div>${{escapeHtml(item.detail || "")}}</div></li>`).join("") || "<li>No activity.</li>"}}</ul>
        </section>
        <section class="panel">
          <h2>Agents</h2>
          <ul id="admin-agents"></ul>
        </section>
        <section class="panel">
          <h2>Tasks</h2>
          <ul id="admin-tasks"></ul>
        </section>
        <section class="panel">
          <h2>Health</h2>
          <pre id="admin-health"></pre>
        </section>
      `;
    }}

    async function render() {{
      const content = document.getElementById("content");
      const response = await fetch(apiUrl(summaryEndpoint));
      const payload = await response.json();
      content.innerHTML = mode === "user" ? renderUser(payload) : renderAdmin(payload);
      if (mode === "admin") {{
        const [agents, tasks, health] = await Promise.all([
          fetch(apiUrl("/api/admin/agents")).then(r => r.json()),
          fetch(apiUrl("/api/admin/tasks")).then(r => r.json()),
          fetch(apiUrl("/api/admin/health")).then(r => r.json()),
        ]);
        document.getElementById("admin-agents").innerHTML = (agents.agents || []).map(agent => `<li><strong>${{escapeHtml(agent.name || agent.agent_id)}}</strong> (${{escapeHtml(agent.named_agent_type || "unknown")}})<div class="muted">${{escapeHtml(agent.agent_id)}} • executing=${{escapeHtml(agent.is_executing)}} • paused=${{escapeHtml(agent.is_paused)}}</div></li>`).join("") || "<li>No agents.</li>";
        document.getElementById("admin-tasks").innerHTML = (tasks.tasks || []).map(task => `<li><strong>${{escapeHtml(task.current_summary)}}</strong><div class="muted">${{escapeHtml(task.top_level_task_id)}} • ${{escapeHtml(task.stage)}}</div></li>`).join("") || "<li>No tasks.</li>";
        document.getElementById("admin-health").textContent = JSON.stringify(health, null, 2);
      }}
    }}

    render();
    const events = new EventSource(apiUrl(streamEndpoint));
    events.onmessage = () => render();
  </script>
</body>
</html>"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{INGEST_TOKEN_HEADER, SHARED_TOKEN_HEADER};
    use crate::config::{
        ActivityCollectorRuntimeManifestV1, ResolvedStorageConfig, RuntimeSecretReferenceV1,
        RuntimeStorageManifestV1, StorageBackend,
    };
    use axum::body::Body;
    use axum::http::Method;
    use http_body_util::BodyExt;
    use tempfile::tempdir;
    use tower::ServiceExt;

    async fn test_state(batch_max_events: usize) -> (tempfile::TempDir, Arc<AppState>) {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("collector.db");
        let cfg = CollectorRuntimeConfig {
            manifest: ActivityCollectorRuntimeManifestV1 {
                schema_version: 1,
                service: "activity_collector".into(),
                source_config_schema_version: 1,
                source_config_sha256: "a".repeat(64),
                content_sha256: "b".repeat(64),
                team_id: "team_test".into(),
                bind_host: "127.0.0.1".into(),
                bind_port: 0,
                user_url_path: "/user".into(),
                admin_url_path: "/admin".into(),
                otel_trace_base_url: Some("https://otel.example/traces/{trace_id}".into()),
                batch_max_events,
                storage: RuntimeStorageManifestV1 {
                    backend: StorageBackend::Sqlite,
                    sqlite_path: Some(db_path.to_string_lossy().into_owned()),
                    postgres_dsn: None,
                },
                user_token: RuntimeSecretReferenceV1::for_env("ACTIVITY_COLLECTOR_USER_TOKEN"),
                admin_token: RuntimeSecretReferenceV1::for_env("ACTIVITY_COLLECTOR_ADMIN_TOKEN"),
                ingest_token: RuntimeSecretReferenceV1::for_env("ACTIVITY_COLLECTOR_INGEST_TOKEN"),
                agent_query_token: None,
                state_dir: Some(dir.path().join("state").to_string_lossy().into_owned()),
                retention_record_path: None,
                retention_grace_state_path: None,
                activity_events_days: 45,
                preview_max_chars: 512,
                debug_preview_enabled: false,
                debug_preview_max_chars: 4096,
                otlp_ingest_enabled: false,
            },
            storage: ResolvedStorageConfig::Sqlite { path: db_path },
            user_token: "user-token".into(),
            admin_token: "admin-token".into(),
            ingest_token: "ingest-token".into(),
            agent_query_token: None,
        };
        let store = TelemetryStore::open_rw(&cfg.storage).await.unwrap();
        (dir, Arc::new(AppState::new(cfg, store)))
    }

    async fn read_body_string(resp: Response) -> String {
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    async fn read_body_json(resp: Response) -> Value {
        let text = read_body_string(resp).await;
        serde_json::from_str(&text).unwrap()
    }

    fn mk_event(
        id: &str,
        activity_type: TaskActivityType,
        stage: TaskActivityStage,
        summary: &str,
        created_at: &str,
        sequence: i64,
    ) -> TaskActivityEvent {
        TaskActivityEvent {
            message_class: "task_activity_event".into(),
            activity_event_id: id.into(),
            created_at: created_at.into(),
            sequence,
            team_id: Some("team_test".into()),
            manager_agent_id: Some("manager-1".into()),
            manager_name: Some("Manager One".into()),
            top_level_task_id: Some("task-top-1".into()),
            task_id: Some("task-top-1".into()),
            parent_task_id: None,
            objective_id: Some("objective_id_docs".into()),
            objective_title: Some("Research docs".into()),
            correlation_id: None,
            conversation_id: Some("conv-1".into()),
            session_key: None,
            agent_id: Some("worker-1".into()),
            agent_name: Some("Worker One".into()),
            named_agent_type: Some("WebResearchAgent".into()),
            activity_type,
            stage,
            summary: summary.into(),
            detail: Some("detail".into()),
            user_visible: true,
            trace_id: Some("trace-1234".into()),
            span_id: None,
            details: json!({}),
        }
    }

    #[tokio::test]
    async fn http_auth_ingest_views_caps_and_html_match_python_parity() {
        let (_dir, state) = test_state(2).await;
        let app = build_router(Arc::clone(&state));

        // 1. /healthz is unauthenticated.
        let healthz = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/healthz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(healthz.status(), StatusCode::OK);

        // 2. Auth checks on ingest (missing, wrong, X-Shared-Token, query param all rejected).
        let ev1 = mk_event(
            "evt-1",
            TaskActivityType::Delegated,
            TaskActivityStage::Delegating,
            "Subtask created and sent to WebResearchAgent.",
            "2026-04-22T12:00:00+00:00",
            1,
        );
        let ev2 = mk_event(
            "evt-2",
            TaskActivityType::Resumed,
            TaskActivityStage::Running,
            "Clarification received; work resumed.",
            "2026-04-22T12:01:00+00:00",
            2,
        );
        let ev3 = mk_event(
            "evt-3",
            TaskActivityType::WorkerReclaimed,
            TaskActivityStage::Running,
            "Internal reclaim",
            "2026-04-22T12:02:00+00:00",
            3,
        );

        let batch_body = serde_json::to_string(&json!({ "events": [&ev1, &ev2] })).unwrap();
        let no_auth = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/activity/batch?token=ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(batch_body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(no_auth.status(), StatusCode::UNAUTHORIZED);

        let shared_hdr = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/activity/batch")
                    .header(SHARED_TOKEN_HEADER, "ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(batch_body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(shared_hdr.status(), StatusCode::UNAUTHORIZED);

        // Oversized batch (> batch_max_events=2) returns 413.
        let too_many = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/activity/batch")
                    .header(INGEST_TOKEN_HEADER, "ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_string(&json!({ "events": [&ev1, &ev2, &ev3] })).unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(too_many.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(
            read_body_string(too_many)
                .await
                .contains("batch exceeds limit of 2")
        );

        // Oversized HTTP body (> 1 MiB) returns 413.
        let oversized = format!(
            r#"{{"events":[],"padding":"{}"}}"#,
            "x".repeat(ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES)
        );
        let too_big = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/activity/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(oversized))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(too_big.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // Valid batch succeeds with 202.
        let ok_batch = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/activity/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(batch_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_batch.status(), StatusCode::ACCEPTED);
        assert_eq!(
            read_body_json(ok_batch).await,
            json!({ "accepted": 2, "inserted": 2 })
        );

        // User summary + Basic auth + WWW-Authenticate challenge on 401.
        let user_unauth = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/user/team-summary")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(user_unauth.status(), StatusCode::UNAUTHORIZED);
        assert!(
            user_unauth
                .headers()
                .get(header::WWW_AUTHENTICATE)
                .unwrap()
                .to_str()
                .unwrap()
                .contains("Activity collector user")
        );

        let user_summary = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/user/team-summary")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(user_summary.status(), StatusCode::OK);
        let up = read_body_json(user_summary).await;
        assert_eq!(up["team"]["manager_name"], json!("Manager One"));
        assert_eq!(up["team"]["team_composition"]["TeamArchitect"], json!(1));
        assert_eq!(up["team"]["team_composition"]["WebResearchAgent"], json!(1));
        assert_eq!(
            up["objectives"][0]["objective_id"],
            json!("objective_id_docs")
        );
        assert_eq!(
            up["tasks_in_progress"][0]["current_summary"],
            json!("Clarification received; work resumed.")
        );

        // Admin tasks + health.
        let admin_tasks = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/admin/tasks")
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(admin_tasks.status(), StatusCode::OK);
        let tp = read_body_json(admin_tasks).await;
        assert_eq!(
            tp["tasks"][0]["events"][0]["trace_url"],
            json!("https://otel.example/traces/trace-1234")
        );

        let admin_health = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/admin/health")
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(admin_health.status(), StatusCode::OK);
        let hp = read_body_json(admin_health).await;
        assert_eq!(hp["repository"]["total_events"], json!(2));
        assert_eq!(hp["collector"]["ingested_events"], json!(2));
        assert_eq!(hp["team_id"], json!("team_test"));

        // Baseline HTML pages render with Basic auth and embedded favicon.
        let basic_admin = format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode("ops:admin-token")
        );
        let admin_html = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/admin")
                    .header("authorization", basic_admin)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(admin_html.status(), StatusCode::OK);
        let html_body = read_body_string(admin_html).await;
        assert!(html_body.contains("<title>Team Admin</title>"));
        assert!(html_body.contains("data:image/x-icon;base64,"));
        assert!(html_body.contains("/api/stream/admin"));
    }

    #[tokio::test]
    async fn thinking_isolation_conversation_progress_and_sse_refresh_behavior() {
        let (_dir, state) = test_state(100).await;
        let app = build_router(Arc::clone(&state));
        let mut user_rx = state.broadcaster.subscribe_user();
        let mut admin_rx = state.broadcaster.subscribe_admin();

        let now = Utc::now();
        let mut think = mk_event(
            "evt-think-1",
            TaskActivityType::Thinking,
            TaskActivityStage::Running,
            "Private medical bill thought",
            &format_utc_iso(now - ChronoDuration::seconds(30)),
            1,
        );
        think.top_level_task_id = Some("root-1".into());
        think.task_id = Some("root-1".into());
        think.user_visible = true; // hostile flag — still must be excluded from team-wide views!

        // Single THINKING event must NOT broadcast SSE refresh.
        let r_think = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/activity/events")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_string(&think).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_think.status(), StatusCode::ACCEPTED);
        assert!(user_rx.try_recv().is_err());
        assert!(admin_rx.try_recv().is_err());

        // THINKING-only batch must NOT broadcast SSE refresh either.
        let mut think2 = think.clone();
        think2.activity_event_id = "evt-think-2".into();
        let r_think_batch = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/activity/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_string(&json!({ "events": [think2] })).unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_think_batch.status(), StatusCode::ACCEPTED);
        assert!(user_rx.try_recv().is_err());
        assert!(admin_rx.try_recv().is_err());

        // Non-THINKING events trigger SSE refresh + test consecutive waiting_on_agent dedup.
        let mut del = mk_event(
            "evt-del-1",
            TaskActivityType::Delegated,
            TaskActivityStage::Delegating,
            "Delegated to specialist.",
            &format_utc_iso(now - ChronoDuration::seconds(20)),
            2,
        );
        del.top_level_task_id = Some("root-1".into());
        del.task_id = Some("child-1".into());
        del.parent_task_id = Some("root-1".into());

        let mut wait1 = mk_event(
            "evt-wait-1",
            TaskActivityType::WaitingOnAgent,
            TaskActivityStage::Waiting,
            "Waiting.",
            &format_utc_iso(now - ChronoDuration::seconds(15)),
            3,
        );
        wait1.top_level_task_id = Some("root-1".into());
        wait1.task_id = Some("root-1".into());

        let mut wait2 = wait1.clone();
        wait2.activity_event_id = "evt-wait-2".into();
        wait2.created_at = format_utc_iso(now - ChronoDuration::seconds(10));
        wait2.sequence = 4;

        let r_batch = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/api/activity/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_string(&json!({ "events": [del, wait1, wait2] })).unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_batch.status(), StatusCode::ACCEPTED);
        assert!(user_rx.try_recv().is_ok());
        assert!(admin_rx.try_recv().is_ok());

        // Team-wide user and admin endpoints never return THINKING.
        let recent = read_body_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/user/recent-activity")
                        .header("authorization", "Bearer user-token")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        for item in recent["recent_activity"].as_array().unwrap() {
            assert_ne!(item["activity_type"], json!("thinking"));
            assert!(!item["summary"].as_str().unwrap().contains("medical bill"));
        }
        let admin_act = read_body_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/admin/activity")
                        .header("authorization", "Bearer admin-token")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        for item in admin_act["activity"].as_array().unwrap() {
            assert_ne!(item["activity_type"], json!("thinking"));
        }

        // Conversation progress includes root THINKING, excludes duplicate consecutive waiting_on_agent,
        // sets Cache-Control: no-store, and validates params.
        let bad_missing = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/user/conversation-progress")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_missing.status(), StatusCode::BAD_REQUEST);

        let bad_limit = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/user/conversation-progress?top_level_task_id=root-1&limit=abc")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_limit.status(), StatusCode::BAD_REQUEST);

        let bad_nul = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/user/conversation-progress?conversation_id=%00")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_nul.status(), StatusCode::BAD_REQUEST);

        let prog_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/user/conversation-progress?top_level_task_id=root-1")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(prog_resp.status(), StatusCode::OK);
        assert_eq!(
            prog_resp.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-store"
        );
        let prog = read_body_json(prog_resp).await;
        let ids: Vec<&str> = prog["steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["id"].as_str().unwrap())
            .collect();
        assert!(ids.contains(&"evt-think-1"));
        assert!(ids.contains(&"evt-del-1"));
        assert!(ids.contains(&"evt-wait-1"));
        assert!(!ids.contains(&"evt-wait-2"));
        assert_eq!(prog["delegated_total"], json!(1));
        assert_eq!(prog["delegated_responded"], json!(0));
    }

    #[tokio::test]
    async fn sse_stream_emits_ready_and_live_refresh_frames() {
        let (_dir, state) = test_state(100).await;
        let app = build_router(Arc::clone(&state));
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/stream/user")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/event-stream"
        );
        let mut body = resp.into_body();
        let first_frame = tokio::time::timeout(Duration::from_secs(2), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let first_text = String::from_utf8(first_frame.into_data().unwrap().to_vec()).unwrap();
        assert!(first_text.contains(r#"{"type":"ready"}"#));

        state.broadcaster.publish_refresh();
        let second_frame = tokio::time::timeout(Duration::from_secs(2), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let second_text = String::from_utf8(second_frame.into_data().unwrap().to_vec()).unwrap();
        assert!(second_text.contains(r#""type":"refresh""#));
    }

    #[tokio::test]
    async fn serve_http_binds_loopback_serves_healthz_and_shuts_down_cleanly() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (_dir, state) = test_state(100).await;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = watch::channel(false);

        let handle = tokio::spawn(serve_http(state, listener, rx));

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).await.unwrap();
        let text = String::from_utf8(raw).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK"));
        assert!(text.contains(r#""status":"ok""#));

        tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("serve_http must exit promptly on shutdown")
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn serve_http_closes_open_sse_streams_and_shuts_down_promptly() {
        // C62: An open /api/stream/user EventSource must receive EOF and serve_http must finish
        // promptly when shutdown fires, rather than hanging on open SSE connections.
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (_dir, state) = test_state(100).await;
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = watch::channel(false);

        let handle = tokio::spawn(serve_http(state, listener, rx));

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(
                b"GET /api/stream/user HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer user-token\r\n\r\n",
            )
            .await
            .unwrap();

        // Read until the initial ready SSE frame arrives.
        let mut buf = Vec::new();
        let mut chunk = [0u8; 512];
        let ready_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            let n = tokio::time::timeout_at(ready_deadline, stream.read(&mut chunk))
                .await
                .expect("timed out waiting for SSE ready frame")
                .unwrap();
            assert!(n > 0, "SSE stream closed before ready frame");
            buf.extend_from_slice(&chunk[..n]);
            let text = String::from_utf8_lossy(&buf);
            if text.contains(r#"{"type":"ready"}"#) {
                assert!(text.starts_with("HTTP/1.1 200 OK"));
                break;
            }
        }

        // Trigger shutdown while the SSE client is still connected: client must reach EOF and
        // serve_http must return within 2 seconds.
        tx.send(true).unwrap();

        let eof_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let mut tail = Vec::new();
        tokio::time::timeout_at(eof_deadline, stream.read_to_end(&mut tail))
            .await
            .expect("SSE client did not observe EOF after shutdown")
            .unwrap();

        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("serve_http hung on open SSE connection during shutdown")
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn team_summary_picks_first_seen_manager_and_breaks_worker_ties_by_insertion_order() {
        // C64b: Match Python dict insertion order when two managers appear (e.g. lead takeover).
        let (_dir, state) = test_state(100).await;
        let app = build_router(Arc::clone(&state));

        let mut e1 = mk_event(
            "evt-mgr-1",
            TaskActivityType::TaskStarted,
            TaskActivityStage::Running,
            "Started by Zoe",
            "2026-04-22T12:00:00+00:00",
            1,
        );
        e1.manager_agent_id = Some("mgr-z".into());
        e1.manager_name = Some("Zoe".into());
        e1.agent_id = Some("w-2".into());
        e1.agent_name = Some("Worker".into());

        let mut e2 = mk_event(
            "evt-mgr-2",
            TaskActivityType::Resumed,
            TaskActivityStage::Running,
            "Takeover by Alice",
            "2026-04-22T12:01:00+00:00",
            2,
        );
        e2.manager_agent_id = Some("mgr-a".into());
        e2.manager_name = Some("Alice".into());
        e2.agent_id = Some("w-1".into());
        e2.agent_name = Some("Worker".into());

        state
            .store
            .upsert_activity_events(vec![e1, e2])
            .await
            .unwrap();

        let summary = read_body_json(
            app.oneshot(
                Request::builder()
                    .uri("/api/user/team-summary")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
        )
        .await;
        // First-seen manager ("Zoe", mgr-z) wins over alphabetically earlier "Alice" (mgr-a).
        assert_eq!(summary["team"]["manager_agent_id"], json!("mgr-z"));
        assert_eq!(summary["team"]["manager_name"], json!("Zoe"));
        // Workers with identical name ("Worker") keep first-seen order (w-2 before w-1).
        let worker_ids: Vec<&str> = summary["team"]["active_workers"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|w| w["name"] == json!("Worker"))
            .map(|w| w["agent_id"].as_str().unwrap())
            .collect();
        assert_eq!(worker_ids, vec!["w-2", "w-1"]);
    }

    #[test]
    fn embedded_favicon_matches_canonical_onboarding_asset() {
        // C64c: Keep the crate-local favicon copy byte-identical to the canonical asset.
        let canonical =
            include_bytes!("../../../assistant_gateway/onboarding_web/assets/favicon.ico");
        assert_eq!(FAVICON_ICO_BYTES, canonical);
    }
}

//! HTTP service for `ua-telemetry`: ingest, user/admin activity APIs, SSE streams, and baseline
//! dashboard HTML with full parity to the retired Python `activity_collector/service.py`.

use crate::analytics::{
    AnalyticsError, AnalyticsRequest, AudienceView, SCOPE_LOWER_BOUNDS_KEY,
    capture_scope_lower_bounds, parse_time_bound, query_actions, query_observations, query_summary,
    query_timeline, query_trace_detail, query_traces, query_turns, query_usage,
};
use crate::auth::CollectorAuth;
use crate::config::CollectorRuntimeConfig;
use crate::doctor::{DoctorOptions, latest_live_retention_cutoff, run_doctor};
use crate::models::{
    TaskActivityEvent, TaskActivityStage, TaskActivityType, TelemetryActionEvent, TelemetryScope,
    TelemetryTurnRecord,
};
use crate::otlp::{OtlpDecodeError, decode_otlp_trace_request, encode_otlp_response};
use crate::retention::format_utc_iso;
use crate::storage::{LeadProgressQuery, RecentEventsFilter, StorageError, TelemetryStore};
use axum::Router;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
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
    pub ingested_turns: u64,
    pub ingested_actions: u64,
    pub ingested_spans: u64,
    pub rejected_requests: u64,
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

    fn record_turn_ingest(&self, inserted: usize) {
        let mut metrics = self
            .metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        metrics.ingest_requests += 1;
        metrics.ingested_turns += inserted as u64;
        metrics.last_ingest_at = Some(format_utc_iso(Utc::now()));
    }

    fn record_action_ingest(&self, inserted: usize) {
        let mut metrics = self
            .metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        metrics.ingest_requests += 1;
        metrics.ingested_actions += inserted as u64;
        metrics.last_ingest_at = Some(format_utc_iso(Utc::now()));
    }

    fn record_span_ingest(&self, inserted: usize) {
        let mut metrics = self
            .metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        metrics.ingest_requests += 1;
        metrics.ingested_spans += inserted as u64;
        metrics.last_ingest_at = Some(format_utc_iso(Utc::now()));
    }

    fn record_rejected_request(&self) {
        let mut metrics = self
            .metrics
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        metrics.rejected_requests += 1;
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
        .route("/api/telemetry/turns/batch", post(handle_batch_turns))
        .route("/api/telemetry/actions/batch", post(handle_batch_actions))
        .route("/v1/traces", post(handle_otlp_traces))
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
        .route(
            "/api/user/telemetry/summary",
            telemetry_route(TelemetryRouteAudience::User, TelemetryQueryKind::Summary),
        )
        .route(
            "/api/user/telemetry/usage",
            telemetry_route(TelemetryRouteAudience::User, TelemetryQueryKind::Usage),
        )
        .route(
            "/api/user/telemetry/actions",
            telemetry_route(TelemetryRouteAudience::User, TelemetryQueryKind::Actions),
        )
        .route(
            "/api/user/telemetry/observations",
            telemetry_route(
                TelemetryRouteAudience::User,
                TelemetryQueryKind::Observations,
            ),
        )
        .route(
            "/api/user/telemetry/traces",
            telemetry_route(TelemetryRouteAudience::User, TelemetryQueryKind::Traces),
        )
        .route(
            "/api/user/telemetry/traces/{trace_id}",
            trace_detail_route(TelemetryRouteAudience::User),
        )
        .route("/api/admin/agents", get(handle_admin_agents))
        .route("/api/admin/tasks", get(handle_admin_tasks))
        .route("/api/admin/objectives", get(handle_admin_objectives))
        .route("/api/admin/activity", get(handle_admin_activity))
        .route("/api/admin/health", get(handle_admin_health))
        .route(
            "/api/admin/telemetry/summary",
            telemetry_route(TelemetryRouteAudience::Admin, TelemetryQueryKind::Summary),
        )
        .route(
            "/api/admin/telemetry/usage",
            telemetry_route(TelemetryRouteAudience::Admin, TelemetryQueryKind::Usage),
        )
        .route(
            "/api/admin/telemetry/turns",
            telemetry_route(TelemetryRouteAudience::Admin, TelemetryQueryKind::Turns),
        )
        .route(
            "/api/admin/telemetry/actions",
            telemetry_route(TelemetryRouteAudience::Admin, TelemetryQueryKind::Actions),
        )
        .route(
            "/api/admin/telemetry/timeline",
            telemetry_route(TelemetryRouteAudience::Admin, TelemetryQueryKind::Timeline),
        )
        .route(
            "/api/admin/telemetry/observations",
            telemetry_route(
                TelemetryRouteAudience::Admin,
                TelemetryQueryKind::Observations,
            ),
        )
        .route(
            "/api/admin/telemetry/traces",
            telemetry_route(TelemetryRouteAudience::Admin, TelemetryQueryKind::Traces),
        )
        .route(
            "/api/admin/telemetry/traces/{trace_id}",
            trace_detail_route(TelemetryRouteAudience::Admin),
        )
        .route(
            "/api/admin/telemetry/scopes",
            get(handle_admin_telemetry_scopes_list).post(handle_admin_telemetry_scopes_create),
        )
        .route(
            "/api/admin/telemetry/scopes/{scope_id}",
            get(handle_admin_telemetry_scope_get),
        )
        .route(
            "/api/admin/telemetry/doctor",
            get(handle_admin_telemetry_doctor),
        )
        // C95: System-agent endpoints serve aggregate metadata & structural observations ONLY
        // (no row-level actions or traces).
        .route(
            "/api/agent/telemetry/system/summary",
            telemetry_route(TelemetryRouteAudience::System, TelemetryQueryKind::Summary),
        )
        .route(
            "/api/agent/telemetry/system/usage",
            telemetry_route(TelemetryRouteAudience::System, TelemetryQueryKind::Usage),
        )
        .route(
            "/api/agent/telemetry/system/observations",
            telemetry_route(
                TelemetryRouteAudience::System,
                TelemetryQueryKind::Observations,
            ),
        )
        .route(
            "/api/agent/telemetry/person/summary",
            telemetry_route(TelemetryRouteAudience::Person, TelemetryQueryKind::Summary),
        )
        .route(
            "/api/agent/telemetry/person/usage",
            telemetry_route(TelemetryRouteAudience::Person, TelemetryQueryKind::Usage),
        )
        .route(
            "/api/agent/telemetry/person/actions",
            telemetry_route(TelemetryRouteAudience::Person, TelemetryQueryKind::Actions),
        )
        .route(
            "/api/agent/telemetry/person/timeline",
            telemetry_route(TelemetryRouteAudience::Person, TelemetryQueryKind::Timeline),
        )
        .route(
            "/api/agent/telemetry/person/observations",
            telemetry_route(
                TelemetryRouteAudience::Person,
                TelemetryQueryKind::Observations,
            ),
        )
        .route(
            "/api/agent/telemetry/person/traces",
            telemetry_route(TelemetryRouteAudience::Person, TelemetryQueryKind::Traces),
        )
        .route(
            "/api/agent/telemetry/person/traces/{trace_id}",
            trace_detail_route(TelemetryRouteAudience::Person),
        )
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
    let event: TaskActivityEvent = match serde_json::from_slice(&body) {
        Ok(ev) => ev,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("Invalid TaskActivityEvent payload: {err}"),
            )
                .into_response();
        }
    };
    let checked = match event.into_checked() {
        Ok(c) => c,
        Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
    };
    let should_broadcast = !checked.inner().activity_type.is_team_wide_excluded();
    let inserted = match state
        .store
        .upsert_checked_activity_events(vec![checked])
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
            Ok(ev) => match ev.into_checked() {
                Ok(checked) => events.push(checked),
                Err(err) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        format!("Invalid TaskActivityEvent at index {idx}: {err}"),
                    )
                        .into_response();
                }
            },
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
        .any(|ev| !ev.inner().activity_type.is_team_wide_excluded());
    let inserted = match state.store.upsert_checked_activity_events(events).await {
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

fn reject_ingest_request(
    state: &AppState,
    event_name: &'static str,
    status: StatusCode,
    reason: String,
    body_bytes: Option<usize>,
) -> Response {
    state.record_rejected_request();
    tracing::warn!(
        event = event_name,
        status = status.as_u16(),
        body_bytes = body_bytes,
        reason = %reason,
        "Rejected telemetry ingest request"
    );
    (status, reason).into_response()
}

fn extract_body_or_reject(
    state: &AppState,
    event_name: &'static str,
    headers: &HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Result<Bytes, Response> {
    match body {
        Ok(bytes) => Ok(bytes),
        Err(err) => {
            let content_len = headers
                .get(header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.trim().parse::<usize>().ok());
            Err(reject_ingest_request(
                state,
                event_name,
                err.status(),
                err.body_text(),
                content_len,
            ))
        }
    }
}

async fn handle_batch_turns(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let body = match extract_body_or_reject(&state, "telemetry_turn_batch_rejected", &headers, body)
    {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let body_bytes = Some(body.len());
    let payload: Value = match serde_json::from_slice(&body) {
        Ok(val) => val,
        Err(err) => {
            return reject_ingest_request(
                &state,
                "telemetry_turn_batch_rejected",
                StatusCode::BAD_REQUEST,
                format!("Invalid JSON body: {err}"),
                body_bytes,
            );
        }
    };
    let Some(obj) = payload.as_object() else {
        return reject_ingest_request(
            &state,
            "telemetry_turn_batch_rejected",
            StatusCode::BAD_REQUEST,
            "Turn batch payload must be a JSON object.".into(),
            body_bytes,
        );
    };
    let raw_turns = match obj.get("turns") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(_) => {
            return reject_ingest_request(
                &state,
                "telemetry_turn_batch_rejected",
                StatusCode::BAD_REQUEST,
                "'turns' must be a JSON array.".into(),
                body_bytes,
            );
        }
    };

    let batch_limit = state.config.manifest.batch_max_events;
    if raw_turns.len() > batch_limit {
        return reject_ingest_request(
            &state,
            "telemetry_turn_batch_rejected",
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Telemetry turn batch exceeds limit of {batch_limit}."),
            body_bytes,
        );
    }

    // C80: Store valid turns and report individual rejected items instead of losing the whole batch.
    let preview_max_chars = state.config.manifest.preview_max_chars;
    let mut turns = Vec::with_capacity(raw_turns.len());
    let mut rejected: Vec<Value> = Vec::new();
    for (idx, item) in raw_turns.into_iter().enumerate() {
        match serde_json::from_value::<TelemetryTurnRecord>(item) {
            Ok(turn) => match turn.into_checked(preview_max_chars) {
                Ok(checked) => turns.push(checked),
                Err(err) => rejected.push(json!({ "index": idx, "reason": err.to_string() })),
            },
            Err(err) => rejected.push(json!({ "index": idx, "reason": err.to_string() })),
        }
    }

    let accepted = turns.len();
    let inserted = match state.store.upsert_turns(turns).await {
        Ok(n) => n,
        Err(err) => {
            state.record_rejected_request();
            return storage_err_response(err);
        }
    };
    state.record_turn_ingest(inserted);
    if !rejected.is_empty() {
        tracing::warn!(
            event = "telemetry_turn_batch_partial_reject",
            accepted = accepted,
            inserted = inserted,
            rejected = rejected.len(),
            "Some telemetry turn records were rejected while valid records were stored"
        );
    }
    (
        StatusCode::ACCEPTED,
        Json(json!({ "accepted": accepted, "inserted": inserted, "rejected": rejected })),
    )
        .into_response()
}

async fn handle_batch_actions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let body =
        match extract_body_or_reject(&state, "telemetry_action_batch_rejected", &headers, body) {
            Ok(b) => b,
            Err(resp) => return resp,
        };
    let body_bytes = Some(body.len());
    let payload: Value = match serde_json::from_slice(&body) {
        Ok(val) => val,
        Err(err) => {
            return reject_ingest_request(
                &state,
                "telemetry_action_batch_rejected",
                StatusCode::BAD_REQUEST,
                format!("Invalid JSON body: {err}"),
                body_bytes,
            );
        }
    };
    let Some(obj) = payload.as_object() else {
        return reject_ingest_request(
            &state,
            "telemetry_action_batch_rejected",
            StatusCode::BAD_REQUEST,
            "Action batch payload must be a JSON object.".into(),
            body_bytes,
        );
    };
    let raw_actions = match obj.get("actions") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(_) => {
            return reject_ingest_request(
                &state,
                "telemetry_action_batch_rejected",
                StatusCode::BAD_REQUEST,
                "'actions' must be a JSON array.".into(),
                body_bytes,
            );
        }
    };

    let batch_limit = state.config.manifest.batch_max_events;
    if raw_actions.len() > batch_limit {
        return reject_ingest_request(
            &state,
            "telemetry_action_batch_rejected",
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Telemetry action batch exceeds limit of {batch_limit}."),
            body_bytes,
        );
    }

    // C80: Store valid actions and report individual rejected items instead of losing the whole batch.
    let preview_max_chars = state.config.manifest.preview_max_chars;
    let debug_preview_enabled = state.config.manifest.debug_preview_enabled;
    let debug_preview_max_chars = state.config.manifest.debug_preview_max_chars;
    let mut actions = Vec::with_capacity(raw_actions.len());
    let mut rejected: Vec<Value> = Vec::new();
    for (idx, item) in raw_actions.into_iter().enumerate() {
        match serde_json::from_value::<TelemetryActionEvent>(item) {
            Ok(action) => match action.into_checked(
                preview_max_chars,
                debug_preview_enabled,
                debug_preview_max_chars,
            ) {
                Ok(checked) => actions.push(checked),
                Err(err) => rejected.push(json!({ "index": idx, "reason": err.to_string() })),
            },
            Err(err) => rejected.push(json!({ "index": idx, "reason": err.to_string() })),
        }
    }

    let accepted = actions.len();
    let inserted = match state.store.upsert_actions(actions).await {
        Ok(n) => n,
        Err(err) => {
            state.record_rejected_request();
            return storage_err_response(err);
        }
    };
    state.record_action_ingest(inserted);
    if !rejected.is_empty() {
        tracing::warn!(
            event = "telemetry_action_batch_partial_reject",
            accepted = accepted,
            inserted = inserted,
            rejected = rejected.len(),
            "Some telemetry action records were rejected while valid records were stored"
        );
    }
    (
        StatusCode::ACCEPTED,
        Json(json!({ "accepted": accepted, "inserted": inserted, "rejected": rejected })),
    )
        .into_response()
}

fn otlp_err_response(
    state: &AppState,
    err: OtlpDecodeError,
    body_bytes: Option<usize>,
) -> Response {
    let (status, msg) = match err {
        OtlpDecodeError::UnsupportedMediaType(msg) => (StatusCode::UNSUPPORTED_MEDIA_TYPE, msg),
        OtlpDecodeError::PayloadTooLarge(msg) => (StatusCode::PAYLOAD_TOO_LARGE, msg),
        OtlpDecodeError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg),
    };
    reject_ingest_request(state, "otlp_ingest_rejected", status, msg, body_bytes)
}

async fn handle_otlp_traces(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    if !state.config.manifest.otlp_ingest_enabled {
        let content_len = headers
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<usize>().ok());
        return reject_ingest_request(
            &state,
            "otlp_ingest_rejected",
            StatusCode::FORBIDDEN,
            "Local OTLP trace ingest is disabled in instance configuration.".into(),
            content_len,
        );
    }

    let body = match extract_body_or_reject(&state, "otlp_ingest_rejected", &headers, body) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let body_bytes = Some(body.len());

    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string);
    let content_encoding = match headers.get(header::CONTENT_ENCODING) {
        None => None,
        Some(v) => match v.to_str() {
            Ok(s) => Some(s.to_string()),
            Err(_) => {
                return reject_ingest_request(
                    &state,
                    "otlp_ingest_rejected",
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "Unsupported Content-Encoding header for OTLP traces.".into(),
                    body_bytes,
                );
            }
        },
    };

    let decode_res = tokio::task::spawn_blocking(move || {
        decode_otlp_trace_request(&body, content_type.as_deref(), content_encoding.as_deref())
    })
    .await;

    let decoded = match decode_res {
        Ok(Ok(parsed)) => parsed,
        Ok(Err(err)) => return otlp_err_response(&state, err, body_bytes),
        Err(err) => {
            state.record_rejected_request();
            tracing::error!(event = "otlp_decode_join_error", error = %err);
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to process OTLP trace payload.",
            )
                .into_response();
        }
    };

    let inserted = match state.store.upsert_spans(decoded.spans).await {
        Ok(n) => n,
        Err(err) => {
            state.record_rejected_request();
            return storage_err_response(err);
        }
    };
    state.record_span_ingest(inserted);
    if decoded.rejected_spans > 0 {
        tracing::warn!(
            event = "otlp_ingest_partial_success",
            inserted = inserted,
            rejected_spans = decoded.rejected_spans,
            reason = decoded.error_message.as_deref().unwrap_or("invalid span"),
            "Stored valid OTLP spans while skipping malformed spans"
        );
    }

    let response_bytes = encode_otlp_response(
        decoded.format,
        decoded.rejected_spans,
        decoded.error_message.as_deref(),
    );
    let mut response = (StatusCode::OK, Bytes::from(response_bytes)).into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(decoded.format.response_content_type()),
    );
    response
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
            ..RecentEventsFilter::default()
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

// ---------------------------------------------------------------------------
// Phase 3 Telemetry Analytics, Scopes, Doctor & Scoped Agent Query APIs (C05, C07, C94-C100)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum TelemetryRouteAudience {
    Admin,
    User,
    System,
    Person,
}

#[derive(Clone, Copy)]
enum TelemetryQueryKind {
    Summary,
    Usage,
    Turns,
    Actions,
    Timeline,
    Observations,
    Traces,
}

fn analytics_err_response(err: AnalyticsError) -> Response {
    match err {
        AnalyticsError::BadRequest(msg) => (StatusCode::BAD_REQUEST, msg).into_response(),
        AnalyticsError::NotFound(msg) => (StatusCode::NOT_FOUND, msg).into_response(),
        AnalyticsError::Storage(storage_err) => storage_err_response(storage_err),
    }
}

fn reject_nul_in_str(field: &str, value: &str) -> Result<(), Response> {
    if value.contains('\0') {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("{field} must not contain NUL bytes."),
        )
            .into_response());
    }
    Ok(())
}

fn reject_nul_in_params(params: &HashMap<String, String>) -> Result<(), Response> {
    for (k, v) in params {
        reject_nul_in_str(k, k)?;
        reject_nul_in_str(k, v)?;
    }
    Ok(())
}

fn reject_nul_in_json(field: &str, value: &Value) -> Result<(), Response> {
    match value {
        Value::String(s) => reject_nul_in_str(field, s),
        Value::Array(items) => {
            for item in items {
                reject_nul_in_json(field, item)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                reject_nul_in_str(field, k)?;
                reject_nul_in_json(k, v)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn parse_bool_param(params: &HashMap<String, String>, key: &str) -> bool {
    params
        .get(key)
        .map(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn telemetry_req_from_params(
    state: &AppState,
    params: &HashMap<String, String>,
    allow_custom_team: bool,
    allow_conversation: bool,
) -> Result<AnalyticsRequest, Response> {
    reject_nul_in_params(params)?;
    let get = |k: &str| {
        params
            .get(k)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    let through_sequence = match get("through_sequence") {
        Some(raw) => match raw.parse::<i64>() {
            Ok(v) if v >= 0 => Some(v),
            _ => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "through_sequence must be a non-negative integer.",
                )
                    .into_response());
            }
        },
        None => None,
    };
    let limit = match get("limit") {
        Some(raw) => match raw.parse::<usize>() {
            Ok(v) if v >= 1 => Some(v),
            _ => {
                return Err(
                    (StatusCode::BAD_REQUEST, "limit must be a positive integer.").into_response(),
                );
            }
        },
        None => None,
    };
    let manifest_team = {
        let t = state.config.manifest.team_id.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    };
    // C96: Non-admin audiences (User, System, Person) are strictly pinned to this collector's team.
    let team_id = if allow_custom_team {
        get("team_id").or(manifest_team)
    } else {
        if let Some(requested_team) = get("team_id")
            && manifest_team.as_deref() != Some(requested_team.as_str())
        {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("team_id '{requested_team}' does not match this collector's team."),
            )
                .into_response());
        }
        manifest_team
    };
    Ok(AnalyticsRequest {
        team_id,
        since: get("since"),
        until: get("until"),
        scope_id: get("scope_id"),
        through_sequence,
        task_id: get("task_id"),
        top_level_task_id: get("top_level_task_id"),
        conversation_id: if allow_conversation {
            get("conversation_id")
        } else {
            None
        },
        agent_id: get("agent_id"),
        named_agent_type: get("named_agent_type"),
        provider: get("provider"),
        model_id: get("model_id"),
        tool_name: get("tool_name"),
        action_id: get("action_id"),
        trace_id: get("trace_id"),
        group_by: get("group_by"),
        limit,
        live_retention_cutoff: latest_live_retention_cutoff(Some(&state.config), None),
    })
}

fn reject_disallowed_system_params(params: &HashMap<String, String>) -> Result<(), Response> {
    // C95 & C96: System-agent routes serve team-wide aggregate metadata only; block person,
    // debug, cross-team, and row-identifying filters explicitly.
    for forbidden in [
        "owner",
        "owner_canonical_user_id",
        "conversation_id",
        "session_key",
        "include_debug",
        "include_previews",
        "team_id",
        "task_id",
        "top_level_task_id",
        "trace_id",
        "action_id",
        "agent_id",
    ] {
        if params.contains_key(forbidden) {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "Parameter '{forbidden}' is not permitted on system-agent telemetry endpoints."
                ),
            )
                .into_response());
        }
    }
    Ok(())
}

fn require_person_owner(params: &HashMap<String, String>) -> Result<String, Response> {
    reject_nul_in_params(params)?;
    let owner = params
        .get("owner")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    owner.ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            "Missing required 'owner' parameter for person-scoped telemetry query.",
        )
            .into_response()
    })
}

fn admin_audience_from_params(state: &AppState, params: &HashMap<String, String>) -> AudienceView {
    let include_debug =
        state.config.manifest.debug_preview_enabled && parse_bool_param(params, "include_debug");
    AudienceView::Admin { include_debug }
}

fn prepare_telemetry_query(
    state: &AppState,
    params: &HashMap<String, String>,
    route_audience: TelemetryRouteAudience,
) -> Result<(AudienceView, AnalyticsRequest), Response> {
    reject_nul_in_params(params)?;
    let audience = match route_audience {
        TelemetryRouteAudience::Admin => admin_audience_from_params(state, params),
        TelemetryRouteAudience::User => AudienceView::User,
        TelemetryRouteAudience::System => {
            reject_disallowed_system_params(params)?;
            AudienceView::System
        }
        TelemetryRouteAudience::Person => AudienceView::Person {
            owner: require_person_owner(params)?,
        },
    };
    let allow_custom_team = matches!(route_audience, TelemetryRouteAudience::Admin);
    let allow_conversation = matches!(
        route_audience,
        TelemetryRouteAudience::Admin | TelemetryRouteAudience::Person
    );
    let req = telemetry_req_from_params(state, params, allow_custom_team, allow_conversation)?;
    Ok((audience, req))
}

async fn dispatch_telemetry_query(
    state: Arc<AppState>,
    params: HashMap<String, String>,
    route_audience: TelemetryRouteAudience,
    kind: TelemetryQueryKind,
) -> Response {
    let (audience, req) = match prepare_telemetry_query(&state, &params, route_audience) {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };
    match kind {
        TelemetryQueryKind::Summary => match query_summary(&state.store, &audience, &req).await {
            Ok(report) => (StatusCode::OK, Json(report)).into_response(),
            Err(err) => analytics_err_response(err),
        },
        TelemetryQueryKind::Usage => match query_usage(&state.store, &audience, &req).await {
            Ok(report) => (StatusCode::OK, Json(report)).into_response(),
            Err(err) => analytics_err_response(err),
        },
        TelemetryQueryKind::Turns => match query_turns(&state.store, &audience, &req).await {
            Ok(report) => (StatusCode::OK, Json(report)).into_response(),
            Err(err) => analytics_err_response(err),
        },
        TelemetryQueryKind::Actions => match query_actions(&state.store, &audience, &req).await {
            Ok(report) => (StatusCode::OK, Json(report)).into_response(),
            Err(err) => analytics_err_response(err),
        },
        TelemetryQueryKind::Timeline => match query_timeline(&state.store, &audience, &req).await {
            Ok(report) => (StatusCode::OK, Json(report)).into_response(),
            Err(err) => analytics_err_response(err),
        },
        TelemetryQueryKind::Observations => {
            match query_observations(&state.store, &audience, &req).await {
                Ok(report) => (StatusCode::OK, Json(report)).into_response(),
                Err(err) => analytics_err_response(err),
            }
        }
        TelemetryQueryKind::Traces => match query_traces(&state.store, &audience, &req).await {
            Ok(report) => (StatusCode::OK, Json(report)).into_response(),
            Err(err) => analytics_err_response(err),
        },
    }
}

async fn run_trace_detail_query(
    state: Arc<AppState>,
    trace_id: String,
    params: HashMap<String, String>,
    route_audience: TelemetryRouteAudience,
) -> Response {
    if let Err(resp) = reject_nul_in_str("trace_id", &trace_id) {
        return resp;
    }
    let (audience, req) = match prepare_telemetry_query(&state, &params, route_audience) {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };
    match query_trace_detail(
        &state.store,
        &audience,
        &trace_id,
        req.team_id,
        req.through_sequence,
    )
    .await
    {
        Ok(Some(detail)) => (StatusCode::OK, Json(detail)).into_response(),
        Ok(None) => (StatusCode::NOT_FOUND, "Trace not found.").into_response(),
        Err(err) => analytics_err_response(err),
    }
}

fn telemetry_route(
    audience: TelemetryRouteAudience,
    kind: TelemetryQueryKind,
) -> axum::routing::MethodRouter<Arc<AppState>> {
    get(
        move |State(state): State<Arc<AppState>>, Query(params): Query<HashMap<String, String>>| async move {
            dispatch_telemetry_query(state, params, audience, kind).await
        },
    )
}

fn trace_detail_route(
    audience: TelemetryRouteAudience,
) -> axum::routing::MethodRouter<Arc<AppState>> {
    get(
        move |State(state): State<Arc<AppState>>,
              AxumPath(trace_id): AxumPath<String>,
              Query(params): Query<HashMap<String, String>>| async move {
            run_trace_detail_query(state, trace_id, params, audience).await
        },
    )
}

// --- Admin Scopes & Doctor Endpoints ---

async fn handle_admin_telemetry_scopes_list(
    State(state): State<Arc<AppState>>,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    if let Err(resp) = reject_nul_in_params(&params) {
        return resp;
    }
    let team_id = params
        .get("team_id")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let t = state.config.manifest.team_id.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        });
    match state.store.list_scopes(team_id).await {
        Ok(scopes) => (StatusCode::OK, Json(json!({ "scopes": scopes }))).into_response(),
        Err(err) => storage_err_response(err),
    }
}

#[derive(Debug, serde::Deserialize)]
struct CreateScopePayload {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    created_by: Option<String>,
    #[serde(default)]
    team_id: Option<String>,
    #[serde(default)]
    through_sequence: Option<i64>,
    #[serde(default)]
    filters: Option<Value>,
}

async fn handle_admin_telemetry_scopes_create(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<CreateScopePayload>,
) -> Response {
    if let Err(resp) = reject_nul_in_str("name", &payload.name) {
        return resp;
    }
    if let Some(ref desc) = payload.description
        && let Err(resp) = reject_nul_in_str("description", desc)
    {
        return resp;
    }
    if let Some(ref created_by) = payload.created_by
        && let Err(resp) = reject_nul_in_str("created_by", created_by)
    {
        return resp;
    }
    if let Some(ref tid) = payload.team_id
        && let Err(resp) = reject_nul_in_str("team_id", tid)
    {
        return resp;
    }
    if let Some(ref filters_val) = payload.filters {
        if let Err(resp) = reject_nul_in_json("filters", filters_val) {
            return resp;
        }
        if !filters_val.is_null() && !filters_val.is_object() {
            return (StatusCode::BAD_REQUEST, "filters must be a JSON object.").into_response();
        }
    }

    let name = payload.name.trim().to_string();
    if name.is_empty() || name.len() > 160 {
        return (
            StatusCode::BAD_REQUEST,
            "Scope name must be between 1 and 160 characters.",
        )
            .into_response();
    }
    let current_seq = match state.store.current_max_seq().await {
        Ok(s) => s,
        Err(err) => return storage_err_response(err),
    };
    let through_sequence = match payload.through_sequence {
        Some(seq) if seq < 0 => {
            return (
                StatusCode::BAD_REQUEST,
                "through_sequence must be non-negative.",
            )
                .into_response();
        }
        Some(seq) => seq.min(current_seq),
        None => current_seq,
    };
    let team_id = payload
        .team_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let t = state.config.manifest.team_id.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        });

    let mut filters_map = payload
        .filters
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    filters_map.remove(SCOPE_LOWER_BOUNDS_KEY);

    let mut parsed_since: Option<String> = None;
    if let Some(val) = filters_map.get("since").cloned() {
        if let Some(raw) = val.as_str() {
            if !raw.trim().is_empty() {
                match parse_time_bound(raw, false) {
                    Ok(norm) => {
                        filters_map.insert("since".into(), Value::String(norm.clone()));
                        parsed_since = Some(norm);
                    }
                    Err(err) => return analytics_err_response(err),
                }
            }
        } else if !val.is_null() {
            return (StatusCode::BAD_REQUEST, "filters.since must be a string.").into_response();
        }
    }
    let mut parsed_until: Option<String> = None;
    if let Some(val) = filters_map.get("until").cloned() {
        if let Some(raw) = val.as_str() {
            if !raw.trim().is_empty() {
                match parse_time_bound(raw, true) {
                    Ok(norm) => {
                        filters_map.insert("until".into(), Value::String(norm.clone()));
                        parsed_until = Some(norm);
                    }
                    Err(err) => return analytics_err_response(err),
                }
            }
        } else if !val.is_null() {
            return (StatusCode::BAD_REQUEST, "filters.until must be a string.").into_response();
        }
    }
    if let (Some(s), Some(u)) = (&parsed_since, &parsed_until)
        && s > u
    {
        return (
            StatusCode::BAD_REQUEST,
            "'since' timestamp must not be later than 'until' timestamp.",
        )
            .into_response();
    }

    // C97 & C101: Capture per-table oldest timestamps (>= scope's `since`, if set) at scope
    // creation so pruning pre-since rows never triggers retention_aged_out.
    let lower_bounds =
        match capture_scope_lower_bounds(&state.store, team_id.as_deref(), parsed_since.as_deref())
            .await
        {
            Ok(bounds) => bounds,
            Err(err) => return storage_err_response(err),
        };
    filters_map.insert(SCOPE_LOWER_BOUNDS_KEY.into(), Value::Object(lower_bounds));

    let scope = TelemetryScope {
        scope_id: format!("scope_{}", uuid::Uuid::new_v4().simple()),
        name,
        description: payload
            .description
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        created_at: format_utc_iso(Utc::now()),
        created_by: payload
            .created_by
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        team_id,
        through_sequence,
        filters: Value::Object(filters_map),
    };
    match state.store.create_scope(scope).await {
        Ok(created) => (StatusCode::CREATED, Json(created)).into_response(),
        Err(err) => storage_err_response(err),
    }
}

async fn handle_admin_telemetry_scope_get(
    State(state): State<Arc<AppState>>,
    AxumPath(scope_id): AxumPath<String>,
) -> Response {
    if let Err(resp) = reject_nul_in_str("scope_id", &scope_id) {
        return resp;
    }
    match state.store.get_scope(scope_id).await {
        Ok(Some(scope)) => (StatusCode::OK, Json(scope)).into_response(),
        Ok(None) => (StatusCode::NOT_FOUND, "Telemetry scope not found.").into_response(),
        Err(err) => storage_err_response(err),
    }
}

async fn handle_admin_telemetry_doctor(State(state): State<Arc<AppState>>) -> Response {
    // C99: HTTP doctor uses bounded PRAGMA quick_check(1) on SQLite and reltuples estimates on
    // PostgreSQL so refreshes never tie up reader pools or exceed statement timeouts.
    match run_doctor(
        &state.store,
        Some(&state.config),
        None,
        DoctorOptions::http_fast(),
    )
    .await
    {
        Ok(report) => (StatusCode::OK, Json(report)).into_response(),
        Err(err) => storage_err_response(err),
    }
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
        test_state_with_flags(batch_max_events, false, true).await
    }

    async fn test_state_with_flags(
        batch_max_events: usize,
        debug_preview_enabled: bool,
        otlp_ingest_enabled: bool,
    ) -> (tempfile::TempDir, Arc<AppState>) {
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
                debug_preview_enabled,
                debug_preview_max_chars: 4096,
                otlp_ingest_enabled,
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

    #[tokio::test]
    async fn turns_and_actions_batch_ingest_enforce_auth_caps_redaction_and_no_sse_refresh() {
        let (dir, state) = test_state_with_flags(2, false, true).await;
        let db_path = dir.path().join("collector.db");
        let mut sse_rx = state.broadcaster.subscribe_user();
        let app = build_router(Arc::clone(&state));

        // 1. Auth isolation: user/admin tokens rejected on /api/telemetry/*
        for (path, token) in [
            ("/api/telemetry/turns/batch", "user-token"),
            ("/api/telemetry/turns/batch", "admin-token"),
            ("/api/telemetry/actions/batch", "user-token"),
            ("/api/telemetry/actions/batch", "admin-token"),
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("authorization", format!("Bearer {token}"))
                        .header("content-type", "application/json")
                        .body(Body::from("{}"))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        }

        // 2. Oversized batch (> batch_max_events=2) returns 413
        let oversized_turns = json!({
            "turns": [
                {"turn_id": "t1", "created_at": "2026-04-22T12:00:00Z"},
                {"turn_id": "t2", "created_at": "2026-04-22T12:00:01Z"},
                {"turn_id": "t3", "created_at": "2026-04-22T12:00:02Z"}
            ]
        });
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/telemetry/turns/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(oversized_turns.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // 3. Valid turn batch persists with redaction + idempotency
        let turn_batch = json!({
            "turns": [{
                "turn_id": "turn-http-1",
                "created_at": "2026-04-22T12:00:00Z",
                "team_id": "team_test",
                "owner_canonical_user_id": "alice",
                "visibility_scope": "person",
                "provider": "anthropic",
                "model_id": "claude-sonnet-4",
                "usage_status": "observed",
                "input_tokens": 500,
                "output_tokens": 120,
                "total_tokens": 620,
                "latency_ms": 950,
                "failover_reason": "rate limit with Bearer sk-secret-12345678901234567890"
            }]
        });
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/telemetry/turns/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(turn_batch.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        assert_eq!(
            read_body_json(resp).await,
            json!({"accepted": 1, "inserted": 1, "rejected": []})
        );

        // Duplicate delivery is idempotent (inserted == 0)
        let dup = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/telemetry/turns/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(turn_batch.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dup.status(), StatusCode::ACCEPTED);
        assert_eq!(
            read_body_json(dup).await,
            json!({"accepted": 1, "inserted": 0, "rejected": []})
        );

        // 3b. C80: Partial success on turn batch — one invalid float latency_ms does not drop valid turns!
        let partial_turns = json!({
            "turns": [
                {"turn_id": "turn-good-after-bad", "created_at": "2026-04-22T12:00:02Z", "latency_ms": 120},
                {"turn_id": "turn-bad-float", "created_at": "2026-04-22T12:00:03Z", "latency_ms": 1.5}
            ]
        });
        let partial_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/telemetry/turns/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(partial_turns.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(partial_resp.status(), StatusCode::ACCEPTED);
        let partial_body = read_body_json(partial_resp).await;
        assert_eq!(partial_body["accepted"], json!(1));
        assert_eq!(partial_body["inserted"], json!(1));
        assert_eq!(partial_body["rejected"].as_array().unwrap().len(), 1);
        assert_eq!(partial_body["rejected"][0]["index"], json!(1));

        // 4. Action batch enforces debug_preview_enabled=false and secret redaction
        let action_batch = json!({
            "actions": [{
                "action_id": "call_step_1",
                "created_at": "2026-04-22T12:00:05Z",
                "team_id": "team_test",
                "owner_canonical_user_id": "alice",
                "visibility_scope": "person",
                "tool_name": "http_fetch",
                "phase": "completed",
                "attempt_number": 1,
                "redacted_input_preview": "GET /secret Bearer sk-live-secret-12345678901234567890",
                "debug_input_preview": "SHOULD_BE_STRIPPED_WHEN_DISABLED",
                "debug_output_preview": "SHOULD_ALSO_BE_STRIPPED"
            }]
        });
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/telemetry/actions/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(action_batch.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        assert_eq!(
            read_body_json(resp).await,
            json!({"accepted": 1, "inserted": 1, "rejected": []})
        );

        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let (in_prev, dbg_in, dbg_out, redacted): (
            Option<String>,
            Option<String>,
            Option<String>,
            i64,
        ) = conn
            .query_row(
                "SELECT redacted_input_preview, debug_input_preview, debug_output_preview, redaction_applied \
                 FROM telemetry_actions WHERE action_id = 'call_step_1'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .unwrap();
        assert!(
            !in_prev
                .as_deref()
                .unwrap_or_default()
                .contains("sk-live-secret")
        );
        assert!(
            in_prev
                .as_deref()
                .unwrap_or_default()
                .contains("[REDACTED]")
        );
        assert!(dbg_in.is_none());
        assert!(dbg_out.is_none());
        assert_eq!(redacted, 1);

        let (turn_reason, turn_seq): (Option<String>, i64) = conn
            .query_row(
                "SELECT failover_reason, ingest_seq FROM telemetry_turns WHERE turn_id = 'turn-http-1'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert!(
            !turn_reason
                .as_deref()
                .unwrap_or_default()
                .contains("sk-secret-")
        );
        assert!(turn_seq >= 1);

        // 4b. With debug_preview_enabled = true, debug previews are retained AND secret-redacted.
        let (dbg_dir, dbg_state) = test_state_with_flags(10, true, true).await;
        let dbg_app = build_router(Arc::clone(&dbg_state));
        let dbg_resp = dbg_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/telemetry/actions/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "actions": [{
                                "action_id": "call_dbg_1",
                                "created_at": "2026-04-22T12:00:06Z",
                                "team_id": "team_test",
                                "owner_canonical_user_id": "alice",
                                "visibility_scope": "person",
                                "tool_name": "http_fetch",
                                "phase": "completed",
                                "attempt_number": 1,
                                "debug_input_preview": "debug payload Bearer sk-dbg-secret-12345678901234567890"
                            }]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dbg_resp.status(), StatusCode::ACCEPTED);
        let dbg_conn = rusqlite::Connection::open(dbg_dir.path().join("collector.db")).unwrap();
        let stored_dbg: Option<String> = dbg_conn
            .query_row(
                "SELECT debug_input_preview FROM telemetry_actions WHERE action_id = 'call_dbg_1'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(
            stored_dbg
                .as_deref()
                .unwrap_or_default()
                .contains("debug payload")
        );
        assert!(
            !stored_dbg
                .as_deref()
                .unwrap_or_default()
                .contains("sk-dbg-secret")
        );
        assert!(
            stored_dbg
                .as_deref()
                .unwrap_or_default()
                .contains("[REDACTED]")
        );

        // 5. Neither turn nor action ingests trigger live SSE refresh broadcasts (C12).
        assert!(
            sse_rx.try_recv().is_err(),
            "turn/action batch ingests must not broadcast live SSE refresh frames"
        );

        // 6. Health reports additive ingested_turns/ingested_actions counters without skewing ingested_events
        let health = read_body_json(
            app.oneshot(
                Request::builder()
                    .uri("/api/admin/health")
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
        )
        .await;
        assert_eq!(health["collector"]["ingested_events"], json!(0));
        assert_eq!(health["collector"]["ingested_turns"], json!(2));
        assert_eq!(health["collector"]["ingested_actions"], json!(1));
        // The oversized batch above (413) must be recorded in rejected_requests (C79).
        assert_eq!(health["collector"]["rejected_requests"], json!(1));
    }

    #[tokio::test]
    async fn otlp_v1_traces_ingests_protobuf_gzip_and_json_with_trace_owner_propagation_and_redaction()
     {
        use crate::models::VisibilityScope;
        use crate::otlp::MAX_OTLP_DECOMPRESSED_BYTES;
        use crate::otlp::test_proto::*;
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write;

        let (_dir, state) = test_state_with_flags(50, false, true).await;
        let mut sse_rx = state.broadcaster.subscribe_admin();
        let app = build_router(Arc::clone(&state));

        // 1. Auth required (ingest token only)
        let unauth = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // 2. Protobuf + gzip realistic Strands trace: parent UA wrapper span + child Strands LLM span
        let trace_hex = "feedfacecafebeef0123456789abcdef";
        let parent_hex = "1111111111111111";
        let child_hex = "2222222222222222";
        let start_ns: u64 = 1_776_859_200_000_000_000;

        let mut parent_span = Vec::new();
        push_bytes_field(&mut parent_span, 1, &hex::decode(trace_hex).unwrap());
        push_bytes_field(&mut parent_span, 2, &hex::decode(parent_hex).unwrap());
        push_str_field(&mut parent_span, 5, "ua.agent.turn");
        push_fixed64_field(&mut parent_span, 7, start_ns);
        push_fixed64_field(&mut parent_span, 8, start_ns + 500_000_000);
        for kv in [
            encode_kv_str("ua.team_id", "team_test"),
            encode_kv_str("ua.owner_canonical_user_id", "alice"),
            encode_kv_str("ua.visibility_scope", "person"),
            encode_kv_str("ua.task_id", "task-otlp-1"),
        ] {
            push_bytes_field(&mut parent_span, 9, &kv);
        }

        // Child Strands LLM span has NO ua.owner/visibility attrs, only Strands prompt/completion + tokens
        let mut child_span = Vec::new();
        push_bytes_field(&mut child_span, 1, &hex::decode(trace_hex).unwrap());
        push_bytes_field(&mut child_span, 2, &hex::decode(child_hex).unwrap());
        push_bytes_field(&mut child_span, 4, &hex::decode(parent_hex).unwrap());
        push_str_field(&mut child_span, 5, "chat claude-sonnet-4");
        push_fixed64_field(&mut child_span, 7, start_ns + 10_000_000);
        push_fixed64_field(&mut child_span, 8, start_ns + 400_000_000);
        for kv in [
            encode_kv_str("gen_ai.system", "anthropic"),
            encode_kv_int("gen_ai.usage.input_tokens", 900),
            encode_kv_int("gen_ai.usage.output_tokens", 210),
            encode_kv_str("gen_ai.prompt", "SECRET USER MESSAGE"),
            encode_kv_str("gen_ai.completion", "SECRET ASSISTANT REPLY"),
        ] {
            push_bytes_field(&mut child_span, 9, &kv);
        }
        push_bytes_field(
            &mut child_span,
            11,
            &encode_event(
                "gen_ai.user.message",
                start_ns + 15_000_000,
                &[encode_kv_str("content", "SECRET EVENT BODY")],
            ),
        );

        let mut scope_spans = Vec::new();
        push_bytes_field(&mut scope_spans, 2, &child_span);
        push_bytes_field(&mut scope_spans, 2, &parent_span);

        let mut resource = Vec::new();
        push_bytes_field(
            &mut resource,
            1,
            &encode_kv_str("service.name", "ua-manager"),
        );

        let mut resource_spans = Vec::new();
        push_bytes_field(&mut resource_spans, 1, &resource);
        push_bytes_field(&mut resource_spans, 2, &scope_spans);

        let mut req_pb = Vec::new();
        push_bytes_field(&mut req_pb, 1, &resource_spans);

        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&req_pb).unwrap();
        let compressed = gz.finish().unwrap();

        let pb_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/x-protobuf")
                    .header("content-encoding", "gzip")
                    .body(Body::from(compressed))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pb_resp.status(), StatusCode::OK);
        assert_eq!(
            pb_resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/x-protobuf"
        );
        assert!(read_body_string(pb_resp).await.is_empty());

        let spans = state
            .store
            .list_spans_for_trace(trace_hex.to_string())
            .await
            .unwrap();
        assert_eq!(spans.len(), 2);
        // Both parent and child must inherit alice / person via trace_id propagation!
        for sp in &spans {
            assert_eq!(sp.visibility_scope, VisibilityScope::Person);
            assert_eq!(sp.owner_canonical_user_id.as_deref(), Some("alice"));
            assert_eq!(sp.team_id.as_deref(), Some("team_test"));
            let dumped = serde_json::to_string(sp).unwrap();
            assert!(!dumped.contains("SECRET USER MESSAGE"));
            assert!(!dumped.contains("SECRET ASSISTANT REPLY"));
            assert!(!dumped.contains("SECRET EVENT BODY"));
        }

        // 3. JSON OTLP request returns 200 `{}` with application/json
        let json_payload = json!({
            "resourceSpans": [{
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "ua-worker"}}]},
                "scopeSpans": [{
                    "spans": [{
                        "traceId": "00112233445566778899aabbccddeeff",
                        "spanId": "abcdef0123456789",
                        "name": "worker.step",
                        "startTimeUnixNano": "1776859200000000000",
                        "endTimeUnixNano": "1776859200050000000"
                    }]
                }]
            }]
        });
        let json_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(json_payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(json_resp.status(), StatusCode::OK);
        assert_eq!(read_body_json(json_resp).await, json!({}));

        // 3b. Cross-request retroactive owner stamping: child arrives first (private_unowned),
        // then parent arrives in a second OTLP export and promotes both spans to alice/person.
        let retro_trace = "1234567890abcdef1234567890abcdef";
        let retro_child = json!({
            "resourceSpans": [{"scopeSpans": [{"spans": [{
                "traceId": retro_trace,
                "spanId": "aaaa000000000001",
                "parentSpanId": "bbbb000000000001",
                "name": "chat child",
                "startTimeUnixNano": "1776859200010000000",
                "endTimeUnixNano": "1776859200020000000"
            }]}]}]
        });
        let r1 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(retro_child.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        let before = state
            .store
            .list_spans_for_trace(retro_trace.to_string())
            .await
            .unwrap();
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].visibility_scope, VisibilityScope::PrivateUnowned);

        let retro_parent = json!({
            "resourceSpans": [{"scopeSpans": [{"spans": [{
                "traceId": retro_trace,
                "spanId": "bbbb000000000001",
                "name": "ua.agent.turn",
                "startTimeUnixNano": "1776859200000000000",
                "endTimeUnixNano": "1776859200030000000",
                "attributes": [
                    {"key": "ua.team_id", "value": {"stringValue": "team_test"}},
                    {"key": "ua.owner_canonical_user_id", "value": {"stringValue": "alice"}},
                    {"key": "ua.visibility_scope", "value": {"stringValue": "person"}}
                ]
            }]}]}]
        });
        let r2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(retro_parent.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
        let after = state
            .store
            .list_spans_for_trace(retro_trace.to_string())
            .await
            .unwrap();
        assert_eq!(after.len(), 2);
        for sp in &after {
            assert_eq!(sp.visibility_scope, VisibilityScope::Person);
            assert_eq!(sp.owner_canonical_user_id.as_deref(), Some("alice"));
        }

        // 4. Gzip bomb (> 4 MiB decompressed) returns 413
        let mut bomb_gz = GzEncoder::new(Vec::new(), Compression::best());
        bomb_gz
            .write_all(&vec![b'Z'; MAX_OTLP_DECOMPRESSED_BYTES + 2048])
            .unwrap();
        let bomb_bytes = bomb_gz.finish().unwrap();
        let bomb_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .header("content-encoding", "gzip")
                    .body(Body::from(bomb_bytes))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bomb_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

        // 5. Unsupported Content-Type returns 415
        let bad_ct = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "text/plain")
                    .body(Body::from("hello"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // 6. No live SSE refresh frame emitted by OTLP ingest
        assert!(sse_rx.try_recv().is_err());

        // 6b. C80: OTLP JSON partial success stores valid spans and returns partialSuccess body
        let partial_otlp = json!({
            "resourceSpans": [{"scopeSpans": [{"spans": [
                {
                    "traceId": "abcdef0123456789abcdef0123456789",
                    "spanId": "1111000011110000",
                    "name": ""
                },
                {
                    "traceId": "00000000000000000000000000000000",
                    "spanId": "2222000022220000",
                    "name": "bad"
                }
            ]}]}]
        });
        let ps_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(partial_otlp.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ps_resp.status(), StatusCode::OK);
        let ps_json = read_body_json(ps_resp).await;
        assert_eq!(ps_json["partialSuccess"]["rejectedSpans"], json!("1"));
        let saved_ps = state
            .store
            .list_spans_for_trace("abcdef0123456789abcdef0123456789".to_string())
            .await
            .unwrap();
        assert_eq!(saved_ps.len(), 1);
        assert_eq!(saved_ps[0].name, "unknown");

        // 6c. C79: Oversized raw body (> 1 MiB) and 413/415 rejections increment rejected_requests
        let over_1mb = vec![b'x'; ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES + 128];
        let over_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(over_1mb))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(over_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let health_after = read_body_json(
            app.clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/admin/health")
                        .header("authorization", "Bearer admin-token")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap(),
        )
        .await;
        // gzip bomb (413) + bad content-type (415) + >1MiB body (413) = 3 rejected requests
        assert_eq!(health_after["collector"]["rejected_requests"], json!(3));

        // 7. Disabled otlp_ingest_enabled refuses authenticated requests with 403 and unauthenticated with 401
        let (_dis_dir, disabled_state) = test_state_with_flags(50, false, false).await;
        let disabled_app = build_router(disabled_state);
        let disabled_unauth = disabled_app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(disabled_unauth.status(), StatusCode::UNAUTHORIZED);
        let disabled_auth = disabled_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(disabled_auth.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn http_returns_503_when_sqlite_write_lock_exceeds_busy_timeout() {
        // C78: An external SQLite writer holding BEGIN IMMEDIATE longer than busy_timeout must
        // yield HTTP 503 Service Unavailable (retryable by OTel exporters), never HTTP 500.
        let (dir, state) = test_state_with_flags(50, false, true).await;
        let db_path = dir.path().join("collector.db");
        state
            .store
            .set_sqlite_busy_timeout_for_test(Duration::from_millis(100))
            .await
            .unwrap();
        let app = build_router(Arc::clone(&state));

        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch("BEGIN IMMEDIATE;").unwrap();
            locked_tx.send(()).unwrap();
            let _ = release_rx.recv();
            conn.execute_batch("ROLLBACK;").unwrap();
        });
        locked_rx.recv().unwrap();

        let otlp_payload = json!({
            "resourceSpans": [{"scopeSpans": [{"spans": [{
                "traceId": "0123456789abcdef0123456789abcdef",
                "spanId": "1122334455667788",
                "name": "busy-test"
            }]}]}]
        });
        let otlp_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/traces")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(otlp_payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let ev_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/activity/events")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_string(&mk_event(
                            "evt-503-test",
                            TaskActivityType::ToolPhase,
                            TaskActivityStage::Running,
                            "Busy test",
                            "2026-04-22T12:00:00Z",
                            1,
                        ))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        let _ = release_tx.send(());
        holder.join().unwrap();

        assert_eq!(otlp_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(ev_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn cp7_http_telemetry_apis_enforce_visibility_matrix_scopes_and_doctor() {
        let (_dir, base_state) = test_state_with_flags(25, true, true).await;
        let mut cfg = base_state.config.clone();
        cfg.agent_query_token = Some("agent-query-secret".into());
        let store = base_state.store.clone();
        let state = Arc::new(AppState::new(cfg, store.clone()));
        let app = build_router(Arc::clone(&state));

        let now = Utc::now();
        let ts = format_utc_iso(now - ChronoDuration::minutes(2));

        // Seed Alice (person), Bob (person), Team (team), PrivateUnowned (private_unowned), and THINKING event
        let mk_turn = |id: &str, vis: &str, owner: Option<&str>, reason: Option<&str>, tr: &str| {
            json!({
                "turn_id": id,
                "created_at": ts,
                "team_id": "team_test",
                "owner_canonical_user_id": owner,
                "visibility_scope": vis,
                "conversation_id": format!("conv_{id}"),
                "top_level_task_id": format!("root_{id}"),
                "task_id": format!("task_{id}"),
                "agent_id": "worker_1",
                "agent_name": "Worker-1",
                "named_agent_type": "ResearchAgent",
                "provider": "anthropic",
                "model_id": "claude-sonnet-4",
                "usage_status": "observed",
                "input_tokens": 200,
                "output_tokens": 50,
                "total_tokens": 250,
                "latency_ms": 300,
                "first_token_ms": 80,
                "cycle_count": 1,
                "tool_call_count": 1,
                "failover_occurred": reason.is_some(),
                "failover_from_model": reason.map(|_| "anthropic/claude-sonnet-4"),
                "failover_to_model": reason.map(|_| "openai/gpt-5"),
                "failover_reason": reason,
                "outcome": "completed",
                "trace_id": tr,
                "metadata": {"secret_meta": format!("meta_{id}")}
            })
        };
        let turns_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/telemetry/turns/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "turns": [
                                mk_turn("t_alice", "person", Some("alice"), Some("alice failover detail"), "trace_alice_00000000000000000001"),
                                mk_turn("t_bob", "person", Some("bob"), Some("bob secret failover"), "trace_bob_0000000000000000000002"),
                                mk_turn("t_team", "team", None, Some("team failover detail"), "trace_team_000000000000000000003"),
                                mk_turn("t_priv", "private_unowned", None, Some("unverified secret"), "trace_priv_000000000000000000004")
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(turns_resp.status(), StatusCode::ACCEPTED);

        let mk_act = |id: &str,
                      vis: &str,
                      owner: Option<&str>,
                      phase: &str,
                      preview: &str,
                      dbg: &str,
                      denial: Option<&str>| {
            json!({
                "action_id": id,
                "input_fingerprint": format!("fp_{id}"),
                "created_at": ts,
                "team_id": "team_test",
                "owner_canonical_user_id": owner,
                "visibility_scope": vis,
                "conversation_id": format!("conv_{id}"),
                "top_level_task_id": format!("root_{id}"),
                "task_id": format!("task_{id}"),
                "agent_id": "worker_1",
                "agent_name": "Worker-1",
                "named_agent_type": "ResearchAgent",
                "tool_name": "web_search",
                "catalog_tool_id": "fn:web",
                "operation_name": "search",
                "phase": phase,
                "status": phase,
                "duration_ms": 150,
                "denial_reason": denial,
                "attempt_number": 1,
                "redacted_input_preview": preview,
                "debug_input_preview": dbg,
                "input_bytes": 42,
                "redaction_applied": false,
                "metadata": {"m": preview}
            })
        };
        let actions_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/telemetry/actions/batch")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "actions": [
                                mk_act("act_alice", "person", Some("alice"), "completed", "alice preview", "alice debug 4kb", None),
                                mk_act("act_bob", "person", Some("bob"), "denied", "bob secret preview", "bob debug 4kb", Some("bob denial secret")),
                                mk_act("act_team", "team", None, "denied", "team preview", "team debug 4kb", Some("team denial note")),
                                mk_act("act_priv", "private_unowned", None, "completed", "unverified secret preview", "priv debug 4kb", None)
                            ]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(actions_resp.status(), StatusCode::ACCEPTED);

        // Seed spans for alice, bob, team, and private_unowned
        let mk_span = |tr: &str,
                       sp: &str,
                       vis: crate::models::VisibilityScope,
                       owner: Option<&str>,
                       msg: &str| {
            crate::models::TelemetrySpan {
                span_row_id: format!("{tr}:{sp}"),
                ingest_seq: None,
                trace_id: tr.into(),
                span_id: sp.into(),
                parent_span_id: None,
                service_name: Some("ua".into()),
                scope_name: Some("ua.test".into()),
                name: format!("span_{sp}"),
                kind: 1,
                start_time_unix_nano: 1_000_000_000,
                end_time_unix_nano: 1_200_000_000,
                duration_ms: 200,
                status_code: 2,
                status_message: Some(msg.into()),
                created_at: ts.clone(),
                team_id: Some("team_test".into()),
                owner_canonical_user_id: owner.map(ToString::to_string),
                visibility_scope: vis,
                top_level_task_id: Some("root_1".into()),
                task_id: Some("task_1".into()),
                agent_id: Some("worker_1".into()),
                attributes: json!({"gen_ai.system": "anthropic"}),
                events: vec![
                    json!({"name": "exception", "attributes": {"exception.type": "TimeoutError"}}),
                ],
                resource: json!({"service.name": "ua"}),
            }
            .into_checked()
            .unwrap()
        };
        store
            .upsert_spans(vec![
                mk_span(
                    "trace_alice_00000000000000000001",
                    "sp_a",
                    crate::models::VisibilityScope::Person,
                    Some("alice"),
                    "alice span msg",
                ),
                mk_span(
                    "trace_bob_0000000000000000000002",
                    "sp_b",
                    crate::models::VisibilityScope::Person,
                    Some("bob"),
                    "bob secret span msg",
                ),
                mk_span(
                    "trace_team_000000000000000000003",
                    "sp_t",
                    crate::models::VisibilityScope::Team,
                    None,
                    "team span msg",
                ),
                mk_span(
                    "trace_priv_000000000000000000004",
                    "sp_p",
                    crate::models::VisibilityScope::PrivateUnowned,
                    None,
                    "priv secret span msg",
                ),
            ])
            .await
            .unwrap();

        // Seed a THINKING activity event that must NEVER appear in any telemetry timeline!
        let _ = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/activity/events")
                    .header("authorization", "Bearer ingest-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_string(&mk_event(
                            "evt-secret-thinking",
                            TaskActivityType::Thinking,
                            TaskActivityStage::Running,
                            "PRIVATE_THINKING_MUST_NOT_LEAK",
                            &ts,
                            1,
                        ))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();

        // 1. Auth separation: ingest/user/admin tokens rejected on /api/agent/telemetry/*
        for bad_tok in ["ingest-token", "user-token", "admin-token"] {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/agent/telemetry/system/summary")
                        .header("authorization", format!("Bearer {bad_tok}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
        }

        // 2. System agent (/api/agent/telemetry/system/*, C95): row-level actions/traces routes
        // do NOT exist (404); task/agent group_by & entity/team/owner params rejected (400);
        // aggregate endpoints NEVER expose person task_id, top_level_task_id, trace_id, or action_id.
        for removed_route in [
            "/api/agent/telemetry/system/actions",
            "/api/agent/telemetry/system/traces",
        ] {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(removed_route)
                        .header("authorization", "Bearer agent-query-secret")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                r.status(),
                StatusCode::NOT_FOUND,
                "route {removed_route} must be removed"
            );
        }

        for bad_sys_uri in [
            "/api/agent/telemetry/system/summary?owner=alice",
            "/api/agent/telemetry/system/summary?team_id=team_test",
            "/api/agent/telemetry/system/summary?task_id=task_1",
            "/api/agent/telemetry/system/summary?top_level_task_id=root_1",
            "/api/agent/telemetry/system/summary?trace_id=trace_alice_00000000000000000001",
            "/api/agent/telemetry/system/summary?agent_id=worker_1",
            "/api/agent/telemetry/system/usage?group_by=task",
            "/api/agent/telemetry/system/usage?group_by=agent",
        ] {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(bad_sys_uri)
                        .header("authorization", "Bearer agent-query-secret")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                r.status(),
                StatusCode::BAD_REQUEST,
                "system route {bad_sys_uri} must return 400"
            );
        }

        for sys_uri in [
            "/api/agent/telemetry/system/summary",
            "/api/agent/telemetry/system/usage?group_by=model",
            "/api/agent/telemetry/system/usage?group_by=agent_type",
            "/api/agent/telemetry/system/usage?group_by=day",
            "/api/agent/telemetry/system/observations",
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(sys_uri)
                        .header("authorization", "Bearer agent-query-secret")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "system route {sys_uri}");
            let sys_body = String::from_utf8(
                axum::body::to_bytes(resp.into_body(), usize::MAX)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            for forbidden in [
                "alice preview",
                "alice debug",
                "bob secret",
                "bob denial",
                "team preview",
                "team denial",
                "unverified secret",
                "act_alice",
                "act_bob",
                "act_team",
                "act_priv",
                "task_1",
                "root_1",
                "trace_alice_00000000000000000001",
                "trace_bob_0000000000000000000002",
                "fp_act_alice",
                "conv_act_alice",
                "PRIVATE_THINKING_MUST_NOT_LEAK",
            ] {
                assert!(
                    !sys_body.contains(forbidden),
                    "System agent response on {sys_uri} leaked forbidden string '{forbidden}': {sys_body}"
                );
            }
        }

        // 3. Person agent (/api/agent/telemetry/person/*): requires owner; Alice sees Alice's previews + team metadata ONLY, NEVER Bob, NEVER private_unowned, NEVER debug_preview!
        let missing_owner = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/agent/telemetry/person/actions")
                    .header("authorization", "Bearer agent-query-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_owner.status(), StatusCode::BAD_REQUEST);

        let alice_actions_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/agent/telemetry/person/actions?owner=alice&include_debug=true")
                    .header("authorization", "Bearer agent-query-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(alice_actions_resp.status(), StatusCode::OK);
        let alice_body = String::from_utf8(
            axum::body::to_bytes(alice_actions_resp.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(alice_body.contains("alice preview"));
        assert!(alice_body.contains("act_team")); // team categorical row visible
        for forbidden in [
            "alice debug 4kb", // debug preview NEVER exposed to person agent!
            "act_bob",
            "bob secret",
            "act_priv",
            "unverified secret",
            "team preview",     // team free text/preview stripped for person agent!
            "team denial note", // team free text stripped!
        ] {
            assert!(
                !alice_body.contains(forbidden),
                "Person(alice) response leaked '{forbidden}': {alice_body}"
            );
        }

        // Person(alice) cannot inspect Bob's or private_unowned trace -> 404 Not Found!
        for hidden_trace in [
            "trace_bob_0000000000000000000002",
            "trace_priv_000000000000000000004",
        ] {
            let tr_resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(format!(
                            "/api/agent/telemetry/person/traces/{hidden_trace}?owner=alice"
                        ))
                        .header("authorization", "Bearer agent-query-secret")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(tr_resp.status(), StatusCode::NOT_FOUND);
        }
        // Person(alice) CAN inspect team trace, with team status_message stripped!
        let team_tr_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/agent/telemetry/person/traces/trace_team_000000000000000000003?owner=alice")
                    .header("authorization", "Bearer agent-query-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(team_tr_resp.status(), StatusCode::OK);
        let team_tr_body = String::from_utf8(
            axum::body::to_bytes(team_tr_resp.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(!team_tr_body.contains("team span msg"));

        // 4. User audience (/api/user/telemetry/*): categorical metadata only, NO previews, NO private_unowned, NO debug
        let user_actions_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/user/telemetry/actions?include_debug=true")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(user_actions_resp.status(), StatusCode::OK);
        let user_body = String::from_utf8(
            axum::body::to_bytes(user_actions_resp.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        for forbidden in [
            "alice preview",
            "alice debug",
            "bob secret",
            "act_priv",
            "fp_act_alice",
            "conv_act_alice",
        ] {
            assert!(!user_body.contains(forbidden));
        }

        // 5. Admin audience: debug_preview gated on include_debug=true; scopes + doctor work; THINKING excluded from timeline
        let admin_no_dbg = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/admin/telemetry/actions")
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(admin_no_dbg.status(), StatusCode::OK);
        let admin_no_dbg_body = String::from_utf8(
            axum::body::to_bytes(admin_no_dbg.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(admin_no_dbg_body.contains("alice preview"));
        assert!(admin_no_dbg_body.contains("act_priv"));
        assert!(!admin_no_dbg_body.contains("alice debug 4kb"));

        let admin_with_dbg = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/admin/telemetry/actions?include_debug=true")
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(admin_with_dbg.status(), StatusCode::OK);
        let admin_with_dbg_body = String::from_utf8(
            axum::body::to_bytes(admin_with_dbg.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(admin_with_dbg_body.contains("alice debug 4kb"));

        let admin_timeline = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/admin/telemetry/timeline")
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(admin_timeline.status(), StatusCode::OK);
        let timeline_body = String::from_utf8(
            axum::body::to_bytes(admin_timeline.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(!timeline_body.contains("PRIVATE_THINKING_MUST_NOT_LEAK"));

        // Create & fetch frozen scope via HTTP
        let scope_create = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/admin/telemetry/scopes")
                    .header("authorization", "Bearer admin-token")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"name": "incident-1"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(scope_create.status(), StatusCode::CREATED);
        let created_scope: Value = serde_json::from_slice(
            &axum::body::to_bytes(scope_create.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        let scope_id = created_scope["scope_id"].as_str().unwrap();

        let doctor_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/admin/telemetry/doctor")
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(doctor_resp.status(), StatusCode::OK);
        let doctor_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(doctor_resp.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(doctor_json["ok"], json!(true));
        assert_eq!(doctor_json["backend"], json!("sqlite"));
        assert_eq!(
            doctor_json["sqlite"]["integrity_check_kind"],
            json!("quick_check")
        );
        assert!(doctor_json["counts"]["telemetry_scopes"].as_i64().unwrap() >= 1);

        let scope_get = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/admin/telemetry/scopes/{scope_id}"))
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(scope_get.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn c96_c98_c100_team_pinning_person_timeline_and_input_validation() {
        let (_dir, base_state) = test_state_with_flags(25, true, true).await;
        let mut cfg = base_state.config.clone();
        cfg.agent_query_token = Some("agent-query-secret".to_string());
        let store = base_state.store.clone();
        let state = Arc::new(AppState::new(cfg, store.clone()));
        let app = build_router(state);

        let base = Utc::now() - ChronoDuration::minutes(30);
        let ts_alice = format_utc_iso(base);
        let ts_bob = format_utc_iso(base + ChronoDuration::seconds(1));

        // Seed Alice's person action, Bob's person action, and a second team ("team_other") action.
        let mk_act = |id: &str,
                      team: &str,
                      vis: crate::models::VisibilityScope,
                      owner: Option<&str>,
                      task_id: &str,
                      ts: &str| {
            TelemetryActionEvent {
                action_event_id: format!("ev_{id}"),
                ingest_seq: None,
                action_id: id.into(),
                attempt_number: 1,
                created_at: ts.into(),
                team_id: Some(team.into()),
                agent_id: Some("worker_1".into()),
                agent_name: Some("Worker".into()),
                named_agent_type: Some("Researcher".into()),
                task_id: Some(task_id.into()),
                top_level_task_id: Some(task_id.into()),
                parent_task_id: None,
                objective_id: None,
                conversation_id: None,
                owner_canonical_user_id: owner.map(ToString::to_string),
                visibility_scope: vis,
                trace_id: None,
                span_id: None,
                tool_name: "web_search".into(),
                catalog_tool_id: None,
                operation_name: Some("search".into()),
                phase: crate::models::ActionPhase::Completed,
                status: Some("completed".into()),
                duration_ms: Some(120),
                error_kind: None,
                denial_reason: None,
                raw_tool_use_id: None,
                input_fingerprint: None,
                redacted_input_preview: Some(format!("preview_{id}")),
                redacted_output_preview: None,
                debug_input_preview: None,
                debug_output_preview: None,
                input_bytes: Some(10),
                output_bytes: Some(10),
                redaction_applied: false,
                metadata: json!({}),
            }
            .into_checked(512, false, 4096)
            .unwrap()
        };
        store
            .upsert_actions(vec![
                mk_act(
                    "act_alice_tl",
                    "team_test",
                    crate::models::VisibilityScope::Person,
                    Some("alice"),
                    "task_alice_tl",
                    &ts_alice,
                ),
                mk_act(
                    "act_bob_tl",
                    "team_test",
                    crate::models::VisibilityScope::Person,
                    Some("bob"),
                    "task_bob_tl",
                    &ts_bob,
                ),
                // C103: Seed a team-scoped action on team_test matching a team activity_events row
                // so we prove Alice's timeline shows categorical team action metadata while NEVER
                // leaking the team task's activity summary.
                mk_act(
                    "act_team_shared",
                    "team_test",
                    crate::models::VisibilityScope::Team,
                    None,
                    "task_team_shared",
                    &ts_bob,
                ),
                mk_act(
                    "act_other_team",
                    "team_other",
                    crate::models::VisibilityScope::Team,
                    None,
                    "task_other_team",
                    &ts_bob,
                ),
            ])
            .await
            .unwrap();

        // Seed Alice's activity event, Bob's activity event, the shared team task's activity
        // event, and 300 NEWER team activity events (C98, C103).
        let mut activity_batch = Vec::with_capacity(303);
        let mut alice_ev = mk_event(
            "evt-alice-1",
            TaskActivityType::Completed,
            TaskActivityStage::Completed,
            "ALICE_OWN_TIMELINE_SUMMARY",
            &ts_alice,
            1,
        );
        alice_ev.task_id = Some("task_alice_tl".into());
        alice_ev.top_level_task_id = Some("task_alice_tl".into());
        activity_batch.push(alice_ev.into_checked().unwrap());

        let mut bob_ev = mk_event(
            "evt-bob-1",
            TaskActivityType::Completed,
            TaskActivityStage::Completed,
            "BOB_SECRET_TIMELINE_SUMMARY",
            &ts_bob,
            2,
        );
        bob_ev.task_id = Some("task_bob_tl".into());
        bob_ev.top_level_task_id = Some("task_bob_tl".into());
        activity_batch.push(bob_ev.into_checked().unwrap());

        let mut shared_team_ev = mk_event(
            "evt-team-shared",
            TaskActivityType::Completed,
            TaskActivityStage::Completed,
            "TEAM_SHARED_ACTIVITY_SUMMARY",
            &ts_bob,
            3,
        );
        shared_team_ev.task_id = Some("task_team_shared".into());
        shared_team_ev.top_level_task_id = Some("task_team_shared".into());
        activity_batch.push(shared_team_ev.into_checked().unwrap());

        for i in 0..300 {
            let ts_team = format_utc_iso(base + ChronoDuration::seconds(10 + i as i64));
            let mut team_ev = mk_event(
                &format!("evt-team-{i}"),
                TaskActivityType::ToolPhase,
                TaskActivityStage::Running,
                &format!("TEAM_NOISE_SUMMARY_{i}"),
                &ts_team,
                (i + 10) as i64,
            );
            team_ev.task_id = Some(format!("task_team_noise_{i}"));
            team_ev.top_level_task_id = Some(format!("task_team_noise_{i}"));
            activity_batch.push(team_ev.into_checked().unwrap());
        }
        store
            .upsert_checked_activity_events(activity_batch)
            .await
            .unwrap();

        // C98: Person timeline for Alice MUST still include Alice's own activity event despite
        // 300 newer team events, and MUST NOT include Bob's or team activity summaries!
        let alice_tl_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/agent/telemetry/person/timeline?owner=alice")
                    .header("authorization", "Bearer agent-query-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(alice_tl_resp.status(), StatusCode::OK);
        let alice_tl_body = String::from_utf8(
            axum::body::to_bytes(alice_tl_resp.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(
            alice_tl_body.contains("ALICE_OWN_TIMELINE_SUMMARY"),
            "Alice's own activity event was dropped from her timeline: {alice_tl_body}"
        );
        assert!(
            alice_tl_body.contains("act_team_shared"),
            "Alice's timeline should include categorical team action metadata: {alice_tl_body}"
        );
        assert!(
            !alice_tl_body.contains("TEAM_SHARED_ACTIVITY_SUMMARY"),
            "Team task activity summary leaked into Alice's timeline: {alice_tl_body}"
        );
        assert!(
            !alice_tl_body.contains("preview_act_team_shared"),
            "Team task preview leaked into Alice's timeline: {alice_tl_body}"
        );
        assert!(
            !alice_tl_body.contains("BOB_SECRET_TIMELINE_SUMMARY"),
            "Bob's activity event leaked into Alice's timeline: {alice_tl_body}"
        );
        assert!(
            !alice_tl_body.contains("TEAM_NOISE_SUMMARY_"),
            "Team activity summary leaked into Alice's timeline: {alice_tl_body}"
        );

        // C96: Non-admin callers cannot select another team_id (400), and default queries
        // never expose rows belonging to team_other.
        for (uri, tok) in [
            (
                "/api/user/telemetry/summary?team_id=team_other",
                "user-token",
            ),
            (
                "/api/user/telemetry/actions?team_id=team_other",
                "user-token",
            ),
            (
                "/api/agent/telemetry/person/summary?owner=alice&team_id=team_other",
                "agent-query-secret",
            ),
            (
                "/api/agent/telemetry/system/summary?team_id=team_other",
                "agent-query-secret",
            ),
        ] {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(uri)
                        .header("authorization", format!("Bearer {tok}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::BAD_REQUEST, "cross-team uri {uri}");
        }
        let user_default = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/user/telemetry/actions")
                    .header("authorization", "Bearer user-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(user_default.status(), StatusCode::OK);
        let user_default_body = String::from_utf8(
            axum::body::to_bytes(user_default.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(!user_default_body.contains("act_other_team"));

        // C100(1,2): NUL bytes in query/path/scope JSON and invalid since/until/group_by -> 400.
        for bad_uri in [
            "/api/admin/telemetry/summary?task_id=abc%00def",
            "/api/admin/telemetry/scopes/sc%001",
            "/api/agent/telemetry/person/summary?owner=al%00ice",
            "/api/admin/telemetry/summary?since=yesterday",
            "/api/admin/telemetry/summary?until=not-a-date",
            "/api/admin/telemetry/usage?group_by=bogus",
        ] {
            let tok = if bad_uri.starts_with("/api/agent/") {
                "agent-query-secret"
            } else {
                "admin-token"
            };
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(bad_uri)
                        .header("authorization", format!("Bearer {tok}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::BAD_REQUEST, "bad uri {bad_uri}");
        }

        let nul_scope = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/admin/telemetry/scopes")
                    .header("authorization", "Bearer admin-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"name": "bad\0name", "filters": {"task_id": "t1"}}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(nul_scope.status(), StatusCode::BAD_REQUEST);

        let bad_scope_since = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/admin/telemetry/scopes")
                    .header("authorization", "Bearer admin-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"name": "bad-since", "filters": {"since": "yesterday"}}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_scope_since.status(), StatusCode::BAD_REQUEST);

        // Valid YYYY-MM-DD and RFC 3339 offset timestamps normalize cleanly -> 200 OK.
        let valid_dates = app
            .oneshot(
                Request::builder()
                    .uri("/api/admin/telemetry/summary?since=2026-01-01&until=2026-12-31T23:59:59%2B02:00")
                    .header("authorization", "Bearer admin-token")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(valid_dates.status(), StatusCode::OK);
    }
}

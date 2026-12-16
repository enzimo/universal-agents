//! Background and on-demand database row retention for `ua-telemetry`.
//!
//! Parity contract with `storage/retention_runner.py` and `storage/retention_rules.py`:
//! - Prunes all four collector-owned tables (`activity_events`, `telemetry_turns`,
//!   `telemetry_actions`, `telemetry_spans`) under the `activity_events` setting group (default
//!   45 days; 0 disables deletion while still recording a successful pass).
//! - Reads `state/retention_run_manager.json` read-only for the 3-day grace anchor
//!   (`group_active_since.activity_events`) and fails safe to count-only dry runs until 3 full
//!   days after manager activation have elapsed.
//! - Uses single-flight process locks that cannot outlive a crashed PID: OS advisory file lock
//!   (`File::try_lock`) in `state/` for SQLite, and session-level `pg_try_advisory_lock` for
//!   PostgreSQL.
//! - Discovers expired primary keys on a read connection before taking any write transaction,
//!   deletes in bounded batches (default 1,000 rows) under a per-pass time budget (default 15 s),
//!   reclaims SQLite pages via `PRAGMA incremental_vacuum` after live deletes, and atomically
//!   writes `state/retention_run_activity_collector.json`.

use crate::config::{
    COLLECTOR_RECORD_FILENAME, CollectorRuntimeConfig, MANAGER_RECORD_FILENAME,
    SQLITE_LOCK_FILENAME,
};
use crate::storage::{RetentionTable, StorageError, TelemetryStore};
use chrono::{DateTime, Duration as ChronoDuration, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const ROW_RETENTION_GRACE_DAYS: i64 = 3;
pub const RUN_RECORD_VERSION: u32 = 1;
pub const DEFAULT_RETENTION_INTERVAL_SECS: u64 = 6 * 3600;
pub const DEFAULT_TIME_BUDGET: Duration = Duration::from_secs(15);
pub const DEFAULT_BATCH_SIZE: usize = 1000;
pub const DEFAULT_VACUUM_MAX_PAGES: usize = 500;
pub const SETTING_GROUP_ACTIVITY_EVENTS: &str = "activity_events";
pub const OWNER_ACTIVITY_COLLECTOR: &str = "activity_collector";

/// Configuration for one retention pass or background retention loop.
#[derive(Debug, Clone)]
pub struct RetentionConfig {
    /// Explicit path to `retention_run_activity_collector.json` (from manifest or `state_dir`).
    pub record_path: PathBuf,
    /// Explicit path to `retention_run_manager.json` (from manifest or `state_dir`).
    pub manager_record_path: PathBuf,
    /// Explicit path to the OS advisory file lock used for SQLite single-flight passes.
    pub lock_path: PathBuf,
    /// Retention period in days for `activity_events` and the three telemetry tables (`0` = keep forever).
    pub activity_events_days: u32,
    pub batch_size: usize,
    pub time_budget: Duration,
    pub vacuum_max_pages: usize,
    /// When `true`, forces a count-only dry run even after the 3-day manager grace period has
    /// elapsed (e.g., `ua-telemetry retention run --dry-run`). Never bypasses grace (C61d).
    pub force_dry_run: bool,
}

impl RetentionConfig {
    /// Build a `RetentionConfig` using explicit paths from a state directory (used in tests and
    /// standalone tooling where no runtime manifest is present).
    pub fn from_state_dir(state_dir: PathBuf, activity_events_days: u32) -> Self {
        Self {
            record_path: state_dir.join(COLLECTOR_RECORD_FILENAME),
            manager_record_path: state_dir.join(MANAGER_RECORD_FILENAME),
            lock_path: state_dir.join(SQLITE_LOCK_FILENAME),
            activity_events_days,
            batch_size: DEFAULT_BATCH_SIZE,
            time_budget: DEFAULT_TIME_BUDGET,
            vacuum_max_pages: DEFAULT_VACUUM_MAX_PAGES,
            force_dry_run: false,
        }
    }

    /// Build a `RetentionConfig` directly from a verified manifest (no HTTP tokens required, F11).
    pub fn from_manifest(
        manifest: &crate::config::ActivityCollectorRuntimeManifestV1,
    ) -> Option<Self> {
        let record_path = manifest.retention_record_path()?;
        let manager_record_path = manifest.retention_grace_state_path()?;
        let lock_path = manifest.retention_lock_path()?;
        let activity_events_days = manifest.activity_events_days;
        Some(Self {
            record_path,
            manager_record_path,
            lock_path,
            activity_events_days,
            batch_size: DEFAULT_BATCH_SIZE,
            time_budget: DEFAULT_TIME_BUDGET,
            vacuum_max_pages: DEFAULT_VACUUM_MAX_PAGES,
            force_dry_run: false,
        })
    }

    /// Build a `RetentionConfig` from the resolved `CollectorRuntimeConfig` manifest paths (C59).
    /// Returns `None` when neither explicit retention paths nor `state_dir` are configured.
    pub fn from_runtime(cfg: &CollectorRuntimeConfig) -> Option<Self> {
        Self::from_manifest(&cfg.manifest)
    }

    pub fn manager_record_path(&self) -> &Path {
        &self.manager_record_path
    }

    pub fn collector_record_path(&self) -> &Path {
        &self.record_path
    }

    pub fn sqlite_lock_path(&self) -> &Path {
        &self.lock_path
    }
}

/// Result of resolving the 3-day grace window from `retention_run_manager.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraceStatus {
    pub in_grace: bool,
    pub active_since: Option<DateTime<Utc>>,
    pub deletes_from: Option<DateTime<Utc>>,
}

/// Outcome of pruning or counting one table during a retention pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetentionRuleOutcome {
    pub rule_id: String,
    pub table: String,
    pub setting_group: String,
    pub retention_days: u32,
    pub rows: usize,
    pub total_rows: usize,
    pub related_rows: BTreeMap<String, usize>,
    pub files: usize,
    pub bytes: usize,
    pub dry_run: bool,
    pub oldest_kept: Option<String>,
    pub more_remaining: bool,
    pub failed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub skipped: bool,
}

/// Summary of one full collector retention pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetentionPassResult {
    pub owner: String,
    pub succeeded: bool,
    pub dry_run: bool,
    pub skipped_due_to_lock: bool,
    pub total_rows: usize,
    pub any_more_remaining: bool,
    pub active_since: Option<String>,
    pub deletes_from: Option<String>,
    pub duration_seconds: f64,
    pub vacuum_pages_reclaimed: usize,
    pub outcomes: Vec<RetentionRuleOutcome>,
}

/// Format a UTC `DateTime` matching Python `datetime.isoformat()` (`+00:00`, omitting fractional
/// seconds when zero and emitting microseconds when non-zero).
pub fn format_utc_iso(dt: DateTime<Utc>) -> String {
    if dt.timestamp_subsec_micros() == 0 {
        dt.to_rfc3339_opts(SecondsFormat::Secs, false)
    } else {
        dt.to_rfc3339_opts(SecondsFormat::Micros, false)
    }
}

/// Parse an RFC 3339 timestamp string, matching Python `_time_of` (C61e: reject JSON numbers so
/// unexpected numeric values fail safe to dry run rather than bypassing the grace window).
fn parse_timestamp_value(val: &Value) -> Option<DateTime<Utc>> {
    match val {
        Value::String(s) => DateTime::parse_from_rfc3339(s.trim())
            .ok()
            .map(|dt| dt.with_timezone(&Utc)),
        _ => None,
    }
}

/// Read one process's saved JSON retention record, returning an empty object if absent or unreadable.
pub fn read_retention_record(path: &Path) -> Map<String, Value> {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Map::new(),
        Err(err) => {
            tracing::warn!(
                event = "store_retention_record_unreadable",
                path = %path.display(),
                error = %err,
                "A database row retention run record could not be read"
            );
            return Map::new();
        }
    };
    match serde_json::from_str::<Value>(&raw) {
        Ok(Value::Object(map)) => map,
        Ok(_) => {
            tracing::warn!(
                event = "store_retention_record_unreadable",
                path = %path.display(),
                reason = "expected JSON object",
                "A database row retention run record was not a JSON object"
            );
            Map::new()
        }
        Err(err) => {
            tracing::warn!(
                event = "store_retention_record_unreadable",
                path = %path.display(),
                error = %err,
                "A database row retention run record contained invalid JSON"
            );
            Map::new()
        }
    }
}

/// Read-only check of manager's 3-day grace window for `activity_events`.
/// Fails safe to `in_grace = true` whenever manager has not yet recorded
/// `group_active_since.activity_events`.
pub fn grace_window_for_activity_events(
    manager_record: &Map<String, Value>,
    now: DateTime<Utc>,
) -> GraceStatus {
    let recorded = manager_record
        .get("group_active_since")
        .and_then(Value::as_object)
        .and_then(|groups| groups.get(SETTING_GROUP_ACTIVITY_EVENTS))
        .and_then(parse_timestamp_value);
    let Some(active_since) = recorded else {
        return GraceStatus {
            in_grace: true,
            active_since: None,
            deletes_from: None,
        };
    };
    let deletes_from = active_since + ChronoDuration::days(ROW_RETENTION_GRACE_DAYS);
    GraceStatus {
        in_grace: now < deletes_from,
        active_since: Some(active_since),
        deletes_from: Some(deletes_from),
    }
}

fn write_json_atomically(path: &Path, payload: &Value) -> Result<(), StorageError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|err| StorageError::Io(format!("{}: {err}", parent.display())))?;
    }
    let tmp_name = format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("retention_run"),
        uuid::Uuid::new_v4().simple()
    );
    let tmp_path = path.with_file_name(tmp_name);
    let serialized = serde_json::to_string_pretty(payload)
        .map_err(|err| StorageError::Serialization(err.to_string()))?;

    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp_path)
        .map_err(|err| StorageError::Io(format!("{}: {err}", tmp_path.display())))?;
    if let Err(err) = file
        .write_all(serialized.as_bytes())
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_all())
    {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(StorageError::Io(format!("{}: {err}", tmp_path.display())));
    }
    drop(file);

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(StorageError::Io(format!(
            "rename {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )));
    }
    if let Some(parent) = path.parent()
        && let Ok(dir) = File::open(parent)
    {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Create `retention_run_activity_collector.json` when it does not yet exist so the Status page
/// can detect if retention never succeeds within 2 days of startup (C59, parity with Python's
/// `ensure_row_retention_run_record`). Leaves any existing valid record untouched.
pub fn ensure_retention_record(cfg: &RetentionConfig, now: DateTime<Utc>) {
    let path = cfg.collector_record_path();
    let existing = read_retention_record(path);
    if !existing.is_empty() {
        return;
    }
    let moment_iso = format_utc_iso(now);
    let mut group_days = Map::new();
    group_days.insert(
        SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
        Value::Number(cfg.activity_events_days.into()),
    );
    let initial = serde_json::json!({
        "record_version": RUN_RECORD_VERSION,
        "owner": OWNER_ACTIVITY_COLLECTOR,
        "first_recorded_at": moment_iso,
        "last_run_at": Value::Null,
        "last_success_at": Value::Null,
        "active_since": Value::Null,
        "dry_run": false,
        "deletes_from": Value::Null,
        "group_active_since": {},
        "group_deletes_from": {},
        "group_days": Value::Object(group_days),
        "rules": {},
    });
    if let Err(err) = write_json_atomically(path, &initial) {
        tracing::warn!(
            event = "store_retention_record_init_failed",
            owner = OWNER_ACTIVITY_COLLECTOR,
            path = %path.display(),
            error = %err,
            "Could not create initial database row retention run record"
        );
    }
}

/// Hold either an OS file lock (SQLite) or a PostgreSQL session advisory lock for one pass.
enum SingleFlightLock {
    Sqlite(File),
    Postgres(Box<crate::storage::postgres::PostgresRetentionLockGuard>),
}

impl SingleFlightLock {
    async fn release(self) {
        match self {
            Self::Sqlite(file) => {
                let _ = file.unlock();
                drop(file);
            }
            Self::Postgres(guard) => {
                guard.unlock().await;
            }
        }
    }
}

async fn try_acquire_single_flight(
    store: &TelemetryStore,
    cfg: &RetentionConfig,
) -> Result<Option<SingleFlightLock>, StorageError> {
    match store {
        TelemetryStore::Sqlite(_) => {
            let lock_path = cfg.sqlite_lock_path();
            if let Some(parent) = lock_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|err| StorageError::Io(format!("{}: {err}", parent.display())))?;
            }
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(lock_path)
                .map_err(|err| StorageError::Io(format!("{}: {err}", lock_path.display())))?;
            match file.try_lock() {
                Ok(()) => Ok(Some(SingleFlightLock::Sqlite(file))),
                Err(std::fs::TryLockError::WouldBlock) => Ok(None),
                Err(std::fs::TryLockError::Error(err)) => Err(StorageError::Io(format!(
                    "Could not lock {}: {err}",
                    lock_path.display()
                ))),
            }
        }
        TelemetryStore::Postgres(pg) => Ok(pg
            .try_acquire_retention_lock()
            .await?
            .map(|g| SingleFlightLock::Postgres(Box::new(g)))),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_rule_for_table(
    store: &TelemetryStore,
    table: RetentionTable,
    retention_days: u32,
    cutoff_iso: &str,
    dry_run: bool,
    batch_size: usize,
    deadline: Instant,
    shutdown: Option<&tokio::sync::watch::Receiver<bool>>,
) -> RetentionRuleOutcome {
    let table_name = table.table_name().to_string();
    let rule_id = table.rule_id().to_string();

    if dry_run {
        let count_res = store
            .count_expired_rows(table, cutoff_iso.to_string())
            .await;
        let oldest_res = store.oldest_row_timestamp(table).await;
        return match (count_res, oldest_res) {
            (Ok(count), Ok(oldest_kept)) => RetentionRuleOutcome {
                rule_id,
                table: table_name,
                setting_group: SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                retention_days,
                rows: count,
                total_rows: count,
                related_rows: BTreeMap::new(),
                files: 0,
                bytes: 0,
                dry_run: true,
                oldest_kept,
                more_remaining: false,
                failed: false,
                error: None,
                skipped: false,
            },
            (Err(err), _) | (_, Err(err)) => {
                tracing::warn!(
                    event = "store_retention_failed",
                    owner = OWNER_ACTIVITY_COLLECTOR,
                    table = %table_name,
                    rule_id = %rule_id,
                    error = %err,
                    "Database row retention rule failed during dry run; continuing with remaining rules"
                );
                RetentionRuleOutcome {
                    rule_id,
                    table: table_name,
                    setting_group: SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                    retention_days,
                    rows: 0,
                    total_rows: 0,
                    related_rows: BTreeMap::new(),
                    files: 0,
                    bytes: 0,
                    dry_run: true,
                    oldest_kept: None,
                    more_remaining: false,
                    failed: true,
                    error: Some(err.to_string()),
                    skipped: false,
                }
            }
        };
    }

    let mut total_deleted = 0usize;
    let mut more_remaining = false;
    let mut batches_run = 0usize;
    let eff_batch = batch_size.max(1);

    loop {
        if shutdown.is_some_and(|rx| *rx.borrow()) {
            more_remaining = true;
            break;
        }
        if batches_run > 0 && Instant::now() >= deadline {
            more_remaining = true;
            break;
        }
        let pks = match store
            .fetch_expired_pks(table, cutoff_iso.to_string(), eff_batch)
            .await
        {
            Ok(pks) => pks,
            Err(err) => {
                tracing::warn!(
                    event = "store_retention_failed",
                    owner = OWNER_ACTIVITY_COLLECTOR,
                    table = %table_name,
                    rule_id = %rule_id,
                    error = %err,
                    "Database row retention rule failed while selecting expired rows"
                );
                return RetentionRuleOutcome {
                    rule_id,
                    table: table_name,
                    setting_group: SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                    retention_days,
                    rows: total_deleted,
                    total_rows: total_deleted,
                    related_rows: BTreeMap::new(),
                    files: 0,
                    bytes: 0,
                    dry_run: false,
                    oldest_kept: None,
                    more_remaining: false,
                    failed: true,
                    error: Some(err.to_string()),
                    skipped: false,
                };
            }
        };
        if pks.is_empty() {
            break;
        }
        let fetched_len = pks.len();
        match store.delete_rows_by_pks(table, pks).await {
            Ok(deleted) => {
                total_deleted += deleted;
                batches_run += 1;
                if fetched_len < eff_batch {
                    break;
                }
            }
            Err(StorageError::LockTimeout(msg)) => {
                // C61a: A lock timeout while deleting a batch is transient contention, not a
                // failed rule. Stop this table cleanly and resume on the next pass.
                tracing::warn!(
                    event = "store_retention_lock_timeout",
                    owner = OWNER_ACTIVITY_COLLECTOR,
                    table = %table_name,
                    rule_id = %rule_id,
                    deleted_so_far = total_deleted,
                    error = %msg,
                    "Database row retention delete batch hit lock timeout; deferring remainder to next pass"
                );
                let oldest_kept = store.oldest_row_timestamp(table).await.ok().flatten();
                return RetentionRuleOutcome {
                    rule_id,
                    table: table_name,
                    setting_group: SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                    retention_days,
                    rows: total_deleted,
                    total_rows: total_deleted,
                    related_rows: BTreeMap::new(),
                    files: 0,
                    bytes: 0,
                    dry_run: false,
                    oldest_kept,
                    more_remaining: true,
                    failed: false,
                    error: None,
                    skipped: false,
                };
            }
            Err(err) => {
                tracing::warn!(
                    event = "store_retention_failed",
                    owner = OWNER_ACTIVITY_COLLECTOR,
                    table = %table_name,
                    rule_id = %rule_id,
                    error = %err,
                    "Database row retention rule failed while deleting batch"
                );
                return RetentionRuleOutcome {
                    rule_id,
                    table: table_name,
                    setting_group: SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                    retention_days,
                    rows: total_deleted,
                    total_rows: total_deleted,
                    related_rows: BTreeMap::new(),
                    files: 0,
                    bytes: 0,
                    dry_run: false,
                    oldest_kept: None,
                    more_remaining: false,
                    failed: true,
                    error: Some(err.to_string()),
                    skipped: false,
                };
            }
        }
    }

    let oldest_kept = store.oldest_row_timestamp(table).await.ok().flatten();
    if more_remaining {
        more_remaining = store
            .count_expired_rows(table, cutoff_iso.to_string())
            .await
            .map(|c| c > 0)
            .unwrap_or(true);
    }

    RetentionRuleOutcome {
        rule_id,
        table: table_name,
        setting_group: SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
        retention_days,
        rows: total_deleted,
        total_rows: total_deleted,
        related_rows: BTreeMap::new(),
        files: 0,
        bytes: 0,
        dry_run: false,
        oldest_kept,
        more_remaining,
        failed: false,
        error: None,
        skipped: false,
    }
}

/// Execute one production retention pass using the collector's wall clock (`Utc::now()`).
pub async fn run_retention_once(
    store: &TelemetryStore,
    cfg: &RetentionConfig,
) -> Result<RetentionPassResult, StorageError> {
    run_retention_once_at_with_shutdown(store, cfg, Utc::now(), None).await
}

/// Execute one production retention pass that cooperatively stops between delete batches when
/// `shutdown` becomes `true` (C73d).
pub async fn run_retention_once_with_shutdown(
    store: &TelemetryStore,
    cfg: &RetentionConfig,
    shutdown: &tokio::sync::watch::Receiver<bool>,
) -> Result<RetentionPassResult, StorageError> {
    run_retention_once_at_with_shutdown(store, cfg, Utc::now(), Some(shutdown)).await
}

/// Internal deterministic entry point used by tests (never exposed as a production CLI flag).
#[cfg(test)]
pub(crate) async fn run_retention_once_at(
    store: &TelemetryStore,
    cfg: &RetentionConfig,
    now: DateTime<Utc>,
) -> Result<RetentionPassResult, StorageError> {
    run_retention_once_at_with_shutdown(store, cfg, now, None).await
}

async fn run_retention_once_at_with_shutdown(
    store: &TelemetryStore,
    cfg: &RetentionConfig,
    now: DateTime<Utc>,
    shutdown: Option<&tokio::sync::watch::Receiver<bool>>,
) -> Result<RetentionPassResult, StorageError> {
    let started = Instant::now();
    let Some(lock) = try_acquire_single_flight(store, cfg).await? else {
        tracing::info!(
            event = "store_retention_locked",
            owner = OWNER_ACTIVITY_COLLECTOR,
            "Another process is already running activity collector retention; skipping pass"
        );
        return Ok(RetentionPassResult {
            owner: OWNER_ACTIVITY_COLLECTOR.to_string(),
            succeeded: true,
            dry_run: false,
            skipped_due_to_lock: true,
            total_rows: 0,
            any_more_remaining: false,
            active_since: None,
            deletes_from: None,
            duration_seconds: started.elapsed().as_secs_f64(),
            vacuum_pages_reclaimed: 0,
            outcomes: Vec::new(),
        });
    };

    let deadline = started + cfg.time_budget;
    let manager_record = read_retention_record(cfg.manager_record_path());
    let grace = grace_window_for_activity_events(&manager_record, now);

    // C61d: force_dry_run can only make a pass count-only; it can never bypass 3-day grace.
    let effective_dry_run = cfg.force_dry_run || grace.in_grace;
    let cutoff = now - ChronoDuration::days(i64::from(cfg.activity_events_days));
    let cutoff_iso = format_utc_iso(cutoff);

    let mut outcomes = Vec::with_capacity(RetentionTable::ALL.len());
    for table in RetentionTable::ALL {
        if cfg.activity_events_days == 0 {
            outcomes.push(RetentionRuleOutcome {
                rule_id: table.rule_id().to_string(),
                table: table.table_name().to_string(),
                setting_group: SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                retention_days: 0,
                rows: 0,
                total_rows: 0,
                related_rows: BTreeMap::new(),
                files: 0,
                bytes: 0,
                dry_run: false,
                oldest_kept: None,
                more_remaining: false,
                failed: false,
                error: None,
                skipped: true,
            });
            continue;
        }
        if shutdown.is_some_and(|rx| *rx.borrow()) {
            outcomes.push(RetentionRuleOutcome {
                rule_id: table.rule_id().to_string(),
                table: table.table_name().to_string(),
                setting_group: SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                retention_days: cfg.activity_events_days,
                rows: 0,
                total_rows: 0,
                related_rows: BTreeMap::new(),
                files: 0,
                bytes: 0,
                dry_run: effective_dry_run,
                oldest_kept: None,
                more_remaining: true,
                failed: false,
                error: None,
                skipped: false,
            });
            continue;
        }
        let outcome = run_rule_for_table(
            store,
            table,
            cfg.activity_events_days,
            &cutoff_iso,
            effective_dry_run,
            cfg.batch_size,
            deadline,
            shutdown,
        )
        .await;
        if !outcome.failed {
            tracing::info!(
                event = "store_retention_pruned",
                owner = OWNER_ACTIVITY_COLLECTOR,
                table = %outcome.table,
                rule_id = %outcome.rule_id,
                rows = outcome.total_rows,
                dry_run = outcome.dry_run,
                retention_days = outcome.retention_days,
                oldest_kept = outcome.oldest_kept.as_deref().unwrap_or("-"),
                more_remaining = outcome.more_remaining,
                "Database row retention rule completed"
            );
        }
        outcomes.push(outcome);
    }

    let any_deleted = outcomes
        .iter()
        .any(|o| !o.dry_run && !o.skipped && o.total_rows > 0);
    let vacuum_pages_reclaimed = if any_deleted {
        match store.incremental_vacuum(cfg.vacuum_max_pages).await {
            Ok(pages) => pages,
            Err(err) => {
                tracing::warn!(
                    event = "store_retention_vacuum_failed",
                    owner = OWNER_ACTIVITY_COLLECTOR,
                    error = %err,
                    "Post-prune SQLite incremental_vacuum failed; continuing"
                );
                0
            }
        }
    } else {
        0
    };

    let succeeded = outcomes.iter().all(|o| !o.failed);
    let any_active_dry_run = outcomes.iter().any(|o| o.dry_run && !o.skipped);
    let total_rows: usize = outcomes.iter().map(|o| o.total_rows).sum();
    let any_more_remaining = outcomes.iter().any(|o| o.more_remaining);
    let duration_seconds = (started.elapsed().as_secs_f64() * 10_000.0).round() / 10_000.0;

    let active_since_iso = grace.active_since.map(format_utc_iso);
    let deletes_from_iso = if any_active_dry_run {
        grace.deletes_from.map(format_utc_iso)
    } else {
        None
    };

    let result = RetentionPassResult {
        owner: OWNER_ACTIVITY_COLLECTOR.to_string(),
        succeeded,
        dry_run: any_active_dry_run,
        skipped_due_to_lock: false,
        total_rows,
        any_more_remaining,
        active_since: active_since_iso.clone(),
        deletes_from: deletes_from_iso.clone(),
        duration_seconds,
        vacuum_pages_reclaimed,
        outcomes,
    };

    // F5: Manual `retention run --dry-run` (force_dry_run=true) must NEVER overwrite
    // `state/retention_run_activity_collector.json` so live retention state and `retention_aged_out`
    // remain accurate.
    if !cfg.force_dry_run {
        // Atomically write state/retention_run_activity_collector.json matching Python's schema.
        let record_path = cfg.collector_record_path();
        let previous = read_retention_record(record_path);
        let moment_iso = format_utc_iso(now);
        let first_recorded_at = previous
            .get("first_recorded_at")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| moment_iso.clone());
        let last_success_at = if result.succeeded {
            Some(moment_iso.clone())
        } else {
            previous
                .get("last_success_at")
                .and_then(Value::as_str)
                .map(str::to_string)
        };

        let mut group_active_since = Map::new();
        if let Some(ref ts) = active_since_iso {
            group_active_since.insert(
                SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                Value::String(ts.clone()),
            );
        }
        let mut group_deletes_from = Map::new();
        if let Some(ref ts) = deletes_from_iso {
            group_deletes_from.insert(
                SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
                Value::String(ts.clone()),
            );
        }
        let mut group_days = Map::new();
        group_days.insert(
            SETTING_GROUP_ACTIVITY_EVENTS.to_string(),
            Value::Number(cfg.activity_events_days.into()),
        );
        let mut rules_obj = Map::new();
        for item in &result.outcomes {
            rules_obj.insert(
                item.rule_id.clone(),
                serde_json::json!({
                    "table": item.table,
                    "setting_group": item.setting_group,
                    "retention_days": item.retention_days,
                    "rows": item.rows,
                    "total_rows": item.total_rows,
                    "related_rows": item.related_rows,
                    "files": item.files,
                    "bytes": item.bytes,
                    "dry_run": item.dry_run,
                    "oldest_kept": item.oldest_kept,
                    "more_remaining": item.more_remaining,
                    "failed": item.failed,
                    "skipped": item.skipped,
                }),
            );
        }
        let record_json = serde_json::json!({
            "record_version": RUN_RECORD_VERSION,
            "owner": OWNER_ACTIVITY_COLLECTOR,
            "first_recorded_at": first_recorded_at,
            "last_run_at": moment_iso,
            "last_success_at": last_success_at,
            "active_since": active_since_iso,
            "dry_run": result.dry_run,
            "deletes_from": deletes_from_iso,
            "group_active_since": Value::Object(group_active_since),
            "group_deletes_from": Value::Object(group_deletes_from),
            "group_days": Value::Object(group_days),
            "duration_seconds": result.duration_seconds,
            "vacuum_pages_reclaimed": result.vacuum_pages_reclaimed,
            "rules": Value::Object(rules_obj),
        });

        if let Err(err) = write_json_atomically(record_path, &record_json) {
            tracing::error!(
                event = "store_retention_record_failed",
                owner = OWNER_ACTIVITY_COLLECTOR,
                path = %record_path.display(),
                error = %err,
                "Could not save database row retention run record"
            );
        }
    }

    lock.release().await;
    Ok(result)
}

/// Background 6-hour retention scheduler wired into `ua-telemetry serve`.
/// Ensures the initial run record exists before the first pass (C59), runs one pass shortly after
/// start and then every `interval`, and exits cleanly on shutdown.
pub async fn run_retention_loop(
    store: TelemetryStore,
    cfg: RetentionConfig,
    interval: Duration,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) {
    ensure_retention_record(&cfg, Utc::now());
    let eff_interval = interval.max(Duration::from_secs(1));
    loop {
        if *shutdown.borrow() {
            break;
        }
        if let Err(err) = run_retention_once_with_shutdown(&store, &cfg, &shutdown).await {
            tracing::warn!(
                event = "store_retention_loop_error",
                owner = OWNER_ACTIVITY_COLLECTOR,
                error = %err,
                "Scheduled retention pass returned an error; will retry next interval"
            );
        }
        tokio::select! {
            _ = tokio::time::sleep(eff_interval) => {}
            changed = shutdown.changed() => {
                if changed.is_err() || *shutdown.borrow() {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ResolvedStorageConfig;
    use crate::models::{
        ActionPhase, TaskActivityEvent, TaskActivityStage, TaskActivityType, TelemetryActionEvent,
        TelemetrySpan, TelemetryTurnRecord, UsageStatus, VisibilityScope,
    };
    use crate::storage::RecentEventsFilter;
    use chrono::TimeZone;
    use serde_json::json;
    use tempfile::tempdir;

    fn base_now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 1, 12, 0, 0).unwrap()
    }

    fn mk_event(id: &str, days_ago: i64, seq: i64) -> TaskActivityEvent {
        let ts = format_utc_iso(base_now() - ChronoDuration::days(days_ago));
        TaskActivityEvent {
            message_class: "task_activity_event".into(),
            activity_event_id: id.into(),
            created_at: ts,
            sequence: seq,
            team_id: Some("team_ret".into()),
            manager_agent_id: Some("mgr".into()),
            manager_name: Some("Lead".into()),
            top_level_task_id: Some("top-1".into()),
            task_id: Some("task-1".into()),
            parent_task_id: None,
            objective_id: None,
            objective_title: None,
            correlation_id: None,
            conversation_id: Some("conv-1".into()),
            session_key: None,
            agent_id: Some("ag-1".into()),
            agent_name: Some("Worker".into()),
            named_agent_type: Some("Worker".into()),
            activity_type: TaskActivityType::ToolPhase,
            stage: TaskActivityStage::Running,
            summary: "step".into(),
            detail: Some("x".repeat(512)),
            user_visible: true,
            trace_id: None,
            span_id: None,
            details: json!({"ok": true}),
        }
    }

    fn mk_turn(id: &str, days_ago: i64) -> crate::models::Checked<TelemetryTurnRecord> {
        let ts = format_utc_iso(base_now() - ChronoDuration::days(days_ago));
        TelemetryTurnRecord {
            turn_id: id.into(),
            ingest_seq: None,
            created_at: ts,
            team_id: Some("team_ret".into()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: None,
            top_level_task_id: None,
            task_id: None,
            parent_task_id: None,
            objective_id: None,
            schedule_id: None,
            agent_id: None,
            agent_name: None,
            named_agent_type: None,
            provider: Some("anthropic".into()),
            model_id: Some("claude-sonnet-4".into()),
            usage_status: UsageStatus::Observed,
            input_tokens: Some(10),
            output_tokens: Some(5),
            total_tokens: Some(15),
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
            latency_ms: Some(50),
            first_token_ms: None,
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
            metadata: json!({}),
        }
        .into_checked(512)
        .unwrap()
    }

    fn mk_action(id: &str, days_ago: i64) -> crate::models::Checked<TelemetryActionEvent> {
        let ts = format_utc_iso(base_now() - ChronoDuration::days(days_ago));
        TelemetryActionEvent {
            action_event_id: String::new(),
            action_id: id.into(),
            raw_tool_use_id: None,
            input_fingerprint: None,
            ingest_seq: None,
            created_at: ts,
            team_id: Some("team_ret".into()),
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
            tool_name: "file_read".into(),
            catalog_tool_id: None,
            operation_name: None,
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
        .unwrap()
    }

    fn mk_span(id: &str, days_ago: i64) -> crate::models::Checked<TelemetrySpan> {
        let ts = format_utc_iso(base_now() - ChronoDuration::days(days_ago));
        TelemetrySpan {
            span_row_id: String::new(),
            ingest_seq: None,
            trace_id: format!("tr-{id}"),
            span_id: id.into(),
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
            created_at: ts,
            team_id: Some("team_ret".into()),
            owner_canonical_user_id: None,
            visibility_scope: VisibilityScope::Team,
            top_level_task_id: None,
            task_id: None,
            agent_id: None,
            attributes: json!({}),
            events: vec![],
            resource: json!({}),
        }
        .into_checked()
        .unwrap()
    }

    #[tokio::test]
    async fn retention_respects_3_day_manager_grace_prunes_all_4_tables_and_handles_disabled_mode()
    {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("activity.db");
        let state_dir = dir.path().join("state");
        let store = TelemetryStore::open_rw(&ResolvedStorageConfig::Sqlite {
            path: db_path.clone(),
        })
        .await
        .unwrap();

        // Seed enough expired (>45d) rows in ALL FOUR tables to guarantee SQLite frees multiple
        // pages during the live pass so incremental_vacuum reclaims > 0 pages (C60), plus 1 recent
        // (10d) row per table that must survive.
        let mut seed_events: Vec<TaskActivityEvent> = (0..60)
            .map(|i| {
                let mut e = mk_event(&format!("e-old-{i}"), 60, i + 1);
                e.detail = Some("p".repeat(2048));
                e
            })
            .collect();
        seed_events.push(mk_event("e-new", 10, 999));
        store.upsert_activity_events(seed_events).await.unwrap();
        store
            .upsert_turns(vec![
                mk_turn("t-old-1", 60),
                mk_turn("t-old-2", 50),
                mk_turn("t-new", 10),
            ])
            .await
            .unwrap();
        store
            .upsert_actions(vec![
                mk_action("a-old-1", 60),
                mk_action("a-old-2", 50),
                mk_action("a-new", 10),
            ])
            .await
            .unwrap();
        store
            .upsert_spans(vec![
                mk_span("s-old-1", 60),
                mk_span("s-old-2", 50),
                mk_span("s-new", 10),
            ])
            .await
            .unwrap();

        let cfg = RetentionConfig::from_state_dir(state_dir.clone(), 45);

        // 1a. Missing retention_run_manager.json: fails safe to dry run (counts 66, deletes 0).
        let no_mgr = run_retention_once_at(&store, &cfg, base_now())
            .await
            .unwrap();
        assert!(no_mgr.succeeded);
        assert!(no_mgr.dry_run);
        assert_eq!(no_mgr.total_rows, 66);
        assert_eq!(
            store
                .list_recent_events(RecentEventsFilter {
                    limit: 100,
                    ..Default::default()
                })
                .await
                .unwrap()
                .len(),
            61
        );

        // 1b. Corrupt/invalid JSON manager file also fails safe to dry run (C60).
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::write(cfg.manager_record_path(), "{not valid json").unwrap();
        let bad_json = run_retention_once_at(&store, &cfg, base_now())
            .await
            .unwrap();
        assert!(bad_json.succeeded);
        assert!(bad_json.dry_run);
        assert_eq!(bad_json.total_rows, 66);

        // 1c. Manager file missing `activity_events` entry or holding numeric timestamp fails safe
        //     to dry run (C60, C61e).
        write_json_atomically(
            cfg.manager_record_path(),
            &json!({
                "record_version": 1,
                "owner": "manager",
                "group_active_since": { "other_group": format_utc_iso(base_now() - ChronoDuration::days(10)) }
            }),
        )
        .unwrap();
        let missing_group = run_retention_once_at(&store, &cfg, base_now())
            .await
            .unwrap();
        assert!(missing_group.dry_run);
        assert_eq!(missing_group.total_rows, 66);

        write_json_atomically(
            cfg.manager_record_path(),
            &json!({
                "record_version": 1,
                "owner": "manager",
                "group_active_since": { "activity_events": 1700000000 }
            }),
        )
        .unwrap();
        let numeric_anchor = run_retention_once_at(&store, &cfg, base_now())
            .await
            .unwrap();
        assert!(numeric_anchor.dry_run);
        assert_eq!(numeric_anchor.total_rows, 66);

        // 2. Write valid manager grace anchor at base_now(); 1 day later is still in 3-day grace.
        let expected_deletes_from = format_utc_iso(base_now() + ChronoDuration::days(3));
        write_json_atomically(
            cfg.manager_record_path(),
            &json!({
                "record_version": 1,
                "owner": "manager",
                "group_active_since": {
                    "activity_events": format_utc_iso(base_now())
                }
            }),
        )
        .unwrap();

        let in_grace = run_retention_once_at(&store, &cfg, base_now() + ChronoDuration::days(1))
            .await
            .unwrap();
        assert!(in_grace.dry_run);
        assert_eq!(in_grace.total_rows, 66);
        assert_eq!(
            in_grace.deletes_from.as_deref(),
            Some(expected_deletes_from.as_str())
        );
        // C60: Verify saved record during grace dry run includes deletes_from & group_deletes_from.
        let saved_dry = read_retention_record(cfg.collector_record_path());
        assert_eq!(saved_dry["dry_run"], json!(true));
        assert_eq!(saved_dry["deletes_from"], json!(expected_deletes_from));
        assert_eq!(
            saved_dry["group_deletes_from"]["activity_events"],
            json!(expected_deletes_from)
        );
        assert!(saved_dry["last_success_at"].is_string());

        // 2b. C61d: force_dry_run=true forces a count-only pass even after 3-day grace has elapsed.
        let mut forced_dry_cfg = cfg.clone();
        forced_dry_cfg.force_dry_run = true;
        let forced_dry = run_retention_once_at(
            &store,
            &forced_dry_cfg,
            base_now()
                + ChronoDuration::days(ROW_RETENTION_GRACE_DAYS)
                + ChronoDuration::seconds(5),
        )
        .await
        .unwrap();
        assert!(forced_dry.dry_run);
        assert_eq!(forced_dry.total_rows, 66);

        // 3. After 3 full days + 5s: prunes 60 events + 2 turns + 2 actions + 2 spans (66 total)
        //    and reclaims SQLite pages via incremental_vacuum (C60).
        let live = run_retention_once_at(
            &store,
            &cfg,
            base_now()
                + ChronoDuration::days(ROW_RETENTION_GRACE_DAYS)
                + ChronoDuration::seconds(5),
        )
        .await
        .unwrap();
        assert!(live.succeeded);
        assert!(!live.dry_run);
        assert_eq!(live.total_rows, 66);
        assert!(
            live.vacuum_pages_reclaimed > 0,
            "expected incremental_vacuum to reclaim pages after deleting 60 x 2KiB rows"
        );
        for outcome in &live.outcomes {
            let expected = if outcome.table == "activity_events" {
                60
            } else {
                2
            };
            assert_eq!(
                outcome.rows, expected,
                "expected {expected} pruned in {}",
                outcome.table
            );
            assert!(!outcome.failed && !outcome.skipped);
        }

        // Verify recent rows survived in all 4 tables and run record has exact Python-compatible keys.
        let remaining_events = store
            .list_recent_events(RecentEventsFilter {
                limit: 10,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(remaining_events.len(), 1);
        assert_eq!(remaining_events[0].activity_event_id, "e-new");
        assert_eq!(
            store
                .list_spans_for_trace("tr-s-new".into())
                .await
                .unwrap()
                .len(),
            1
        );
        assert!(
            store
                .list_spans_for_trace("tr-s-old-1".into())
                .await
                .unwrap()
                .is_empty()
        );

        let saved = read_retention_record(cfg.collector_record_path());
        assert_eq!(saved["record_version"], json!(1));
        assert_eq!(saved["owner"], json!("activity_collector"));
        assert!(saved["last_success_at"].is_string());
        assert_eq!(saved["dry_run"], json!(false));
        assert_eq!(saved["rules"]["activity_events"]["rows"], json!(60));
        assert_eq!(saved["rules"]["telemetry_turns"]["rows"], json!(2));
        assert_eq!(saved["rules"]["telemetry_actions"]["rows"], json!(2));
        assert_eq!(saved["rules"]["telemetry_spans"]["rows"], json!(2));

        // 4. Disabled mode (0 days): skips deletion even on 200-day-old data and records success.
        store
            .upsert_activity_events(vec![mk_event("e-ancient", 200, 99)])
            .await
            .unwrap();
        let disabled_cfg = RetentionConfig::from_state_dir(state_dir, 0);
        let disabled_at = base_now() + ChronoDuration::days(ROW_RETENTION_GRACE_DAYS + 1);
        let disabled_res = run_retention_once_at(&store, &disabled_cfg, disabled_at)
            .await
            .unwrap();
        assert!(disabled_res.succeeded);
        assert_eq!(disabled_res.total_rows, 0);
        assert!(disabled_res.outcomes.iter().all(|o| o.skipped));
        // C60: Verify disabled pass saved record still shows last_success_at, dry_run=false, skipped=true.
        let saved_disabled = read_retention_record(disabled_cfg.collector_record_path());
        assert_eq!(
            saved_disabled["last_success_at"],
            json!(format_utc_iso(disabled_at))
        );
        assert_eq!(saved_disabled["dry_run"], json!(false));
        assert_eq!(
            saved_disabled["rules"]["activity_events"]["skipped"],
            json!(true)
        );
        assert_eq!(
            store
                .list_recent_events(RecentEventsFilter {
                    limit: 10,
                    ..Default::default()
                })
                .await
                .unwrap()
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn retention_ensure_record_runtime_paths_single_flight_budget_and_loop() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("budget.db");
        let state_dir = dir.path().join("state");
        let store = TelemetryStore::open_rw(&ResolvedStorageConfig::Sqlite {
            path: db_path.clone(),
        })
        .await
        .unwrap();

        // C59: RetentionConfig::from_runtime honors explicit manifest paths instead of rebuilding
        // from state_dir.
        let custom_record = dir.path().join("custom/collector_ret.json");
        let custom_manager = dir.path().join("custom/manager_ret.json");
        let runtime_cfg = CollectorRuntimeConfig {
            manifest: crate::config::ActivityCollectorRuntimeManifestV1 {
                schema_version: 1,
                service: "activity_collector".into(),
                source_config_schema_version: 1,
                source_config_sha256: "a".repeat(64),
                content_sha256: "b".repeat(64),
                team_id: "team_ret".into(),
                bind_host: "127.0.0.1".into(),
                bind_port: 8787,
                user_url_path: "/user".into(),
                admin_url_path: "/admin".into(),
                otel_trace_base_url: None,
                batch_max_events: 500,
                storage: crate::config::RuntimeStorageManifestV1 {
                    backend: crate::config::StorageBackend::Sqlite,
                    sqlite_path: Some(db_path.to_string_lossy().into_owned()),
                    postgres_dsn: None,
                },
                user_token: crate::config::RuntimeSecretReferenceV1::for_env("USER_TOK"),
                admin_token: crate::config::RuntimeSecretReferenceV1::for_env("ADMIN_TOK"),
                ingest_token: crate::config::RuntimeSecretReferenceV1::for_env("INGEST_TOK"),
                agent_query_token: None,
                state_dir: Some(state_dir.to_string_lossy().into_owned()),
                retention_record_path: Some(custom_record.to_string_lossy().into_owned()),
                retention_grace_state_path: Some(custom_manager.to_string_lossy().into_owned()),
                activity_events_days: 30,
                preview_max_chars: 512,
                debug_preview_enabled: false,
                debug_preview_max_chars: 4096,
                otlp_ingest_enabled: false,
            },
            storage: ResolvedStorageConfig::Sqlite {
                path: db_path.clone(),
            },
            user_token: "u".into(),
            admin_token: "a".into(),
            ingest_token: "i".into(),
            agent_query_token: None,
        };
        let from_rt = RetentionConfig::from_runtime(&runtime_cfg).unwrap();
        assert_eq!(from_rt.collector_record_path(), custom_record.as_path());
        assert_eq!(from_rt.manager_record_path(), custom_manager.as_path());
        assert_eq!(from_rt.activity_events_days, 30);

        let events: Vec<TaskActivityEvent> = (0..6)
            .map(|i| mk_event(&format!("e-old-{i}"), 60 + i, i + 1))
            .collect();
        store.upsert_activity_events(events).await.unwrap();

        let mut cfg = RetentionConfig::from_state_dir(state_dir.clone(), 45);
        write_json_atomically(
            cfg.manager_record_path(),
            &json!({
                "record_version": 1,
                "owner": "manager",
                "group_active_since": { "activity_events": format_utc_iso(base_now() - ChronoDuration::days(10)) }
            }),
        )
        .unwrap();

        // C59: ensure_retention_record creates the record when missing with Python keys, and
        // leaves an existing record untouched.
        let t0 = base_now() - ChronoDuration::hours(2);
        ensure_retention_record(&cfg, t0);
        let ensured = read_retention_record(cfg.collector_record_path());
        assert_eq!(ensured["record_version"], json!(1));
        assert_eq!(ensured["owner"], json!("activity_collector"));
        assert_eq!(ensured["first_recorded_at"], json!(format_utc_iso(t0)));
        assert_eq!(ensured["last_run_at"], Value::Null);
        assert_eq!(ensured["last_success_at"], Value::Null);

        ensure_retention_record(&cfg, base_now());
        let ensured_again = read_retention_record(cfg.collector_record_path());
        assert_eq!(ensured_again, ensured);

        // 1. Holding the OS file lock makes a concurrent pass skip cleanly without deleting AND
        //    without modifying the existing record (C59).
        let lock_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(cfg.sqlite_lock_path())
            .unwrap();
        lock_file.try_lock().unwrap();
        let locked_res = run_retention_once_at(&store, &cfg, base_now())
            .await
            .unwrap();
        assert!(locked_res.skipped_due_to_lock);
        assert_eq!(locked_res.total_rows, 0);
        assert_eq!(read_retention_record(cfg.collector_record_path()), ensured);
        lock_file.unlock().unwrap();
        drop(lock_file);

        // 2. Zero time budget with batch_size=2 deletes one batch of 2 rows and flags more_remaining.
        cfg.batch_size = 2;
        cfg.time_budget = Duration::ZERO;
        let partial = run_retention_once_at(&store, &cfg, base_now())
            .await
            .unwrap();
        assert!(partial.succeeded);
        assert_eq!(partial.total_rows, 2);
        assert!(partial.any_more_remaining);
        assert_eq!(
            store
                .list_recent_events(RecentEventsFilter {
                    limit: 10,
                    ..Default::default()
                })
                .await
                .unwrap()
                .len(),
            4
        );

        // 2b. Pre-set shutdown stops before deleting any batch and flags more_remaining (C73, C77(4)).
        let (stop_tx, stop_rx) = tokio::sync::watch::channel(true);
        let _keep_tx = stop_tx;
        cfg.time_budget = DEFAULT_TIME_BUDGET;
        let stopped_pass =
            run_retention_once_at_with_shutdown(&store, &cfg, base_now(), Some(&stop_rx))
                .await
                .unwrap();
        assert!(stopped_pass.succeeded);
        assert_eq!(stopped_pass.total_rows, 0);
        assert!(stopped_pass.any_more_remaining);
        assert_eq!(
            store
                .list_recent_events(RecentEventsFilter {
                    limit: 10,
                    ..Default::default()
                })
                .await
                .unwrap()
                .len(),
            4
        );

        // 3. Background loop runs and exits cleanly on shutdown signal.
        let (tx, rx) = tokio::sync::watch::channel(false);
        let loop_store = store.clone();
        let loop_cfg = RetentionConfig::from_state_dir(state_dir, 45);
        let handle = tokio::spawn(run_retention_loop(
            loop_store,
            loop_cfg,
            Duration::from_secs(3600),
            rx,
        ));
        tokio::time::sleep(Duration::from_millis(50)).await;
        tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("retention loop must exit promptly on shutdown")
            .unwrap();
    }

    #[tokio::test]
    async fn f5_force_dry_run_does_not_overwrite_live_retention_record() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("f5_ret.db");
        let state_dir = dir.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        let store = TelemetryStore::Sqlite(
            crate::storage::sqlite::SqliteStore::open_rw(&db_path)
                .await
                .unwrap(),
        );

        let now = Utc::now();
        let four_days_ago = format_utc_iso(now - ChronoDuration::days(4));
        write_json_atomically(
            &state_dir.join(MANAGER_RECORD_FILENAME),
            &serde_json::json!({
                "record_version": 1,
                "owner": "manager",
                "active_since": four_days_ago,
                "group_active_since": { "activity_events": four_days_ago }
            }),
        )
        .unwrap();

        let live_cfg = RetentionConfig::from_state_dir(state_dir.clone(), 45);
        let live_res = run_retention_once(&store, &live_cfg).await.unwrap();
        assert!(!live_res.dry_run);
        let before_raw = std::fs::read_to_string(live_cfg.collector_record_path()).unwrap();
        let before_json: Value = serde_json::from_str(&before_raw).unwrap();
        assert_eq!(before_json["dry_run"], Value::Bool(false));

        // Manual --dry-run must report dry_run=true without overwriting the persisted live record.
        let mut dry_cfg = RetentionConfig::from_state_dir(state_dir, 45);
        dry_cfg.force_dry_run = true;
        let dry_res = run_retention_once(&store, &dry_cfg).await.unwrap();
        assert!(dry_res.dry_run);
        let after_raw = std::fs::read_to_string(dry_cfg.collector_record_path()).unwrap();
        assert_eq!(after_raw, before_raw);
    }
}

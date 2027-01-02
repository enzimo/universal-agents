//! SQLite WAL storage implementation running off Tokio worker threads via `spawn_blocking`.
//!
//! Architecture & durability notes (C11, C20, C21, C22, C23):
//! - One serialized writer connection + a bounded read-only WAL reader pool (4 connections).
//!   Reader connections and semaphore permits are returned **inside** the `spawn_blocking`
//!   closure so abandoned/timed-out HTTP futures can never leak connections (C20), and panics
//!   recover/replace connections rather than poisoning the store.
//! - On a freshly created database (`page_count == 0`), `PRAGMA auto_vacuum = INCREMENTAL` is
//!   set **before** switching `journal_mode = WAL` so `PRAGMA incremental_vacuum` actually
//!   reclaims freelist pages after retention deletes (C22).
//! - Deliberate durability policy (C22): `PRAGMA synchronous = NORMAL` +
//!   `PRAGMA journal_size_limit = 67108864` (64 MiB). Telemetry is best-effort observability
//!   rather than authoritative transactional state, so WAL `NORMAL` avoids per-batch fsync
//!   stalls under bursty agent ingest while capping WAL file growth on disk.
//! - Schema setup and 0.9/0.10 additive column upgrades run inside one `BEGIN IMMEDIATE`
//!   transaction so concurrent first openers serialize cleanly without `duplicate column name`
//!   races (C23).
//! - Online hot backup uses single-step `Backup::step(-1)` inside a bounded busy/locked retry
//!   loop (so concurrent WAL writers never restart/starve the copy), writes to a `0600` temp
//!   file, verifies `PRAGMA integrity_check`, syncs file + parent dir, and renames atomically
//!   (C21).

use crate::models::{
    ActionPhase, Checked, TaskActivityEvent, TelemetryActionEvent, TelemetryScope, TelemetrySpan,
    TelemetryTurnRecord, UsageStatus, VisibilityScope,
};
use crate::storage::{
    ACTIVITY_EVENT_COLUMNS, ActivityCollectorHealth, DelegationChildRow, LeadProgressQuery,
    REQUIRED_TELEMETRY_TABLES, RawActivityRow, RecentEventsFilter, RetentionTable,
    RootDelegationSummary, SqlActionAggregation, SqlDialect, SqlFailoverPair, SqlSpanCounts,
    SqlToolDenialOpRow, SqlToolErrorKindRow, SqlToolOutcomeRow, SqlUsageAggregation,
    SqlUsageGroupRow, SqliteDiagnostics, StorageError, TableRowCounts, TelemetryQueryFilter,
    TelemetryVisibilityFilter, TraceStamp, TraceStampLookup, UsageGroupBy,
    aggregate_root_delegations, canonical_schema_sql, decide_span_stamp, parse_span_json_fields,
    plan_retroactive_update, reconstruct_activity_event,
};
use rusqlite::backup::Backup;
use rusqlite::types::Value as SqlValue;
use rusqlite::{
    Connection, ErrorCode, OpenFlags, OptionalExtension, Transaction, TransactionBehavior,
    params_from_iter,
};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

const SQLITE_READER_POOL_SIZE: usize = 4;
const SQLITE_BUSY_TIMEOUT_MS: u64 = 5_000;
const SQLITE_JOURNAL_SIZE_LIMIT_BYTES: i64 = 64 * 1024 * 1024;
const WAL_SWITCH_MAX_ATTEMPTS: usize = 25;
const WAL_SWITCH_MAX_ELAPSED: Duration = Duration::from_secs(15);
const BACKUP_MAX_ATTEMPTS: usize = 20;
const BACKUP_RETRY_BACKOFF_MS: u64 = 25;

const SELECT_EVENT_COLUMNS: &str = "activity_event_id, created_at, sequence, team_id, \
    manager_agent_id, manager_name, top_level_task_id, task_id, parent_task_id, \
    objective_id, objective_title, correlation_id, conversation_id, session_key, \
    agent_id, agent_name, named_agent_type, activity_type, stage, summary, detail, \
    user_visible, trace_id, span_id, details_json, full_event_json";

struct ReaderPool {
    db_path: PathBuf,
    semaphore: Arc<Semaphore>,
    conns: Arc<Mutex<Vec<Connection>>>,
}

impl ReaderPool {
    fn open(path: &Path, size: usize) -> Result<Self, StorageError> {
        let mut conns = Vec::with_capacity(size);
        for _ in 0..size {
            conns.push(open_readonly_conn(path)?);
        }
        Ok(Self {
            db_path: path.to_path_buf(),
            semaphore: Arc::new(Semaphore::new(size)),
            conns: Arc::new(Mutex::new(conns)),
        })
    }

    /// Execute `func` on a pooled read-only connection inside `spawn_blocking`.
    ///
    /// Both the connection and the owned semaphore permit live inside the blocking closure so
    /// dropping the awaiting future (e.g. client disconnect or timeout) NEVER leaks a connection
    /// or desynchronizes permits from available connections (C20). Panics inside `func` are
    /// caught, logged, and the connection is replaced so pool capacity stays intact.
    async fn with_conn<T, F>(&self, func: F) -> Result<T, StorageError>
    where
        T: Send + 'static,
        F: FnOnce(&Connection) -> Result<T, StorageError> + Send + 'static,
    {
        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|err| StorageError::Database(format!("reader pool closed: {err}")))?;
        let conns = Arc::clone(&self.conns);
        let db_path = self.db_path.clone();

        let conn = {
            let mut guard = conns
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.pop()
        };

        let res = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let conn = match conn {
                Some(c) => c,
                None => open_readonly_conn(&db_path)?,
            };
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| func(&conn)));
            match outcome {
                Ok(result) => {
                    let mut guard = conns
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.push(conn);
                    result
                }
                Err(_) => {
                    tracing::error!(
                        event = "sqlite_reader_panic",
                        path = %db_path.display(),
                        "SQLite reader closure panicked; replacing connection"
                    );
                    drop(conn);
                    if let Ok(replacement) = open_readonly_conn(&db_path) {
                        let mut guard = conns
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        guard.push(replacement);
                    }
                    Err(StorageError::Database("SQLite reader task panicked".into()))
                }
            }
        })
        .await;

        match res {
            Ok(inner) => inner,
            Err(join_err) => Err(StorageError::Database(format!(
                "SQLite reader task failed: {join_err}"
            ))),
        }
    }
}

/// Async SQLite WAL telemetry store (one serialized writer + bounded reader pool).
#[derive(Clone)]
pub struct SqliteStore {
    db_path: PathBuf,
    writer: Option<Arc<Mutex<Connection>>>,
    readers: Arc<ReaderPool>,
}

fn map_sql_err(err: rusqlite::Error) -> StorageError {
    if is_sqlite_retryable_lock(&err) {
        // C78: Map SQLITE_BUSY / SQLITE_LOCKED to Unavailable so HTTP responds 503 (retryable).
        return StorageError::Unavailable(err.to_string());
    }
    StorageError::Database(err.to_string())
}

/// Ensure WAL mode is active, skipping the switch if already WAL and retrying bounded
/// Busy/Locked races during concurrent first opens of a non-WAL file (C29, C36).
fn ensure_wal_mode(conn: &Connection, path: &Path) -> Result<(), StorageError> {
    ensure_wal_mode_with_limit(conn, path, WAL_SWITCH_MAX_ELAPSED)
}

/// Bounded by both attempt count and `max_elapsed` wall time so a held rollback-journal read
/// transaction fails cleanly instead of hanging for minutes (C36, C41).
fn ensure_wal_mode_with_limit(
    conn: &Connection,
    path: &Path,
    max_elapsed: Duration,
) -> Result<(), StorageError> {
    let current: String = conn
        .query_row("PRAGMA journal_mode;", [], |row| row.get(0))
        .map_err(map_sql_err)?;
    if current.eq_ignore_ascii_case("wal") {
        return Ok(());
    }
    let started = Instant::now();
    let mut warned_retrying = false;
    let mut attempts_run = 0usize;
    let mut last_mode = current;
    let mut last_err: Option<rusqlite::Error> = None;

    for attempt in 1..=WAL_SWITCH_MAX_ATTEMPTS {
        attempts_run = attempt;
        if attempt > 1
            && let Ok(mode) =
                conn.query_row("PRAGMA journal_mode;", [], |row| row.get::<_, String>(0))
            && mode.eq_ignore_ascii_case("wal")
        {
            return Ok(());
        }
        match conn.query_row("PRAGMA journal_mode = WAL;", [], |row| {
            row.get::<_, String>(0)
        }) {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(()),
            Ok(mode) => {
                if !warned_retrying {
                    tracing::warn!(
                        event = "sqlite_wal_switch_retrying",
                        path = %path.display(),
                        journal_mode = %mode,
                        "SQLite database has not switched to WAL mode yet; retrying"
                    );
                    warned_retrying = true;
                }
                last_mode = mode;
                last_err = None;
            }
            Err(err) if is_sqlite_retryable_lock(&err) => {
                if !warned_retrying {
                    tracing::warn!(
                        event = "sqlite_wal_switch_retrying",
                        path = %path.display(),
                        error = %err,
                        "SQLite WAL switch busy/locked by another connection; retrying"
                    );
                    warned_retrying = true;
                }
                last_err = Some(err);
            }
            Err(err) => {
                tracing::error!(
                    event = "sqlite_wal_switch_failed",
                    path = %path.display(),
                    error = %err,
                    "Failed to switch SQLite database to WAL mode"
                );
                return Err(map_sql_err(err));
            }
        }
        if started.elapsed() >= max_elapsed {
            break;
        }
        let delay_ms = (attempt as u64 * 10).min(200);
        std::thread::sleep(Duration::from_millis(delay_ms));
    }
    tracing::error!(
        event = "sqlite_wal_switch_failed",
        path = %path.display(),
        journal_mode = %last_mode,
        attempts = attempts_run,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "SQLite database did not enter WAL mode within bounded retries"
    );
    match last_err {
        Some(err) => Err(StorageError::Database(format!(
            "Could not enable SQLite WAL mode after {attempts_run} attempts ({} ms): {err}",
            started.elapsed().as_millis()
        ))),
        None => Err(StorageError::Database(format!(
            "SQLite database at '{}' remained in journal_mode='{last_mode}' instead of WAL.",
            path.display()
        ))),
    }
}

fn open_rw_conn(path: &Path) -> Result<Connection, StorageError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|err| StorageError::Io(format!("{}: {err}", parent.display())))?;
    }
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(map_sql_err)?;
    conn.busy_timeout(Duration::from_millis(SQLITE_BUSY_TIMEOUT_MS))
        .map_err(map_sql_err)?;

    // C22: Set auto_vacuum = INCREMENTAL *before* switching to WAL on a brand-new database
    // (page_count == 0), because journal_mode = WAL writes page 1 and locks in auto_vacuum=0.
    let page_count: i64 = conn
        .query_row("PRAGMA page_count;", [], |row| row.get(0))
        .map_err(map_sql_err)?;
    if page_count == 0 {
        conn.execute_batch("PRAGMA auto_vacuum = INCREMENTAL;")
            .map_err(map_sql_err)?;
    }

    ensure_wal_mode(&conn, path)?;
    conn.execute_batch(&format!(
        "PRAGMA synchronous = NORMAL;
         PRAGMA journal_size_limit = {SQLITE_JOURNAL_SIZE_LIMIT_BYTES};
         PRAGMA foreign_keys = ON;"
    ))
    .map_err(map_sql_err)?;

    let auto_vacuum: i64 = conn
        .query_row("PRAGMA auto_vacuum;", [], |row| row.get(0))
        .map_err(map_sql_err)?;
    if auto_vacuum == 0 {
        tracing::warn!(
            event = "sqlite_auto_vacuum_disabled",
            path = %path.display(),
            auto_vacuum = auto_vacuum,
            "SQLite auto_vacuum is disabled on this existing database; start the instance through the launcher once so database preparation converts it for incremental page reclamation."
        );
    }

    Ok(conn)
}

fn open_readonly_conn(path: &Path) -> Result<Connection, StorageError> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .map_err(map_sql_err)?;
    conn.busy_timeout(Duration::from_millis(SQLITE_BUSY_TIMEOUT_MS))
        .map_err(map_sql_err)?;
    conn.execute_batch("PRAGMA query_only = ON;")
        .map_err(map_sql_err)?;
    Ok(conn)
}

/// Initialize or upgrade schema atomically inside one `BEGIN IMMEDIATE` transaction so
/// concurrent first openers of a 0.9/0.10 database serialize cleanly without duplicate-column
/// errors (C23).
fn init_sqlite_schema(conn: &mut Connection) -> Result<(), StorageError> {
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(map_sql_err)?;

    let activity_exists: bool = tx
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'activity_events' LIMIT 1",
            [],
            |_| Ok(()),
        )
        .optional()
        .map_err(map_sql_err)?
        .is_some();
    if activity_exists {
        ensure_sqlite_activity_columns(&tx)?;
    }

    tx.execute_batch(&canonical_schema_sql(SqlDialect::Sqlite))
        .map_err(map_sql_err)?;

    ensure_sqlite_activity_columns(&tx)?;
    seed_telemetry_seq(&tx)?;
    tx.commit().map_err(map_sql_err)?;
    Ok(())
}

fn ensure_sqlite_activity_columns(conn: &Connection) -> Result<(), StorageError> {
    let existing: HashSet<String> = {
        let mut stmt = conn
            .prepare("PRAGMA table_info(activity_events)")
            .map_err(map_sql_err)?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(map_sql_err)?;
        let mut set = HashSet::new();
        for name in rows {
            set.insert(name.map_err(map_sql_err)?);
        }
        set
    };
    for (col_name, col_type) in ACTIVITY_EVENT_COLUMNS {
        if !existing.contains(*col_name) {
            let alter = format!("ALTER TABLE activity_events ADD COLUMN {col_name} {col_type}");
            conn.execute(&alter, []).map_err(map_sql_err)?;
            tracing::info!(
                event = "storage_column_added",
                table = "activity_events",
                column = *col_name,
                column_type = *col_type,
                "Added missing column to activity_events during schema setup"
            );
        }
    }
    Ok(())
}

/// Seed `telemetry_seq` from the maximum `ingest_seq` across ALL four tables + existing counter
/// so restoring from backup can never hand out an already-used sequence number (C07).
fn seed_telemetry_seq(conn: &Connection) -> Result<(), StorageError> {
    let max_seq: i64 = conn
        .query_row(
            "SELECT MAX(v) FROM (
                SELECT COALESCE(MAX(ingest_seq), 0) AS v FROM activity_events
                UNION ALL
                SELECT COALESCE(MAX(ingest_seq), 0) AS v FROM telemetry_turns
                UNION ALL
                SELECT COALESCE(MAX(ingest_seq), 0) AS v FROM telemetry_actions
                UNION ALL
                SELECT COALESCE(MAX(ingest_seq), 0) AS v FROM telemetry_spans
                UNION ALL
                SELECT COALESCE(MAX(current_seq), 0) AS v FROM telemetry_seq
            )",
            [],
            |row| row.get(0),
        )
        .map_err(map_sql_err)?;
    conn.execute(
        "INSERT INTO telemetry_seq (id, current_seq) VALUES (1, ?1)
         ON CONFLICT(id) DO UPDATE SET current_seq = MAX(current_seq, excluded.current_seq)",
        [max_seq],
    )
    .map_err(map_sql_err)?;
    Ok(())
}

fn verify_readonly_schema(conn: &Connection) -> Result<(), StorageError> {
    let existing_tables: HashSet<String> = {
        let mut stmt = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table'")
            .map_err(map_sql_err)?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(map_sql_err)?;
        let mut set = HashSet::new();
        for name in rows {
            set.insert(name.map_err(map_sql_err)?);
        }
        set
    };
    let missing: Vec<&str> = REQUIRED_TELEMETRY_TABLES
        .iter()
        .copied()
        .filter(|tbl| !existing_tables.contains(*tbl))
        .collect();
    if !missing.is_empty() {
        return Err(StorageError::SchemaTooOld(format!(
            "Missing required telemetry tables ({}). Start `ua-telemetry serve` once to initialize or upgrade the database.",
            missing.join(", ")
        )));
    }
    let has_ingest_seq: bool = {
        let mut stmt = conn
            .prepare("PRAGMA table_info(activity_events)")
            .map_err(map_sql_err)?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(map_sql_err)?;
        let mut found = false;
        for name in rows {
            if name.map_err(map_sql_err)? == "ingest_seq" {
                found = true;
                break;
            }
        }
        found
    };
    if !has_ingest_seq {
        return Err(StorageError::SchemaTooOld(
            "activity_events is missing column ingest_seq. Start `ua-telemetry serve` once to upgrade this database in place.".into(),
        ));
    }
    Ok(())
}

fn next_ingest_seq(tx: &Transaction<'_>) -> Result<i64, StorageError> {
    tx.query_row(
        "UPDATE telemetry_seq SET current_seq = current_seq + 1 WHERE id = 1 RETURNING current_seq",
        [],
        |row| row.get(0),
    )
    .map_err(map_sql_err)
}

fn raw_row_from_sqlite(row: &rusqlite::Row<'_>) -> Result<RawActivityRow, rusqlite::Error> {
    Ok(RawActivityRow {
        activity_event_id: row.get(0)?,
        created_at: row.get(1)?,
        sequence: row.get(2)?,
        team_id: row.get(3)?,
        manager_agent_id: row.get(4)?,
        manager_name: row.get(5)?,
        top_level_task_id: row.get(6)?,
        task_id: row.get(7)?,
        parent_task_id: row.get(8)?,
        objective_id: row.get(9)?,
        objective_title: row.get(10)?,
        correlation_id: row.get(11)?,
        conversation_id: row.get(12)?,
        session_key: row.get(13)?,
        agent_id: row.get(14)?,
        agent_name: row.get(15)?,
        named_agent_type: row.get(16)?,
        activity_type: row.get(17)?,
        stage: row.get(18)?,
        summary: row.get(19)?,
        detail: row.get(20)?,
        user_visible: row.get(21)?,
        trace_id: row.get(22)?,
        span_id: row.get(23)?,
        details_json: row.get(24)?,
        full_event_json: row.get(25)?,
    })
}

/// Inspect existing stamped spans on `trace_id` via two small covering-index `LIMIT 2` queries,
/// cached once per trace per batch (C27, C31, C34, C40).
/// A missing `team_id` says nothing: returns `Unanimous` when all stamped spans agree on
/// `(visibility_scope, owner_canonical_user_id)` and name at most one distinct `team_id`;
/// returns `Conflict` (fail-closed) otherwise.
fn lookup_trace_stamp(
    tx: &Transaction<'_>,
    trace_id: &str,
) -> Result<TraceStampLookup, StorageError> {
    let mut scope_stmt = tx
        .prepare(
            "SELECT DISTINCT visibility_scope, owner_canonical_user_id
             FROM telemetry_spans
             WHERE trace_id = ?1 AND visibility_scope != 'private_unowned'
             LIMIT 2",
        )
        .map_err(map_sql_err)?;
    let scope_rows = scope_stmt
        .query_map([trace_id], |row| {
            let vis_raw: String = row.get(0)?;
            let owner: Option<String> = row.get(1)?;
            Ok((VisibilityScope::from_db_str(&vis_raw), owner))
        })
        .map_err(map_sql_err)?;

    let mut scopes: Vec<(VisibilityScope, Option<String>)> = Vec::with_capacity(2);
    for row in scope_rows {
        scopes.push(row.map_err(map_sql_err)?);
    }
    let (visibility, owner) = match scopes.len() {
        0 => return Ok(TraceStampLookup::None),
        1 => scopes.pop().expect("len 1"),
        _ => return Ok(TraceStampLookup::Conflict),
    };

    let mut team_stmt = tx
        .prepare(
            "SELECT DISTINCT team_id
             FROM telemetry_spans
             WHERE trace_id = ?1 AND visibility_scope != 'private_unowned' AND team_id IS NOT NULL
             LIMIT 2",
        )
        .map_err(map_sql_err)?;
    let team_rows = team_stmt
        .query_map([trace_id], |row| row.get::<_, String>(0))
        .map_err(map_sql_err)?;

    let mut teams: Vec<String> = Vec::with_capacity(2);
    for row in team_rows {
        teams.push(row.map_err(map_sql_err)?);
    }
    match teams.len() {
        0 => Ok(TraceStampLookup::Unanimous(TraceStamp {
            visibility,
            owner,
            team_id: None,
        })),
        1 => Ok(TraceStampLookup::Unanimous(TraceStamp {
            visibility,
            owner,
            team_id: Some(teams.pop().expect("len 1")),
        })),
        _ => Ok(TraceStampLookup::Conflict),
    }
}

fn cleanup_temp_sqlite_files(tmp_path: &Path) {
    let _ = std::fs::remove_file(tmp_path);
    let base = tmp_path.as_os_str();
    for suffix in ["-journal", "-wal", "-shm"] {
        let mut companion = base.to_os_string();
        companion.push(suffix);
        let _ = std::fs::remove_file(PathBuf::from(companion));
    }
}

fn create_private_temp_file(path: &Path) -> Result<(), StorageError> {
    let mut opts = std::fs::OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
        .map_err(|err| StorageError::Io(format!("{}: {err}", path.display())))?;
    Ok(())
}

fn is_sqlite_retryable_lock(err: &rusqlite::Error) -> bool {
    matches!(
        err.sqlite_error_code(),
        Some(ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
    )
}

impl SqliteStore {
    /// Open SQLite database read-write, enable WAL + incremental vacuum, and run idempotent
    /// schema setup/upgrade inside `BEGIN IMMEDIATE`.
    pub async fn open_rw(path: &Path) -> Result<Self, StorageError> {
        let db_path = path.to_path_buf();
        let path_clone = db_path.clone();
        let (writer_conn, readers) = tokio::task::spawn_blocking(move || {
            let mut writer = open_rw_conn(&path_clone)?;
            init_sqlite_schema(&mut writer)?;
            let readers = ReaderPool::open(&path_clone, SQLITE_READER_POOL_SIZE)?;
            Ok::<_, StorageError>((writer, readers))
        })
        .await
        .map_err(|err| StorageError::Database(format!("SQLite open task failed: {err}")))??;

        Ok(Self {
            db_path,
            writer: Some(Arc::new(Mutex::new(writer_conn))),
            readers: Arc::new(readers),
        })
    }

    /// Open SQLite database read-only WITHOUT running DDL setup or migrations (C11).
    pub async fn open_readonly(path: &Path) -> Result<Self, StorageError> {
        let db_path = path.to_path_buf();
        let path_clone = db_path.clone();
        let readers = tokio::task::spawn_blocking(move || {
            if !path_clone.is_file() {
                return Err(StorageError::Io(format!(
                    "Telemetry database does not exist at '{}'",
                    path_clone.display()
                )));
            }
            let probe = open_readonly_conn(&path_clone)?;
            verify_readonly_schema(&probe)?;
            drop(probe);
            ReaderPool::open(&path_clone, SQLITE_READER_POOL_SIZE)
        })
        .await
        .map_err(|err| StorageError::Database(format!("SQLite readonly open failed: {err}")))??;

        Ok(Self {
            db_path,
            writer: None,
            readers: Arc::new(readers),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Run `func` against the serialized writer connection, recovering from a poisoned mutex or
    /// panicked closure so one failure never freezes ingest permanently (C20).
    async fn with_writer<T, F>(&self, func: F) -> Result<T, StorageError>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T, StorageError> + Send + 'static,
    {
        let writer = self.writer.as_ref().cloned().ok_or_else(|| {
            StorageError::InvalidArgument("write attempted on read-only SQLite store".into())
        })?;
        let db_path = self.db_path.clone();
        tokio::task::spawn_blocking(move || {
            let mut guard = writer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| func(&mut guard))) {
                Ok(result) => result,
                Err(_) => {
                    tracing::error!(
                        event = "sqlite_writer_panic",
                        path = %db_path.display(),
                        "SQLite writer closure panicked; uncommitted transaction rolled back"
                    );
                    Err(StorageError::Database("SQLite writer task panicked".into()))
                }
            }
        })
        .await
        .map_err(|err| StorageError::Database(format!("SQLite writer task failed: {err}")))?
    }

    pub async fn upsert_activity_events(
        &self,
        events: Vec<Checked<TaskActivityEvent>>,
    ) -> Result<usize, StorageError> {
        if events.is_empty() {
            return Ok(0);
        }
        self.with_writer(move |conn| {
            // C78: Use IMMEDIATE so SQLite acquires the write lock up front and applies busy_timeout
            // instead of failing immediately on a DEFERRED read->write upgrade.
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(map_sql_err)?;
            let mut inserted = 0usize;
            for checked in events {
                let event = checked.into_inner();
                let exists: bool = tx
                    .query_row(
                        "SELECT 1 FROM activity_events WHERE activity_event_id = ?1 LIMIT 1",
                        [&event.activity_event_id],
                        |_| Ok(()),
                    )
                    .optional()
                    .map_err(map_sql_err)?
                    .is_some();
                if exists {
                    continue;
                }
                let seq = next_ingest_seq(&tx)?;
                let details_json = serde_json::to_string(&event.details)
                    .map_err(|err| StorageError::Serialization(err.to_string()))?;
                let changed = tx
                    .execute(
                        "INSERT OR IGNORE INTO activity_events (
                            activity_event_id, created_at, sequence, team_id, manager_agent_id,
                            manager_name, top_level_task_id, task_id, parent_task_id, objective_id,
                            objective_title, correlation_id, conversation_id, session_key,
                            agent_id, agent_name, named_agent_type, activity_type, stage, summary,
                            detail, user_visible, trace_id, span_id, details_json, full_event_json,
                            ingest_seq
                        ) VALUES (
                            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
                            ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, '', ?26
                        )",
                        rusqlite::params![
                            event.activity_event_id,
                            event.created_at,
                            event.sequence,
                            event.team_id,
                            event.manager_agent_id,
                            event.manager_name,
                            event.top_level_task_id,
                            event.task_id,
                            event.parent_task_id,
                            event.objective_id,
                            event.objective_title,
                            event.correlation_id,
                            event.conversation_id,
                            event.session_key,
                            event.agent_id,
                            event.agent_name,
                            event.named_agent_type,
                            event.activity_type.as_str(),
                            event.stage.as_str(),
                            event.summary,
                            event.detail,
                            if event.user_visible { 1i64 } else { 0i64 },
                            event.trace_id,
                            event.span_id,
                            details_json,
                            seq,
                        ],
                    )
                    .map_err(map_sql_err)?;
                if changed > 0 {
                    inserted += 1;
                }
            }
            tx.commit().map_err(map_sql_err)?;
            Ok(inserted)
        })
        .await
    }

    pub async fn list_recent_events(
        &self,
        filter: RecentEventsFilter,
    ) -> Result<Vec<TaskActivityEvent>, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let mut sql =
                    format!("SELECT {SELECT_EVENT_COLUMNS} FROM activity_events WHERE 1=1");
                let mut params: Vec<SqlValue> = Vec::new();
                if let Some(team_id) = filter.team_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND team_id = ?");
                    params.push(SqlValue::Text(team_id));
                }
                if let Some(uv) = filter.user_visible {
                    sql.push_str(" AND user_visible = ?");
                    params.push(SqlValue::Integer(if uv { 1 } else { 0 }));
                }
                if let Some(top_id) = filter.top_level_task_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND top_level_task_id = ?");
                    params.push(SqlValue::Text(top_id));
                }
                if let Some(task_id) = filter.task_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND task_id = ?");
                    params.push(SqlValue::Text(task_id));
                }
                let task_ids: Vec<String> = filter
                    .task_ids
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !task_ids.is_empty() {
                    let placeholders = vec!["?"; task_ids.len()].join(", ");
                    sql.push_str(&format!(
                        " AND (task_id IN ({placeholders}) OR top_level_task_id IN ({placeholders}))"
                    ));
                    for val in &task_ids {
                        params.push(SqlValue::Text(val.clone()));
                    }
                    for val in task_ids {
                        params.push(SqlValue::Text(val));
                    }
                }
                if let Some(conv_id) = filter.conversation_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND conversation_id = ?");
                    params.push(SqlValue::Text(conv_id));
                }
                if let Some(obj_id) = filter.objective_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND objective_id = ?");
                    params.push(SqlValue::Text(obj_id));
                }
                if let Some(agent_id) = filter.agent_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND agent_id = ?");
                    params.push(SqlValue::Text(agent_id));
                }
                if let Some(since) = filter.since.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at >= ?");
                    params.push(SqlValue::Text(since));
                }
                if let Some(until) = filter.until.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at <= ?");
                    params.push(SqlValue::Text(until));
                }
                let excluded: Vec<String> = filter
                    .exclude_activity_types
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !excluded.is_empty() {
                    let placeholders = vec!["?"; excluded.len()].join(", ");
                    sql.push_str(&format!(" AND activity_type NOT IN ({placeholders})"));
                    for val in excluded {
                        params.push(SqlValue::Text(val));
                    }
                }
                if let Some(through_seq) = filter.through_sequence {
                    // C07 + C28: include pre-upgrade NULL rows while keeping ingest_seq indexable.
                    sql.push_str(" AND (ingest_seq IS NULL OR ingest_seq <= ?)");
                    params.push(SqlValue::Integer(through_seq));
                }
                sql.push_str(" ORDER BY created_at DESC, sequence DESC LIMIT ?");
                params.push(SqlValue::Integer(filter.limit.max(1) as i64));

                let mut stmt = conn.prepare(&sql).map_err(map_sql_err)?;
                let rows = stmt
                    .query_map(params_from_iter(params), raw_row_from_sqlite)
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(reconstruct_activity_event(row.map_err(map_sql_err)?)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn list_lead_progress_events(
        &self,
        query: LeadProgressQuery,
    ) -> Result<Vec<TaskActivityEvent>, StorageError> {
        let step_types: Vec<String> = query
            .lead_step_types
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if query.top_level_task_id.trim().is_empty() || step_types.is_empty() {
            return Ok(Vec::new());
        }
        self.readers
            .with_conn(move |conn| {
                let placeholders = vec!["?"; step_types.len()].join(", ");
                let mut sql = format!(
                    "SELECT {SELECT_EVENT_COLUMNS} FROM activity_events WHERE top_level_task_id = ?"
                );
                let mut params: Vec<SqlValue> =
                    vec![SqlValue::Text(query.top_level_task_id.clone())];
                if let Some(team_id) = query.team_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND team_id = ?");
                    params.push(SqlValue::Text(team_id));
                }
                if let Some(conv_id) = query.conversation_id.filter(|s| !s.is_empty()) {
                    sql.push_str(
                        " AND (conversation_id IS NULL OR conversation_id = '' OR conversation_id = ?)",
                    );
                    params.push(SqlValue::Text(conv_id));
                }
                sql.push_str(&format!(" AND activity_type IN ({placeholders})"));
                for st in step_types {
                    params.push(SqlValue::Text(st));
                }
                sql.push_str(
                    " AND ((task_id = ? AND (activity_type = 'thinking' OR user_visible = 1)) \
                     OR (activity_type = 'delegated' AND parent_task_id = ? AND user_visible = 1)) \
                     ORDER BY created_at DESC, sequence DESC LIMIT ?",
                );
                params.push(SqlValue::Text(query.top_level_task_id.clone()));
                params.push(SqlValue::Text(query.top_level_task_id));
                params.push(SqlValue::Integer(query.limit.max(1) as i64));

                let mut stmt = conn.prepare(&sql).map_err(map_sql_err)?;
                let rows = stmt
                    .query_map(params_from_iter(params), raw_row_from_sqlite)
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(reconstruct_activity_event(row.map_err(map_sql_err)?)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn summarize_root_delegations(
        &self,
        top_level_task_id: String,
        team_id: Option<String>,
        conversation_id: Option<String>,
    ) -> Result<RootDelegationSummary, StorageError> {
        if top_level_task_id.trim().is_empty() {
            return Ok(RootDelegationSummary {
                conversation_id: None,
                stage: None,
                delegated_total: 0,
                delegated_responded: 0,
            });
        }
        self.readers
            .with_conn(move |conn| {
                let mut clauses = vec!["top_level_task_id = ?".to_string()];
                let mut base_params: Vec<SqlValue> =
                    vec![SqlValue::Text(top_level_task_id.clone())];
                if let Some(team) = team_id.filter(|s| !s.is_empty()) {
                    clauses.push("team_id = ?".to_string());
                    base_params.push(SqlValue::Text(team));
                }
                if let Some(ref conv) = conversation_id
                    && !conv.is_empty()
                {
                    clauses.push(
                        "(conversation_id IS NULL OR conversation_id = '' OR conversation_id = ?)"
                            .to_string(),
                    );
                    base_params.push(SqlValue::Text(conv.clone()));
                }
                let where_base = clauses.join(" AND ");

                let root_sql = format!(
                    "SELECT conversation_id, stage FROM activity_events \
                     WHERE {where_base} AND task_id = ? \
                     ORDER BY created_at DESC, sequence DESC LIMIT 1"
                );
                let mut root_params = base_params.clone();
                root_params.push(SqlValue::Text(top_level_task_id.clone()));
                let root_row: Option<(Option<String>, Option<String>)> = conn
                    .query_row(&root_sql, params_from_iter(root_params), |row| {
                        Ok((row.get(0)?, row.get(1)?))
                    })
                    .optional()
                    .map_err(map_sql_err)?;

                let child_sql = format!(
                    "SELECT task_id, parent_task_id, activity_type, stage, details_json, conversation_id \
                     FROM activity_events WHERE {where_base} \
                     AND ((parent_task_id = ? AND activity_type = 'delegated') \
                     OR (task_id != ? AND (activity_type IN ('completed', 'failed', 'cancelled') \
                     OR stage IN ('completed', 'failed', 'cancelled'))))"
                );
                let mut child_params = base_params;
                child_params.push(SqlValue::Text(top_level_task_id.clone()));
                child_params.push(SqlValue::Text(top_level_task_id.clone()));
                let mut stmt = conn.prepare(&child_sql).map_err(map_sql_err)?;
                let child_rows = stmt
                    .query_map(params_from_iter(child_params), |row| {
                        Ok(DelegationChildRow {
                            task_id: row.get(0)?,
                            parent_task_id: row.get(1)?,
                            activity_type: row.get(2)?,
                            stage: row.get(3)?,
                            details_json: row.get(4)?,
                            conversation_id: row.get(5)?,
                        })
                    })
                    .map_err(map_sql_err)?;
                let mut collected = Vec::new();
                for r in child_rows {
                    collected.push(r.map_err(map_sql_err)?);
                }

                Ok(aggregate_root_delegations(
                    &top_level_task_id,
                    conversation_id,
                    root_row,
                    collected,
                ))
            })
            .await
    }

    pub async fn find_latest_top_level_task_id(
        &self,
        conversation_id: String,
        team_id: Option<String>,
        created_after: Option<String>,
    ) -> Result<Option<String>, StorageError> {
        let normalized = conversation_id.trim().to_string();
        if normalized.is_empty() {
            return Ok(None);
        }
        self.readers
            .with_conn(move |conn| {
                let mut sql = "SELECT top_level_task_id FROM activity_events \
                               WHERE top_level_task_id IS NOT NULL AND top_level_task_id != ''"
                    .to_string();
                let mut params: Vec<SqlValue> = Vec::new();
                if let Some(after) = created_after.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at >= ?");
                    params.push(SqlValue::Text(after));
                }
                if let Some(team) = team_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND team_id = ?");
                    params.push(SqlValue::Text(team));
                }
                sql.push_str(
                    " AND conversation_id = ? ORDER BY created_at DESC, sequence DESC LIMIT 1",
                );
                params.push(SqlValue::Text(normalized));
                let found: Option<String> = conn
                    .query_row(&sql, params_from_iter(params), |row| row.get(0))
                    .optional()
                    .map_err(map_sql_err)?;
                Ok(found.and_then(|s| {
                    let t = s.trim();
                    if t.is_empty() {
                        None
                    } else {
                        Some(t.to_string())
                    }
                }))
            })
            .await
    }

    pub async fn get_health(&self) -> Result<ActivityCollectorHealth, StorageError> {
        self.readers
            .with_conn(|conn| {
                conn.query_row(
                    "SELECT COUNT(*), COUNT(DISTINCT COALESCE(team_id, '')), MAX(created_at) \
                     FROM activity_events",
                    [],
                    |row| {
                        Ok(ActivityCollectorHealth {
                            total_events: row.get(0)?,
                            distinct_teams: row.get(1)?,
                            latest_created_at: row.get(2)?,
                        })
                    },
                )
                .map_err(map_sql_err)
            })
            .await
    }

    pub async fn upsert_turns(
        &self,
        turns: Vec<Checked<TelemetryTurnRecord>>,
    ) -> Result<usize, StorageError> {
        if turns.is_empty() {
            return Ok(0);
        }
        self.with_writer(move |conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(map_sql_err)?;
            let mut inserted = 0usize;
            for checked in turns {
                let turn = checked.into_inner();
                let exists: bool = tx
                    .query_row(
                        "SELECT 1 FROM telemetry_turns WHERE turn_id = ?1 LIMIT 1",
                        [&turn.turn_id],
                        |_| Ok(()),
                    )
                    .optional()
                    .map_err(map_sql_err)?
                    .is_some();
                if exists {
                    continue;
                }
                let seq = next_ingest_seq(&tx)?;
                let metadata_json = serde_json::to_string(&turn.metadata)
                    .map_err(|err| StorageError::Serialization(err.to_string()))?;
                let changed = tx
                    .execute(
                        "INSERT OR IGNORE INTO telemetry_turns (
                            turn_id, ingest_seq, created_at, team_id, owner_canonical_user_id,
                            visibility_scope, conversation_id, top_level_task_id, task_id,
                            parent_task_id, objective_id, schedule_id, agent_id, agent_name,
                            named_agent_type, provider, model_id, usage_status, input_tokens,
                            output_tokens, total_tokens, cache_read_tokens, cache_write_tokens,
                            reasoning_tokens, latency_ms, first_token_ms, cycle_count,
                            tool_call_count, failover_occurred, failover_from_model,
                            failover_to_model, failover_reason, outcome, error_kind, trace_id,
                            span_id, metadata_json
                        ) VALUES (
                            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15,
                            ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28,
                            ?29, ?30, ?31, ?32, ?33, ?34, ?35, ?36, ?37
                        )",
                        rusqlite::params![
                            turn.turn_id,
                            seq,
                            turn.created_at,
                            turn.team_id,
                            turn.owner_canonical_user_id,
                            turn.visibility_scope.as_str(),
                            turn.conversation_id,
                            turn.top_level_task_id,
                            turn.task_id,
                            turn.parent_task_id,
                            turn.objective_id,
                            turn.schedule_id,
                            turn.agent_id,
                            turn.agent_name,
                            turn.named_agent_type,
                            turn.provider,
                            turn.model_id,
                            turn.usage_status.as_str(),
                            turn.input_tokens,
                            turn.output_tokens,
                            turn.total_tokens,
                            turn.cache_read_tokens,
                            turn.cache_write_tokens,
                            turn.reasoning_tokens,
                            turn.latency_ms,
                            turn.first_token_ms,
                            turn.cycle_count,
                            turn.tool_call_count,
                            if turn.failover_occurred { 1i64 } else { 0i64 },
                            turn.failover_from_model,
                            turn.failover_to_model,
                            turn.failover_reason,
                            turn.outcome,
                            turn.error_kind,
                            turn.trace_id,
                            turn.span_id,
                            metadata_json,
                        ],
                    )
                    .map_err(map_sql_err)?;
                if changed > 0 {
                    inserted += 1;
                }
            }
            tx.commit().map_err(map_sql_err)?;
            Ok(inserted)
        })
        .await
    }

    pub async fn upsert_actions(
        &self,
        actions: Vec<Checked<TelemetryActionEvent>>,
    ) -> Result<usize, StorageError> {
        if actions.is_empty() {
            return Ok(0);
        }
        self.with_writer(move |conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(map_sql_err)?;
            let mut inserted = 0usize;
            for checked in actions {
                let action = checked.into_inner();
                let exists: bool = tx
                    .query_row(
                        "SELECT 1 FROM telemetry_actions WHERE action_event_id = ?1 LIMIT 1",
                        [&action.action_event_id],
                        |_| Ok(()),
                    )
                    .optional()
                    .map_err(map_sql_err)?
                    .is_some();
                if exists {
                    continue;
                }
                let seq = next_ingest_seq(&tx)?;
                let metadata_json = serde_json::to_string(&action.metadata)
                    .map_err(|err| StorageError::Serialization(err.to_string()))?;
                let changed = tx
                    .execute(
                        "INSERT OR IGNORE INTO telemetry_actions (
                            action_event_id, action_id, raw_tool_use_id, input_fingerprint,
                            ingest_seq, created_at, team_id, owner_canonical_user_id,
                            visibility_scope, conversation_id, top_level_task_id, task_id,
                            parent_task_id, objective_id, agent_id, agent_name, named_agent_type,
                            tool_name, catalog_tool_id, operation_name, phase, status,
                            duration_ms, error_kind, denial_reason, attempt_number,
                            redacted_input_preview, redacted_output_preview, debug_input_preview,
                            debug_output_preview, input_bytes, output_bytes, redaction_applied,
                            trace_id, span_id, metadata_json
                        ) VALUES (
                            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15,
                            ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28,
                            ?29, ?30, ?31, ?32, ?33, ?34, ?35, ?36
                        )",
                        rusqlite::params![
                            action.action_event_id,
                            action.action_id,
                            action.raw_tool_use_id,
                            action.input_fingerprint,
                            seq,
                            action.created_at,
                            action.team_id,
                            action.owner_canonical_user_id,
                            action.visibility_scope.as_str(),
                            action.conversation_id,
                            action.top_level_task_id,
                            action.task_id,
                            action.parent_task_id,
                            action.objective_id,
                            action.agent_id,
                            action.agent_name,
                            action.named_agent_type,
                            action.tool_name,
                            action.catalog_tool_id,
                            action.operation_name,
                            action.phase.as_str(),
                            action.status,
                            action.duration_ms,
                            action.error_kind,
                            action.denial_reason,
                            action.attempt_number as i64,
                            action.redacted_input_preview,
                            action.redacted_output_preview,
                            action.debug_input_preview,
                            action.debug_output_preview,
                            action.input_bytes,
                            action.output_bytes,
                            if action.redaction_applied { 1i64 } else { 0i64 },
                            action.trace_id,
                            action.span_id,
                            metadata_json,
                        ],
                    )
                    .map_err(map_sql_err)?;
                if changed > 0 {
                    inserted += 1;
                }
            }
            tx.commit().map_err(map_sql_err)?;
            Ok(inserted)
        })
        .await
    }

    /// Persist metadata-only OTLP spans and propagate explicit `(visibility_scope, owner, team_id)`
    /// across spans sharing the same `trace_id` ONLY when all stamped spans in the trace agree;
    /// caches lookup state per `trace_id` inside each batch for O(1) amortized cost (C01, C27, C31).
    pub async fn upsert_spans(
        &self,
        spans: Vec<Checked<TelemetrySpan>>,
    ) -> Result<usize, StorageError> {
        let (inserted, _) = self.upsert_spans_counted(spans).await?;
        Ok(inserted)
    }

    async fn upsert_spans_counted(
        &self,
        spans: Vec<Checked<TelemetrySpan>>,
    ) -> Result<(usize, usize), StorageError> {
        if spans.is_empty() {
            return Ok((0, 0));
        }
        self.with_writer(move |conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(map_sql_err)?;
            let mut inserted = 0usize;
            let mut db_lookups = 0usize;
            let mut trace_cache: HashMap<String, TraceStampLookup> = HashMap::new();

            for checked in spans {
                let mut span = checked.into_inner();
                let exists: bool = tx
                    .query_row(
                        "SELECT 1 FROM telemetry_spans WHERE span_row_id = ?1 LIMIT 1",
                        [&span.span_row_id],
                        |_| Ok(()),
                    )
                    .optional()
                    .map_err(map_sql_err)?
                    .is_some();
                if exists {
                    continue;
                }

                let existing_stamp = if let Some(cached) = trace_cache.get(&span.trace_id) {
                    cached.clone()
                } else {
                    db_lookups += 1;
                    let looked_up = lookup_trace_stamp(&tx, &span.trace_id)?;
                    trace_cache.insert(span.trace_id.clone(), looked_up.clone());
                    looked_up
                };

                let decision = decide_span_stamp(&existing_stamp, &mut span);
                if let Some(reason) = decision.conflict_reason {
                    tracing::warn!(
                        event = "telemetry_span_trace_stamp_conflict",
                        trace_id = %span.trace_id,
                        "{reason}"
                    );
                }

                let seq = next_ingest_seq(&tx)?;
                let attrs_json = serde_json::to_string(&span.attributes)
                    .map_err(|err| StorageError::Serialization(err.to_string()))?;
                let events_json = serde_json::to_string(&span.events)
                    .map_err(|err| StorageError::Serialization(err.to_string()))?;
                let resource_json = serde_json::to_string(&span.resource)
                    .map_err(|err| StorageError::Serialization(err.to_string()))?;
                let changed = tx
                    .execute(
                        "INSERT OR IGNORE INTO telemetry_spans (
                            span_row_id, ingest_seq, trace_id, span_id, parent_span_id,
                            service_name, scope_name, name, kind, start_time_unix_nano,
                            end_time_unix_nano, duration_ms, status_code, status_message,
                            created_at, team_id, owner_canonical_user_id, visibility_scope,
                            top_level_task_id, task_id, agent_id, attributes_json, events_json,
                            resource_json
                        ) VALUES (
                            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
                            ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24
                        )",
                        rusqlite::params![
                            span.span_row_id,
                            seq,
                            span.trace_id,
                            span.span_id,
                            span.parent_span_id,
                            span.service_name,
                            span.scope_name,
                            span.name,
                            span.kind,
                            span.start_time_unix_nano,
                            span.end_time_unix_nano,
                            span.duration_ms,
                            span.status_code,
                            span.status_message,
                            span.created_at,
                            span.team_id,
                            span.owner_canonical_user_id,
                            span.visibility_scope.as_str(),
                            span.top_level_task_id,
                            span.task_id,
                            span.agent_id,
                            attrs_json,
                            events_json,
                            resource_json,
                        ],
                    )
                    .map_err(map_sql_err)?;
                if changed > 0 {
                    inserted += 1;
                    let mut final_cache_state = decision.next_cache_state;
                    let mut backfill_team = decision.backfill_team_id;

                    if decision.propagate_retroactively {
                        let earliest_waiting = if span.team_id.is_none() {
                            tx.query_row(
                                "SELECT team_id FROM telemetry_spans
                                 WHERE trace_id = ?1
                                   AND visibility_scope = 'private_unowned'
                                   AND team_id IS NOT NULL
                                 ORDER BY ingest_seq ASC, span_id ASC
                                 LIMIT 1",
                                [&span.trace_id],
                                |row| row.get::<_, String>(0),
                            )
                            .optional()
                            .map_err(map_sql_err)?
                        } else {
                            None
                        };
                        let plan = plan_retroactive_update(&span, earliest_waiting);
                        tx.execute(
                            "UPDATE telemetry_spans
                             SET visibility_scope = ?1,
                                 owner_canonical_user_id = ?2,
                                 team_id = COALESCE(team_id, ?3)
                             WHERE trace_id = ?4
                               AND visibility_scope = 'private_unowned'
                               AND (?3 IS NULL OR team_id IS NULL OR team_id = ?3)",
                            rusqlite::params![
                                span.visibility_scope.as_str(),
                                span.owner_canonical_user_id,
                                plan.effective_team,
                                span.trace_id,
                            ],
                        )
                        .map_err(map_sql_err)?;
                        if let Some(team) = plan.backfill_wrapper_team {
                            backfill_team = Some(team);
                        }
                        if let Some(next_state) = plan.next_cache_state {
                            final_cache_state = next_state;
                        }
                    }

                    if let Some(team) = backfill_team {
                        // C39b: Runs at most once per trace when its agreed stamp learns a team_id.
                        tx.execute(
                            "UPDATE telemetry_spans
                             SET team_id = ?1
                             WHERE trace_id = ?2
                               AND visibility_scope != 'private_unowned'
                               AND team_id IS NULL",
                            rusqlite::params![team, span.trace_id],
                        )
                        .map_err(map_sql_err)?;
                    }

                    trace_cache.insert(span.trace_id.clone(), final_cache_state);
                }
            }
            tx.commit().map_err(map_sql_err)?;
            Ok((inserted, db_lookups))
        })
        .await
    }

    pub async fn list_turns(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetryTurnRecord>, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let mut sql = String::from(
                    "SELECT turn_id, ingest_seq, created_at, team_id, owner_canonical_user_id,
                            visibility_scope, conversation_id, top_level_task_id, task_id,
                            parent_task_id, objective_id, schedule_id, agent_id, agent_name,
                            named_agent_type, provider, model_id, usage_status, input_tokens,
                            output_tokens, total_tokens, cache_read_tokens, cache_write_tokens,
                            reasoning_tokens, latency_ms, first_token_ms, cycle_count,
                            tool_call_count, failover_occurred, failover_from_model,
                            failover_to_model, failover_reason, outcome, error_kind, trace_id,
                            span_id, metadata_json
                     FROM telemetry_turns WHERE 1=1",
                );
                let mut params: Vec<SqlValue> = Vec::new();
                apply_sqlite_visibility_filter(&mut sql, &mut params, &filter.visibility);
                if let Some(v) = filter.team_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND team_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.since.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at >= ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.until.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at <= ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(seq) = filter.through_sequence {
                    sql.push_str(" AND COALESCE(ingest_seq, 0) <= ?");
                    params.push(SqlValue::Integer(seq));
                }
                if let Some(v) = filter.task_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND task_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.top_level_task_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND top_level_task_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.conversation_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND conversation_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.agent_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND agent_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.named_agent_type.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND named_agent_type = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.provider.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND provider = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.model_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND model_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.trace_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND trace_id = ?");
                    params.push(SqlValue::Text(v));
                }
                sql.push_str(" ORDER BY created_at DESC, ingest_seq DESC LIMIT ?");
                params.push(SqlValue::Integer(filter.limit.clamp(1, 10_000) as i64));

                let mut stmt = conn.prepare(&sql).map_err(map_sql_err)?;
                let rows = stmt
                    .query_map(params_from_iter(params), |row| {
                        let vis_raw: String = row.get(5)?;
                        let usage_raw: String = row.get(17)?;
                        let failover_int: i64 = row.get(28)?;
                        let meta_raw: String = row.get(36)?;
                        let metadata = serde_json::from_str::<Value>(&meta_raw)
                            .unwrap_or_else(|_| Value::Object(Map::new()));
                        Ok(TelemetryTurnRecord {
                            turn_id: row.get(0)?,
                            ingest_seq: Some(row.get(1)?),
                            created_at: row.get(2)?,
                            team_id: row.get(3)?,
                            owner_canonical_user_id: row.get(4)?,
                            visibility_scope: VisibilityScope::from_db_str(&vis_raw),
                            conversation_id: row.get(6)?,
                            top_level_task_id: row.get(7)?,
                            task_id: row.get(8)?,
                            parent_task_id: row.get(9)?,
                            objective_id: row.get(10)?,
                            schedule_id: row.get(11)?,
                            agent_id: row.get(12)?,
                            agent_name: row.get(13)?,
                            named_agent_type: row.get(14)?,
                            provider: row.get(15)?,
                            model_id: row.get(16)?,
                            usage_status: UsageStatus::from_db_str(&usage_raw),
                            input_tokens: row.get(18)?,
                            output_tokens: row.get(19)?,
                            total_tokens: row.get(20)?,
                            cache_read_tokens: row.get(21)?,
                            cache_write_tokens: row.get(22)?,
                            reasoning_tokens: row.get(23)?,
                            latency_ms: row.get(24)?,
                            first_token_ms: row.get(25)?,
                            cycle_count: row.get(26)?,
                            tool_call_count: row.get(27)?,
                            failover_occurred: failover_int != 0,
                            failover_from_model: row.get(29)?,
                            failover_to_model: row.get(30)?,
                            failover_reason: row.get(31)?,
                            outcome: row.get(32)?,
                            error_kind: row.get(33)?,
                            trace_id: row.get(34)?,
                            span_id: row.get(35)?,
                            metadata,
                        })
                    })
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row.map_err(map_sql_err)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn list_actions(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetryActionEvent>, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let mut sql = String::from(
                    "SELECT action_event_id, action_id, raw_tool_use_id, input_fingerprint,
                            ingest_seq, created_at, team_id, owner_canonical_user_id,
                            visibility_scope, conversation_id, top_level_task_id, task_id,
                            parent_task_id, objective_id, agent_id, agent_name, named_agent_type,
                            tool_name, catalog_tool_id, operation_name, phase, status,
                            duration_ms, error_kind, denial_reason, attempt_number,
                            redacted_input_preview, redacted_output_preview, debug_input_preview,
                            debug_output_preview, input_bytes, output_bytes, redaction_applied,
                            trace_id, span_id, metadata_json
                     FROM telemetry_actions WHERE 1=1",
                );
                let mut params: Vec<SqlValue> = Vec::new();
                apply_sqlite_visibility_filter(&mut sql, &mut params, &filter.visibility);
                if let Some(v) = filter.team_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND team_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.since.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at >= ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.until.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at <= ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(seq) = filter.through_sequence {
                    sql.push_str(" AND COALESCE(ingest_seq, 0) <= ?");
                    params.push(SqlValue::Integer(seq));
                }
                if let Some(v) = filter.task_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND task_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.top_level_task_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND top_level_task_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.conversation_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND conversation_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.agent_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND agent_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.named_agent_type.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND named_agent_type = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.tool_name.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND tool_name = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.trace_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND trace_id = ?");
                    params.push(SqlValue::Text(v));
                }
                sql.push_str(" ORDER BY created_at DESC, ingest_seq DESC LIMIT ?");
                params.push(SqlValue::Integer(filter.limit.clamp(1, 10_000) as i64));

                let mut stmt = conn.prepare(&sql).map_err(map_sql_err)?;
                let rows = stmt
                    .query_map(params_from_iter(params), |row| {
                        let vis_raw: String = row.get(8)?;
                        let phase_raw: String = row.get(20)?;
                        let attempt_raw: i64 = row.get(25)?;
                        let redaction_raw: i64 = row.get(32)?;
                        let meta_raw: String = row.get(35)?;
                        let metadata = serde_json::from_str::<Value>(&meta_raw)
                            .unwrap_or_else(|_| Value::Object(Map::new()));
                        Ok(TelemetryActionEvent {
                            action_event_id: row.get(0)?,
                            action_id: row.get(1)?,
                            raw_tool_use_id: row.get(2)?,
                            input_fingerprint: row.get(3)?,
                            ingest_seq: Some(row.get(4)?),
                            created_at: row.get(5)?,
                            team_id: row.get(6)?,
                            owner_canonical_user_id: row.get(7)?,
                            visibility_scope: VisibilityScope::from_db_str(&vis_raw),
                            conversation_id: row.get(9)?,
                            top_level_task_id: row.get(10)?,
                            task_id: row.get(11)?,
                            parent_task_id: row.get(12)?,
                            objective_id: row.get(13)?,
                            agent_id: row.get(14)?,
                            agent_name: row.get(15)?,
                            named_agent_type: row.get(16)?,
                            tool_name: row.get(17)?,
                            catalog_tool_id: row.get(18)?,
                            operation_name: row.get(19)?,
                            phase: ActionPhase::from_db_str(&phase_raw)
                                .unwrap_or(ActionPhase::Proposed),
                            status: row.get(21)?,
                            duration_ms: row.get(22)?,
                            error_kind: row.get(23)?,
                            denial_reason: row.get(24)?,
                            attempt_number: attempt_raw.max(1) as u32,
                            redacted_input_preview: row.get(26)?,
                            redacted_output_preview: row.get(27)?,
                            debug_input_preview: row.get(28)?,
                            debug_output_preview: row.get(29)?,
                            input_bytes: row.get(30)?,
                            output_bytes: row.get(31)?,
                            redaction_applied: redaction_raw != 0,
                            trace_id: row.get(33)?,
                            span_id: row.get(34)?,
                            metadata,
                        })
                    })
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row.map_err(map_sql_err)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn list_spans(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetrySpan>, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let mut sql = String::from(
                    "SELECT span_row_id, ingest_seq, trace_id, span_id, parent_span_id,
                            service_name, scope_name, name, kind, start_time_unix_nano,
                            end_time_unix_nano, duration_ms, status_code, status_message,
                            created_at, team_id, owner_canonical_user_id, visibility_scope,
                            top_level_task_id, task_id, agent_id, attributes_json, events_json,
                            resource_json
                     FROM telemetry_spans WHERE 1=1",
                );
                let mut params: Vec<SqlValue> = Vec::new();
                apply_sqlite_visibility_filter(&mut sql, &mut params, &filter.visibility);
                if let Some(v) = filter.team_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND team_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.since.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at >= ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.until.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND created_at <= ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(seq) = filter.through_sequence {
                    sql.push_str(" AND COALESCE(ingest_seq, 0) <= ?");
                    params.push(SqlValue::Integer(seq));
                }
                if let Some(v) = filter.task_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND task_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.top_level_task_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND top_level_task_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.agent_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND agent_id = ?");
                    params.push(SqlValue::Text(v));
                }
                if let Some(v) = filter.trace_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND trace_id = ?");
                    params.push(SqlValue::Text(v));
                }
                sql.push_str(" ORDER BY created_at DESC, start_time_unix_nano DESC LIMIT ?");
                params.push(SqlValue::Integer(filter.limit.clamp(1, 10_000) as i64));

                let mut stmt = conn.prepare(&sql).map_err(map_sql_err)?;
                let rows = stmt
                    .query_map(params_from_iter(params), |row| {
                        let span_row_id: String = row.get(0)?;
                        let vis_raw: String = row.get(17)?;
                        let attrs_raw: String = row.get(21)?;
                        let events_raw: String = row.get(22)?;
                        let res_raw: String = row.get(23)?;
                        let (attributes, events, resource, _) =
                            parse_span_json_fields(&span_row_id, &attrs_raw, &events_raw, &res_raw);
                        Ok(TelemetrySpan {
                            span_row_id,
                            ingest_seq: Some(row.get(1)?),
                            trace_id: row.get(2)?,
                            span_id: row.get(3)?,
                            parent_span_id: row.get(4)?,
                            service_name: row.get(5)?,
                            scope_name: row.get(6)?,
                            name: row.get(7)?,
                            kind: row.get(8)?,
                            start_time_unix_nano: row.get(9)?,
                            end_time_unix_nano: row.get(10)?,
                            duration_ms: row.get(11)?,
                            status_code: row.get(12)?,
                            status_message: row.get(13)?,
                            created_at: row.get(14)?,
                            team_id: row.get(15)?,
                            owner_canonical_user_id: row.get(16)?,
                            visibility_scope: VisibilityScope::from_db_str(&vis_raw),
                            top_level_task_id: row.get(18)?,
                            task_id: row.get(19)?,
                            agent_id: row.get(20)?,
                            attributes,
                            events,
                            resource,
                        })
                    })
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row.map_err(map_sql_err)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn table_row_counts(&self) -> Result<TableRowCounts, StorageError> {
        self.readers
            .with_conn(|conn| {
                let count = |table: &str| -> Result<i64, StorageError> {
                    let sql = format!("SELECT COUNT(*) FROM {table}");
                    conn.query_row(&sql, [], |r| r.get::<_, i64>(0))
                        .map_err(map_sql_err)
                };
                let current_seq: i64 = conn
                    .query_row(
                        "SELECT COALESCE(current_seq, 0) FROM telemetry_seq WHERE id = 1",
                        [],
                        |r| r.get(0),
                    )
                    .optional()
                    .map_err(map_sql_err)?
                    .unwrap_or(0);
                Ok(TableRowCounts {
                    activity_events: count("activity_events")?,
                    telemetry_turns: count("telemetry_turns")?,
                    telemetry_actions: count("telemetry_actions")?,
                    telemetry_spans: count("telemetry_spans")?,
                    telemetry_scopes: count("telemetry_scopes")?,
                    current_seq,
                    estimated: false,
                })
            })
            .await
    }

    pub async fn oldest_row_timestamp_for_team(
        &self,
        table: RetentionTable,
        team_id: Option<String>,
        since: Option<String>,
    ) -> Result<Option<String>, StorageError> {
        let team = team_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let since_clean = since
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        self.readers
            .with_conn(move |conn| {
                let tbl = table.table_name();
                let mut sql = format!("SELECT MIN(created_at) FROM {tbl} WHERE 1=1");
                let mut params: Vec<SqlValue> = Vec::new();
                if let Some(tid) = team {
                    sql.push_str(" AND team_id = ?");
                    params.push(SqlValue::Text(tid));
                }
                if let Some(s) = since_clean {
                    sql.push_str(" AND created_at >= ?");
                    params.push(SqlValue::Text(s));
                }
                conn.query_row(&sql, params_from_iter(params), |row| {
                    row.get::<_, Option<String>>(0)
                })
                .map_err(map_sql_err)
            })
            .await
    }

    pub async fn list_actions_grouped(
        &self,
        filter: TelemetryQueryFilter,
        max_actions: usize,
    ) -> Result<Vec<TelemetryActionEvent>, StorageError> {
        let cap = max_actions.clamp(1, 5_000) as i64;
        self.readers
            .with_conn(move |conn| {
                let mut id_sql = String::from("SELECT action_id FROM telemetry_actions WHERE 1=1");
                let mut id_params: Vec<SqlValue> = Vec::new();
                append_sqlite_action_filters(&mut id_sql, &mut id_params, &filter);
                id_sql.push_str(
                    " GROUP BY action_id ORDER BY MAX(created_at) DESC, MAX(ingest_seq) DESC LIMIT ?",
                );
                id_params.push(SqlValue::Integer(cap));

                let mut id_stmt = conn.prepare(&id_sql).map_err(map_sql_err)?;
                let action_ids: Vec<String> = id_stmt
                    .query_map(params_from_iter(id_params), |r| r.get::<_, String>(0))
                    .map_err(map_sql_err)?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(map_sql_err)?;
                if action_ids.is_empty() {
                    return Ok(Vec::new());
                }

                let placeholders = vec!["?"; action_ids.len()].join(", ");
                let mut sql = format!(
                    "SELECT action_event_id, action_id, raw_tool_use_id, input_fingerprint,
                            ingest_seq, created_at, team_id, owner_canonical_user_id,
                            visibility_scope, conversation_id, top_level_task_id, task_id,
                            parent_task_id, objective_id, agent_id, agent_name, named_agent_type,
                            tool_name, catalog_tool_id, operation_name, phase, status,
                            duration_ms, error_kind, denial_reason, attempt_number,
                            redacted_input_preview, redacted_output_preview, debug_input_preview,
                            debug_output_preview, input_bytes, output_bytes, redaction_applied,
                            trace_id, span_id, metadata_json
                     FROM telemetry_actions
                     WHERE action_id IN ({placeholders})"
                );
                let mut params: Vec<SqlValue> =
                    action_ids.into_iter().map(SqlValue::Text).collect();
                apply_sqlite_visibility_filter(&mut sql, &mut params, &filter.visibility);
                // C102: Enforce team_id on the second query too so colliding action_ids across
                // teams sharing a database never merge into another team's correlated action.
                if let Some(tid) = filter.team_id.as_deref().filter(|s| !s.is_empty()) {
                    sql.push_str(" AND team_id = ?");
                    params.push(SqlValue::Text(tid.to_string()));
                }
                if let Some(seq) = filter.through_sequence {
                    sql.push_str(" AND COALESCE(ingest_seq, 0) <= ?");
                    params.push(SqlValue::Integer(seq));
                }
                sql.push_str(" ORDER BY created_at ASC, ingest_seq ASC");

                let mut stmt = conn.prepare(&sql).map_err(map_sql_err)?;
                let rows = stmt
                    .query_map(params_from_iter(params), row_to_sqlite_action)
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row.map_err(map_sql_err)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn aggregate_turn_usage_sql(
        &self,
        filter: TelemetryQueryFilter,
        group_by: UsageGroupBy,
    ) -> Result<SqlUsageAggregation, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let group_expr = sqlite_usage_group_expr(group_by);
                let mut where_clause = String::from(" WHERE 1=1");
                let mut params: Vec<SqlValue> = Vec::new();
                append_sqlite_turn_filters(&mut where_clause, &mut params, &filter);

                let group_sql = format!(
                    "SELECT {group_expr} AS gkey,
                            MIN(provider) AS provider,
                            MIN(model_id) AS model_id,
                            COUNT(*) AS turn_count,
                            COALESCE(SUM(CASE WHEN usage_status = 'observed' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN usage_status = 'partial' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN usage_status = 'missing' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(COALESCE(input_tokens, 0)), 0),
                            COALESCE(SUM(COALESCE(output_tokens, 0)), 0),
                            COALESCE(SUM(COALESCE(total_tokens, COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0))), 0),
                            COALESCE(SUM(COALESCE(cache_read_tokens, 0)), 0),
                            COALESCE(SUM(COALESCE(cache_write_tokens, 0)), 0),
                            COALESCE(SUM(CASE
                                WHEN input_tokens IS NULL THEN 0
                                WHEN total_tokens IS NOT NULL
                                     AND output_tokens IS NOT NULL
                                     AND (input_tokens + output_tokens) = total_tokens
                                THEN CASE
                                    WHEN input_tokens >= COALESCE(cache_read_tokens, 0) + COALESCE(cache_write_tokens, 0)
                                    THEN input_tokens
                                    ELSE COALESCE(cache_read_tokens, 0) + COALESCE(cache_write_tokens, 0)
                                END
                                ELSE input_tokens + COALESCE(cache_read_tokens, 0) + COALESCE(cache_write_tokens, 0)
                            END), 0),
                            COALESCE(SUM(COALESCE(reasoning_tokens, 0)), 0),
                            COALESCE(SUM(CASE WHEN failover_occurred != 0 THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN outcome = 'failed' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN outcome = 'paused' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN outcome = 'cancelled' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(COALESCE(tool_call_count, 0)), 0),
                            COALESCE(SUM(COALESCE(cycle_count, 0)), 0),
                            COALESCE(SUM(CASE WHEN cycle_count IS NOT NULL THEN 1 ELSE 0 END), 0),
                            MAX(latency_ms)
                     FROM telemetry_turns{where_clause}
                     GROUP BY gkey"
                );
                let mut stmt = conn.prepare(&group_sql).map_err(map_sql_err)?;
                let groups = stmt
                    .query_map(params_from_iter(params.clone()), |row| {
                        Ok(SqlUsageGroupRow {
                            group_key: row.get::<_, String>(0)?,
                            provider: row.get(1)?,
                            model_id: row.get(2)?,
                            turn_count: row.get::<_, i64>(3)?.max(0) as u64,
                            observed_turns: row.get::<_, i64>(4)?.max(0) as u64,
                            partial_turns: row.get::<_, i64>(5)?.max(0) as u64,
                            missing_turns: row.get::<_, i64>(6)?.max(0) as u64,
                            input_tokens: row.get(7)?,
                            output_tokens: row.get(8)?,
                            total_tokens: row.get(9)?,
                            cache_read_tokens: row.get(10)?,
                            cache_write_tokens: row.get(11)?,
                            cache_effective_input_tokens: row.get(12)?,
                            reasoning_tokens: row.get(13)?,
                            failover_count: row.get::<_, i64>(14)?.max(0) as u64,
                            failed_turns: row.get::<_, i64>(15)?.max(0) as u64,
                            paused_turns: row.get::<_, i64>(16)?.max(0) as u64,
                            cancelled_turns: row.get::<_, i64>(17)?.max(0) as u64,
                            total_tool_calls: row.get(18)?,
                            cycle_sum: row.get(19)?,
                            cycle_samples: row.get::<_, i64>(20)?.max(0) as u64,
                            latency_max_ms: row.get(21)?,
                        })
                    })
                    .map_err(map_sql_err)?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(map_sql_err)?;

                let distinct_sql = format!(
                    "SELECT COUNT(DISTINCT COALESCE(NULLIF(top_level_task_id, ''), NULLIF(task_id, ''))),
                            COUNT(DISTINCT NULLIF(agent_id, '')),
                            COUNT(DISTINCT NULLIF(trace_id, ''))
                     FROM telemetry_turns{where_clause}"
                );
                let (distinct_tasks, distinct_agents, distinct_traces): (i64, i64, i64) = conn
                    .query_row(&distinct_sql, params_from_iter(params.clone()), |row| {
                        Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                    })
                    .map_err(map_sql_err)?;

                let fo_sql = format!(
                    "SELECT COALESCE(NULLIF(failover_from_model, ''), 'unknown') AS f_from,
                            COALESCE(NULLIF(failover_to_model, ''), NULLIF(model_id, ''), 'unknown') AS f_to,
                            COUNT(*)
                     FROM telemetry_turns{where_clause} AND failover_occurred != 0
                     GROUP BY f_from, f_to
                     ORDER BY COUNT(*) DESC, f_from ASC, f_to ASC"
                );
                let mut fo_stmt = conn.prepare(&fo_sql).map_err(map_sql_err)?;
                let failover_pairs = fo_stmt
                    .query_map(params_from_iter(params), |row| {
                        Ok(SqlFailoverPair {
                            from_model: row.get(0)?,
                            to_model: row.get(1)?,
                            count: row.get::<_, i64>(2)?.max(0) as u64,
                        })
                    })
                    .map_err(map_sql_err)?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(map_sql_err)?;

                Ok(SqlUsageAggregation {
                    groups,
                    failover_pairs,
                    distinct_tasks: distinct_tasks.max(0) as u64,
                    distinct_agents: distinct_agents.max(0) as u64,
                    distinct_traces: distinct_traces.max(0) as u64,
                })
            })
            .await
    }

    pub async fn aggregate_action_outcomes_sql(
        &self,
        filter: TelemetryQueryFilter,
        include_breakdowns: bool,
    ) -> Result<SqlActionAggregation, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let mut where_clause = String::from(" WHERE 1=1");
                let mut params: Vec<SqlValue> = Vec::new();
                append_sqlite_action_filters(&mut where_clause, &mut params, &filter);

                let cte = format!(
                    "WITH filtered AS (
                        SELECT action_id, tool_name, catalog_tool_id, operation_name,
                               attempt_number, phase, error_kind
                        FROM telemetry_actions{where_clause}
                     ),
                     per_action AS (
                        SELECT action_id, MAX(attempt_number) AS max_attempt
                        FROM filtered
                        GROUP BY action_id
                     ),
                     latest_attempt AS (
                        SELECT f.*
                        FROM filtered f
                        JOIN per_action pa
                          ON f.action_id = pa.action_id AND f.attempt_number = pa.max_attempt
                     ),
                     action_final AS (
                        SELECT
                            action_id,
                            MIN(tool_name) AS tool_name,
                            MAX(catalog_tool_id) AS catalog_tool_id,
                            MAX(operation_name) AS operation_name,
                            CASE
                                WHEN MAX(CASE WHEN phase = 'completed' THEN 1 ELSE 0 END) = 1 THEN 'completed'
                                WHEN MAX(CASE WHEN phase = 'failed' THEN 1 ELSE 0 END) = 1 THEN 'failed'
                                WHEN MAX(CASE WHEN phase = 'denied' THEN 1 ELSE 0 END) = 1 THEN 'denied'
                                ELSE 'unresolved'
                            END AS final_status,
                            MAX(error_kind) AS error_kind
                        FROM latest_attempt
                        GROUP BY action_id
                     )"
                );

                let tool_sql = format!(
                    "{cte}
                     SELECT tool_name,
                            MAX(catalog_tool_id),
                            COUNT(*),
                            COALESCE(SUM(CASE WHEN final_status = 'completed' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN final_status = 'failed' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN final_status = 'denied' THEN 1 ELSE 0 END), 0),
                            COALESCE(SUM(CASE WHEN final_status = 'unresolved' THEN 1 ELSE 0 END), 0)
                     FROM action_final
                     GROUP BY tool_name
                     ORDER BY COUNT(*) DESC, tool_name ASC"
                );
                let mut tool_stmt = conn.prepare(&tool_sql).map_err(map_sql_err)?;
                let tools = tool_stmt
                    .query_map(params_from_iter(params.clone()), |row| {
                        Ok(SqlToolOutcomeRow {
                            tool_name: row.get(0)?,
                            catalog_tool_id: row.get(1)?,
                            calls: row.get::<_, i64>(2)?.max(0) as u64,
                            completed: row.get::<_, i64>(3)?.max(0) as u64,
                            failed: row.get::<_, i64>(4)?.max(0) as u64,
                            denied: row.get::<_, i64>(5)?.max(0) as u64,
                            unresolved: row.get::<_, i64>(6)?.max(0) as u64,
                        })
                    })
                    .map_err(map_sql_err)?
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(map_sql_err)?;

                // C104: Sum outcome totals directly from per-tool rows; run only a lightweight
                // distinct-task/distinct-agent scan instead of repeating the 4-CTE query.
                let mut total_actions = 0u64;
                let mut completed_actions = 0u64;
                let mut failed_actions = 0u64;
                let mut denied_actions = 0u64;
                let mut unresolved_actions = 0u64;
                for t in &tools {
                    total_actions += t.calls;
                    completed_actions += t.completed;
                    failed_actions += t.failed;
                    denied_actions += t.denied;
                    unresolved_actions += t.unresolved;
                }

                let distinct_sql = format!(
                    "SELECT COUNT(DISTINCT COALESCE(NULLIF(top_level_task_id, ''), NULLIF(task_id, ''))),
                            COUNT(DISTINCT NULLIF(agent_id, ''))
                     FROM telemetry_actions{where_clause}"
                );
                let (d_tasks, d_agents): (i64, i64) = conn
                    .query_row(&distinct_sql, params_from_iter(params.clone()), |row| {
                        Ok((row.get(0)?, row.get(1)?))
                    })
                    .map_err(map_sql_err)?;

                let (error_kinds, denial_ops) = if include_breakdowns {
                    let err_sql = format!(
                        "{cte}
                         SELECT tool_name, COALESCE(NULLIF(error_kind, ''), 'unknown_error') AS ek, COUNT(*)
                         FROM action_final
                         WHERE final_status = 'failed'
                         GROUP BY tool_name, ek
                         ORDER BY tool_name ASC, ek ASC"
                    );
                    let mut err_stmt = conn.prepare(&err_sql).map_err(map_sql_err)?;
                    let error_kinds = err_stmt
                        .query_map(params_from_iter(params.clone()), |row| {
                            Ok(SqlToolErrorKindRow {
                                tool_name: row.get(0)?,
                                error_kind: row.get(1)?,
                                count: row.get::<_, i64>(2)?.max(0) as u64,
                            })
                        })
                        .map_err(map_sql_err)?
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(map_sql_err)?;

                    let den_sql = format!(
                        "{cte}
                         SELECT tool_name, COALESCE(NULLIF(operation_name, ''), 'unknown') AS op, COUNT(*)
                         FROM action_final
                         WHERE final_status = 'denied' AND operation_name IS NOT NULL AND operation_name != ''
                         GROUP BY tool_name, op
                         ORDER BY tool_name ASC, op ASC"
                    );
                    let mut den_stmt = conn.prepare(&den_sql).map_err(map_sql_err)?;
                    let denial_ops = den_stmt
                        .query_map(params_from_iter(params), |row| {
                            Ok(SqlToolDenialOpRow {
                                tool_name: row.get(0)?,
                                operation_name: row.get(1)?,
                                count: row.get::<_, i64>(2)?.max(0) as u64,
                            })
                        })
                        .map_err(map_sql_err)?
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(map_sql_err)?;
                    (error_kinds, denial_ops)
                } else {
                    (Vec::new(), Vec::new())
                };

                Ok(SqlActionAggregation {
                    total_actions,
                    completed_actions,
                    failed_actions,
                    denied_actions,
                    unresolved_actions,
                    distinct_tasks: d_tasks.max(0) as u64,
                    distinct_agents: d_agents.max(0) as u64,
                    tools,
                    error_kinds,
                    denial_ops,
                })
            })
            .await
    }

    pub async fn aggregate_span_counts_sql(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<SqlSpanCounts, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let mut where_clause = String::from(" WHERE 1=1");
                let mut params: Vec<SqlValue> = Vec::new();
                append_sqlite_span_filters(&mut where_clause, &mut params, &filter);
                let sql = format!(
                    "SELECT COUNT(*), COUNT(DISTINCT NULLIF(trace_id, '')), COUNT(DISTINCT NULLIF(agent_id, ''))
                     FROM telemetry_spans{where_clause}"
                );
                let (spans, traces, agents): (i64, i64, i64) = conn
                    .query_row(&sql, params_from_iter(params), |row| {
                        Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                    })
                    .map_err(map_sql_err)?;
                Ok(SqlSpanCounts {
                    spans: spans.max(0) as u64,
                    distinct_traces: traces.max(0) as u64,
                    distinct_agents: agents.max(0) as u64,
                })
            })
            .await
    }

    pub async fn list_spans_for_trace(
        &self,
        trace_id: String,
    ) -> Result<Vec<TelemetrySpan>, StorageError> {
        let tid = trace_id.trim().to_string();
        if tid.is_empty() {
            return Ok(Vec::new());
        }
        self.readers
            .with_conn(move |conn| {
                let mut stmt = conn
                    .prepare(
                        "SELECT span_row_id, ingest_seq, trace_id, span_id, parent_span_id,
                                service_name, scope_name, name, kind, start_time_unix_nano,
                                end_time_unix_nano, duration_ms, status_code, status_message,
                                created_at, team_id, owner_canonical_user_id, visibility_scope,
                                top_level_task_id, task_id, agent_id, attributes_json, events_json,
                                resource_json
                         FROM telemetry_spans
                         WHERE trace_id = ?1
                         ORDER BY start_time_unix_nano ASC, span_id ASC",
                    )
                    .map_err(map_sql_err)?;
                let rows = stmt
                    .query_map([tid], |row| {
                        let span_row_id: String = row.get(0)?;
                        let vis_raw: String = row.get(17)?;
                        let attrs_raw: String = row.get(21)?;
                        let events_raw: String = row.get(22)?;
                        let res_raw: String = row.get(23)?;
                        let (attributes, events, resource, _) =
                            parse_span_json_fields(&span_row_id, &attrs_raw, &events_raw, &res_raw);
                        Ok(TelemetrySpan {
                            span_row_id,
                            ingest_seq: Some(row.get(1)?),
                            trace_id: row.get(2)?,
                            span_id: row.get(3)?,
                            parent_span_id: row.get(4)?,
                            service_name: row.get(5)?,
                            scope_name: row.get(6)?,
                            name: row.get(7)?,
                            kind: row.get(8)?,
                            start_time_unix_nano: row.get(9)?,
                            end_time_unix_nano: row.get(10)?,
                            duration_ms: row.get(11)?,
                            status_code: row.get(12)?,
                            status_message: row.get(13)?,
                            created_at: row.get(14)?,
                            team_id: row.get(15)?,
                            owner_canonical_user_id: row.get(16)?,
                            visibility_scope: VisibilityScope::from_db_str(&vis_raw),
                            top_level_task_id: row.get(18)?,
                            task_id: row.get(19)?,
                            agent_id: row.get(20)?,
                            attributes,
                            events,
                            resource,
                        })
                    })
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row.map_err(map_sql_err)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn current_max_seq(&self) -> Result<i64, StorageError> {
        self.readers
            .with_conn(|conn| {
                conn.query_row(
                    "SELECT COALESCE(MAX(current_seq), 0) FROM telemetry_seq",
                    [],
                    |row| row.get(0),
                )
                .map_err(map_sql_err)
            })
            .await
    }

    pub async fn create_scope(
        &self,
        scope: TelemetryScope,
    ) -> Result<TelemetryScope, StorageError> {
        let returned = scope.clone();
        self.with_writer(move |conn| {
            let filters_json = serde_json::to_string(&scope.filters)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            conn.execute(
                "INSERT INTO telemetry_scopes (
                    scope_id, name, description, created_at, created_by, team_id,
                    through_sequence, filters_json
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                rusqlite::params![
                    scope.scope_id,
                    scope.name,
                    scope.description,
                    scope.created_at,
                    scope.created_by,
                    scope.team_id,
                    scope.through_sequence,
                    filters_json,
                ],
            )
            .map_err(map_sql_err)?;
            Ok(returned)
        })
        .await
    }

    pub async fn list_scopes(
        &self,
        team_id: Option<String>,
    ) -> Result<Vec<TelemetryScope>, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let mut sql = "SELECT scope_id, name, description, created_at, created_by, \
                               team_id, through_sequence, filters_json FROM telemetry_scopes"
                    .to_string();
                let mut params: Vec<SqlValue> = Vec::new();
                if let Some(team) = team_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" WHERE team_id = ?");
                    params.push(SqlValue::Text(team));
                }
                sql.push_str(" ORDER BY created_at DESC, through_sequence DESC");
                let mut stmt = conn.prepare(&sql).map_err(map_sql_err)?;
                let rows = stmt
                    .query_map(params_from_iter(params), |row| {
                        let raw_filters: String = row.get(7)?;
                        let filters = serde_json::from_str::<Value>(&raw_filters)
                            .unwrap_or_else(|_| Value::Object(Map::new()));
                        Ok(TelemetryScope {
                            scope_id: row.get(0)?,
                            name: row.get(1)?,
                            description: row.get(2)?,
                            created_at: row.get(3)?,
                            created_by: row.get(4)?,
                            team_id: row.get(5)?,
                            through_sequence: row.get(6)?,
                            filters,
                        })
                    })
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for r in rows {
                    out.push(r.map_err(map_sql_err)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn get_scope(
        &self,
        scope_id: String,
    ) -> Result<Option<TelemetryScope>, StorageError> {
        self.readers
            .with_conn(move |conn| {
                conn.query_row(
                    "SELECT scope_id, name, description, created_at, created_by, team_id,
                            through_sequence, filters_json
                     FROM telemetry_scopes WHERE scope_id = ?1 LIMIT 1",
                    [scope_id],
                    |row| {
                        let raw_filters: String = row.get(7)?;
                        let filters = serde_json::from_str::<Value>(&raw_filters)
                            .unwrap_or_else(|_| Value::Object(Map::new()));
                        Ok(TelemetryScope {
                            scope_id: row.get(0)?,
                            name: row.get(1)?,
                            description: row.get(2)?,
                            created_at: row.get(3)?,
                            created_by: row.get(4)?,
                            team_id: row.get(5)?,
                            through_sequence: row.get(6)?,
                            filters,
                        })
                    },
                )
                .optional()
                .map_err(map_sql_err)
            })
            .await
    }

    /// Reclaim up to `max_pages` freelist pages via `PRAGMA incremental_vacuum`.
    pub async fn incremental_vacuum(&self, max_pages: u32) -> Result<i64, StorageError> {
        self.with_writer(move |conn| {
            let before: i64 = conn
                .query_row("PRAGMA freelist_count;", [], |row| row.get(0))
                .map_err(map_sql_err)?;
            let auto_vacuum: i64 = conn
                .query_row("PRAGMA auto_vacuum;", [], |row| row.get(0))
                .map_err(map_sql_err)?;
            if auto_vacuum != 2 || before == 0 {
                return Ok(0);
            }
            conn.execute_batch(&format!("PRAGMA incremental_vacuum({max_pages});"))
                .map_err(map_sql_err)?;
            let after: i64 = conn
                .query_row("PRAGMA freelist_count;", [], |row| row.get(0))
                .map_err(map_sql_err)?;
            Ok((before - after).max(0))
        })
        .await
    }

    pub async fn count_expired_rows(
        &self,
        table: RetentionTable,
        cutoff_iso: String,
    ) -> Result<usize, StorageError> {
        let tbl = table.table_name();
        self.readers
            .with_conn(move |conn| {
                let count: i64 = conn
                    .query_row(
                        &format!("SELECT COUNT(*) FROM {tbl} WHERE created_at < ?1"),
                        [cutoff_iso],
                        |row| row.get(0),
                    )
                    .map_err(map_sql_err)?;
                Ok(count.max(0) as usize)
            })
            .await
    }

    pub async fn oldest_row_timestamp(
        &self,
        table: RetentionTable,
    ) -> Result<Option<String>, StorageError> {
        let tbl = table.table_name();
        self.readers
            .with_conn(move |conn| {
                let raw: Option<String> = conn
                    .query_row(&format!("SELECT MIN(created_at) FROM {tbl}"), [], |row| {
                        row.get(0)
                    })
                    .map_err(map_sql_err)?;
                Ok(raw.and_then(|s| {
                    let t = s.trim().to_string();
                    if t.is_empty() { None } else { Some(t) }
                }))
            })
            .await
    }

    pub async fn fetch_expired_pks(
        &self,
        table: RetentionTable,
        cutoff_iso: String,
        limit: usize,
    ) -> Result<Vec<String>, StorageError> {
        let sql = table.fetch_expired_sql(SqlDialect::Sqlite);
        let lim = limit.max(1) as i64;
        self.readers
            .with_conn(move |conn| {
                let mut stmt = conn.prepare(&sql).map_err(map_sql_err)?;
                let rows = stmt
                    .query_map(rusqlite::params![cutoff_iso, lim], |row| {
                        row.get::<_, String>(0)
                    })
                    .map_err(map_sql_err)?;
                let mut out = Vec::new();
                for r in rows {
                    out.push(r.map_err(map_sql_err)?);
                }
                Ok(out)
            })
            .await
    }

    pub async fn delete_rows_by_pks(
        &self,
        table: RetentionTable,
        pks: Vec<String>,
    ) -> Result<usize, StorageError> {
        if pks.is_empty() {
            return Ok(0);
        }
        let tbl = table.table_name();
        let pk = table.pk_column();
        let map_retention_lock = |err: rusqlite::Error| {
            if is_sqlite_retryable_lock(&err) {
                // F9: Map SQLITE_BUSY/SQLITE_LOCKED in retention deletes to LockTimeout
                // (matching Postgres 55P03) so retention defers cleanly instead of failing.
                StorageError::LockTimeout(err.to_string())
            } else {
                map_sql_err(err)
            }
        };
        self.with_writer(move |conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .map_err(map_retention_lock)?;
            let mut deleted = 0usize;
            for chunk in pks.chunks(200) {
                let placeholders = vec!["?"; chunk.len()].join(", ");
                let params: Vec<SqlValue> =
                    chunk.iter().map(|id| SqlValue::Text(id.clone())).collect();
                let changed = tx
                    .execute(
                        &format!("DELETE FROM {tbl} WHERE {pk} IN ({placeholders})"),
                        params_from_iter(params),
                    )
                    .map_err(map_retention_lock)?;
                deleted += changed;
            }
            tx.commit().map_err(map_retention_lock)?;
            Ok(deleted)
        })
        .await
    }

    /// Reject any backup destination that resolves to `self.db_path` (via canonical path or
    /// Unix `(dev, ino)` identity) so `rename()` can never unlink the live SQLite database (F4).
    fn ensure_backup_dest_distinct(&self, dest: &Path) -> Result<(), StorageError> {
        let src_canon = std::fs::canonicalize(&self.db_path).ok();
        if let Ok(dest_canon) = std::fs::canonicalize(dest)
            && src_canon.as_ref().is_some_and(|s| s == &dest_canon)
        {
            return Err(StorageError::InvalidArgument(
                "Backup destination must not overwrite the live SQLite database path.".into(),
            ));
        }
        if let (Some(parent), Some(file_name)) = (dest.parent(), dest.file_name()) {
            let parent_dir = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            if let Ok(parent_canon) = std::fs::canonicalize(parent_dir) {
                let resolved_dest = parent_canon.join(file_name);
                if src_canon.as_ref().is_some_and(|s| s == &resolved_dest) {
                    return Err(StorageError::InvalidArgument(
                        "Backup destination must not overwrite the live SQLite database path."
                            .into(),
                    ));
                }
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            if let (Ok(src_meta), Ok(dest_meta)) =
                (std::fs::metadata(&self.db_path), std::fs::metadata(dest))
                && src_meta.dev() == dest_meta.dev()
                && src_meta.ino() == dest_meta.ino()
            {
                return Err(StorageError::InvalidArgument(
                    "Backup destination must not overwrite the live SQLite database path.".into(),
                ));
            }
        }
        Ok(())
    }

    /// Run an atomic SQLite online hot backup safe under concurrent WAL writers (C21):
    /// - Refuses destinations resolving to the live source database path (F4).
    /// - Uses single-step `Backup::step(-1)` (one WAL snapshot) with bounded Busy/Locked retry so
    ///   active writers never restart or starve the backup.
    /// - Creates the temporary file with mode `0600` on Unix, verifies `PRAGMA integrity_check`,
    ///   cleans up any temp companions (`-journal`, `-wal`, `-shm`) on error, syncs file and
    ///   parent directory, and renames atomically into `dest`.
    pub async fn online_backup(&self, dest: &Path) -> Result<(), StorageError> {
        self.ensure_backup_dest_distinct(dest)?;
        let dest_path = dest.to_path_buf();
        self.readers
            .with_conn(move |src_conn| {
                if let Some(parent) = dest_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)
                        .map_err(|err| StorageError::Io(format!("{}: {err}", parent.display())))?;
                }
                let tmp_path = dest_path.with_extension(format!(
                    "backup.tmp.{}.{}",
                    std::process::id(),
                    uuid::Uuid::new_v4().simple()
                ));
                create_private_temp_file(&tmp_path)?;

                let result = (|| {
                    {
                        let mut dst_conn = Connection::open(&tmp_path).map_err(map_sql_err)?;
                        dst_conn
                            .busy_timeout(Duration::from_millis(SQLITE_BUSY_TIMEOUT_MS))
                            .map_err(map_sql_err)?;
                        let mut succeeded = false;
                        for attempt in 1..=BACKUP_MAX_ATTEMPTS {
                            let step_res = {
                                let backup =
                                    Backup::new(src_conn, &mut dst_conn).map_err(map_sql_err)?;
                                backup.step(-1)
                            };
                            match step_res {
                                Ok(rusqlite::backup::StepResult::Done) => {
                                    succeeded = true;
                                    break;
                                }
                                Ok(_) => {
                                    if attempt == BACKUP_MAX_ATTEMPTS {
                                        break;
                                    }
                                    std::thread::sleep(Duration::from_millis(
                                        BACKUP_RETRY_BACKOFF_MS,
                                    ));
                                }
                                Err(err) if is_sqlite_retryable_lock(&err) => {
                                    if attempt == BACKUP_MAX_ATTEMPTS {
                                        return Err(StorageError::Database(format!(
                                            "Online backup timed out after {BACKUP_MAX_ATTEMPTS} busy/locked attempts: {err}"
                                        )));
                                    }
                                    std::thread::sleep(Duration::from_millis(
                                        BACKUP_RETRY_BACKOFF_MS,
                                    ));
                                }
                                Err(err) => return Err(map_sql_err(err)),
                            }
                        }
                        if !succeeded {
                            return Err(StorageError::Database(format!(
                                "Online backup did not finish within {BACKUP_MAX_ATTEMPTS} attempts."
                            )));
                        }
                        let check: String = dst_conn
                            .query_row("PRAGMA integrity_check;", [], |row| row.get(0))
                            .map_err(map_sql_err)?;
                        if !check.eq_ignore_ascii_case("ok") {
                            return Err(StorageError::Database(format!(
                                "Backup integrity check failed: {check}"
                            )));
                        }
                    }
                    let file = std::fs::File::open(&tmp_path)
                        .map_err(|err| StorageError::Io(err.to_string()))?;
                    file.sync_all()
                        .map_err(|err| StorageError::Io(err.to_string()))?;
                    drop(file);
                    std::fs::rename(&tmp_path, &dest_path)
                        .map_err(|err| StorageError::Io(err.to_string()))?;
                    if let Some(parent) = dest_path.parent()
                        && !parent.as_os_str().is_empty()
                        && let Ok(dir_handle) = std::fs::File::open(parent)
                    {
                        let _ = dir_handle.sync_all();
                    }
                    Ok(())
                })();

                if result.is_err() {
                    cleanup_temp_sqlite_files(&tmp_path);
                }
                result
            })
            .await
    }

    /// Collect SQLite integrity, WAL, and page diagnostics for `doctor`.
    #[cfg(test)]
    pub(crate) async fn set_busy_timeout_for_test(
        &self,
        timeout: Duration,
    ) -> Result<(), StorageError> {
        self.with_writer(move |conn| conn.busy_timeout(timeout).map_err(map_sql_err))
            .await
    }

    pub async fn diagnostics(
        &self,
        full_integrity: bool,
    ) -> Result<SqliteDiagnostics, StorageError> {
        self.readers
            .with_conn(move |conn| {
                let (pragma_sql, check_kind) = if full_integrity {
                    ("PRAGMA integrity_check;", "integrity_check")
                } else {
                    ("PRAGMA quick_check(1);", "quick_check")
                };
                let integrity: String = conn
                    .query_row(pragma_sql, [], |row| row.get(0))
                    .map_err(map_sql_err)?;
                let journal_mode: String = conn
                    .query_row("PRAGMA journal_mode;", [], |row| row.get(0))
                    .map_err(map_sql_err)?;
                let auto_vacuum: i64 = conn
                    .query_row("PRAGMA auto_vacuum;", [], |row| row.get(0))
                    .map_err(map_sql_err)?;
                let page_count: i64 = conn
                    .query_row("PRAGMA page_count;", [], |row| row.get(0))
                    .map_err(map_sql_err)?;
                let freelist_count: i64 = conn
                    .query_row("PRAGMA freelist_count;", [], |row| row.get(0))
                    .map_err(map_sql_err)?;
                Ok(SqliteDiagnostics {
                    integrity_ok: integrity.eq_ignore_ascii_case("ok"),
                    integrity_message: integrity,
                    integrity_check_kind: check_kind.to_string(),
                    journal_mode,
                    auto_vacuum,
                    page_count,
                    freelist_count,
                })
            })
            .await
    }
}

fn sqlite_usage_group_expr(group_by: UsageGroupBy) -> &'static str {
    match group_by {
        UsageGroupBy::Model => {
            "CASE WHEN provider IS NOT NULL AND provider != '' AND model_id IS NOT NULL AND model_id != '' \
             THEN provider || '/' || model_id \
             WHEN model_id IS NOT NULL AND model_id != '' THEN model_id \
             WHEN provider IS NOT NULL AND provider != '' THEN provider || '/unknown' \
             ELSE 'unknown' END"
        }
        UsageGroupBy::Provider => "COALESCE(NULLIF(provider, ''), 'unknown')",
        UsageGroupBy::Agent => "COALESCE(NULLIF(agent_name, ''), NULLIF(agent_id, ''), 'unknown')",
        UsageGroupBy::AgentType => "COALESCE(NULLIF(named_agent_type, ''), 'unknown')",
        UsageGroupBy::Task => {
            "COALESCE(NULLIF(top_level_task_id, ''), NULLIF(task_id, ''), 'unknown')"
        }
        UsageGroupBy::Objective => "COALESCE(NULLIF(objective_id, ''), 'unscoped')",
        UsageGroupBy::Schedule => "COALESCE(NULLIF(schedule_id, ''), 'unscoped')",
        UsageGroupBy::Day => "SUBSTR(created_at, 1, 10)",
    }
}

fn append_sqlite_turn_filters(
    sql: &mut String,
    params: &mut Vec<SqlValue>,
    filter: &TelemetryQueryFilter,
) {
    apply_sqlite_visibility_filter(sql, params, &filter.visibility);
    if let Some(v) = filter.team_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND team_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.since.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND created_at >= ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.until.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND created_at <= ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(seq) = filter.through_sequence {
        sql.push_str(" AND COALESCE(ingest_seq, 0) <= ?");
        params.push(SqlValue::Integer(seq));
    }
    if let Some(v) = filter.task_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND task_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter
        .top_level_task_id
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        sql.push_str(" AND top_level_task_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.conversation_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND conversation_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.agent_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND agent_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.named_agent_type.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND named_agent_type = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.provider.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND provider = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.model_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND model_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.trace_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND trace_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
}

fn append_sqlite_action_filters(
    sql: &mut String,
    params: &mut Vec<SqlValue>,
    filter: &TelemetryQueryFilter,
) {
    apply_sqlite_visibility_filter(sql, params, &filter.visibility);
    if let Some(v) = filter.team_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND team_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.since.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND created_at >= ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.until.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND created_at <= ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(seq) = filter.through_sequence {
        sql.push_str(" AND COALESCE(ingest_seq, 0) <= ?");
        params.push(SqlValue::Integer(seq));
    }
    if let Some(v) = filter.task_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND task_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter
        .top_level_task_id
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        sql.push_str(" AND top_level_task_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.conversation_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND conversation_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.agent_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND agent_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.named_agent_type.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND named_agent_type = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.tool_name.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND tool_name = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.action_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND action_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.trace_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND trace_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
}

fn append_sqlite_span_filters(
    sql: &mut String,
    params: &mut Vec<SqlValue>,
    filter: &TelemetryQueryFilter,
) {
    apply_sqlite_visibility_filter(sql, params, &filter.visibility);
    if let Some(v) = filter.team_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND team_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.since.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND created_at >= ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.until.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND created_at <= ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(seq) = filter.through_sequence {
        sql.push_str(" AND COALESCE(ingest_seq, 0) <= ?");
        params.push(SqlValue::Integer(seq));
    }
    if let Some(v) = filter.task_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND task_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter
        .top_level_task_id
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        sql.push_str(" AND top_level_task_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.agent_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND agent_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
    if let Some(v) = filter.trace_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(" AND trace_id = ?");
        params.push(SqlValue::Text(v.to_string()));
    }
}

fn row_to_sqlite_action(row: &rusqlite::Row<'_>) -> rusqlite::Result<TelemetryActionEvent> {
    let vis_raw: String = row.get(8)?;
    let phase_raw: String = row.get(20)?;
    let attempt_raw: i64 = row.get(25)?;
    let redaction_raw: i64 = row.get(32)?;
    let meta_raw: String = row.get(35)?;
    let metadata =
        serde_json::from_str::<Value>(&meta_raw).unwrap_or_else(|_| Value::Object(Map::new()));
    Ok(TelemetryActionEvent {
        action_event_id: row.get(0)?,
        action_id: row.get(1)?,
        raw_tool_use_id: row.get(2)?,
        input_fingerprint: row.get(3)?,
        ingest_seq: Some(row.get(4)?),
        created_at: row.get(5)?,
        team_id: row.get(6)?,
        owner_canonical_user_id: row.get(7)?,
        visibility_scope: VisibilityScope::from_db_str(&vis_raw),
        conversation_id: row.get(9)?,
        top_level_task_id: row.get(10)?,
        task_id: row.get(11)?,
        parent_task_id: row.get(12)?,
        objective_id: row.get(13)?,
        agent_id: row.get(14)?,
        agent_name: row.get(15)?,
        named_agent_type: row.get(16)?,
        tool_name: row.get(17)?,
        catalog_tool_id: row.get(18)?,
        operation_name: row.get(19)?,
        phase: ActionPhase::from_db_str(&phase_raw).unwrap_or(ActionPhase::Proposed),
        status: row.get(21)?,
        duration_ms: row.get(22)?,
        error_kind: row.get(23)?,
        denial_reason: row.get(24)?,
        attempt_number: attempt_raw.max(1) as u32,
        redacted_input_preview: row.get(26)?,
        redacted_output_preview: row.get(27)?,
        debug_input_preview: row.get(28)?,
        debug_output_preview: row.get(29)?,
        input_bytes: row.get(30)?,
        output_bytes: row.get(31)?,
        redaction_applied: redaction_raw != 0,
        trace_id: row.get(33)?,
        span_id: row.get(34)?,
        metadata,
    })
}

fn apply_sqlite_visibility_filter(
    sql: &mut String,
    params: &mut Vec<SqlValue>,
    visibility: &TelemetryVisibilityFilter,
) {
    match visibility {
        TelemetryVisibilityFilter::All => {}
        TelemetryVisibilityFilter::NoPrivateUnowned => {
            sql.push_str(" AND visibility_scope != 'private_unowned'");
        }
        TelemetryVisibilityFilter::PersonOrShared {
            owner_canonical_user_id,
        } => {
            sql.push_str(
                " AND ((visibility_scope = 'person' AND owner_canonical_user_id = ?) \
                 OR visibility_scope IN ('team', 'system'))",
            );
            params.push(SqlValue::Text(owner_canonical_user_id.clone()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ActionPhase, TaskActivityStage, TaskActivityType, UsageStatus};
    use serde_json::json;
    use std::task::{Context, Waker};
    use tempfile::tempdir;

    fn sample_event(id: &str, created_at: &str, seq: i64) -> TaskActivityEvent {
        TaskActivityEvent {
            activity_event_id: id.to_string(),
            message_class: "TaskActivityEvent".to_string(),
            created_at: created_at.to_string(),
            sequence: seq,
            team_id: Some("team_test".to_string()),
            manager_agent_id: Some("mgr-1".to_string()),
            manager_name: Some("Lisa".to_string()),
            top_level_task_id: Some("root-1".to_string()),
            task_id: Some("root-1".to_string()),
            parent_task_id: None,
            objective_id: Some("obj-1".to_string()),
            objective_title: Some("Ship Rust telemetry".to_string()),
            correlation_id: Some("corr-1".to_string()),
            conversation_id: Some("conv-1".to_string()),
            session_key: Some("sess-1".to_string()),
            agent_id: Some("mgr-1".to_string()),
            agent_name: Some("Lisa".to_string()),
            named_agent_type: Some("TeamArchitect".to_string()),
            activity_type: TaskActivityType::ToolPhase,
            stage: TaskActivityStage::Running,
            summary: format!("Summary {id}"),
            detail: Some("detail text".to_string()),
            user_visible: true,
            trace_id: Some("trace-1".to_string()),
            span_id: Some("span-1".to_string()),
            details: json!({"tool_name": "file_read"}),
        }
    }

    fn checked_ev(e: TaskActivityEvent) -> Checked<TaskActivityEvent> {
        e.into_checked().unwrap()
    }

    fn checked_evs(events: Vec<TaskActivityEvent>) -> Vec<Checked<TaskActivityEvent>> {
        events.into_iter().map(checked_ev).collect()
    }

    fn repo_path(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }

    fn extract_activity_events_ddl(fixture_rel: &str) -> String {
        let content = std::fs::read_to_string(repo_path(fixture_rel)).expect("upgrade fixture");
        let lines: Vec<&str> = content
            .lines()
            .filter(|line| {
                line.starts_with("CREATE TABLE activity_events")
                    || line.starts_with("CREATE INDEX idx_activity_events_")
            })
            .collect();
        assert!(!lines.is_empty());
        lines.join("\n")
    }

    #[tokio::test]
    async fn abandoned_reads_and_panics_never_exhaust_reader_pool_or_poison_writer() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("pool.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();

        // Poll and immediately drop 8 reads (> pool size 4) to prove zero connection leaks (C20).
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        for _ in 0..8 {
            let mut fut = Box::pin(store.get_health());
            let _ = fut.as_mut().poll(&mut cx);
            drop(fut);
        }
        // Allow spawned blocking tasks to finish returning connections.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(store.get_health().await.unwrap().total_events, 0);

        // Make one reader closure and one writer closure panic; subsequent ops still work (C20).
        let read_err = store
            .readers
            .with_conn(|_| -> Result<(), StorageError> { panic!("boom reader") })
            .await;
        assert!(read_err.is_err());
        let write_err = store
            .with_writer(|_| -> Result<(), StorageError> { panic!("boom writer") })
            .await;
        assert!(write_err.is_err());

        assert_eq!(
            store
                .upsert_activity_events(vec![checked_ev(sample_event(
                    "evt-after-panic",
                    "2026-04-01T00:00:00Z",
                    1
                ))])
                .await
                .unwrap(),
            1
        );
        assert_eq!(store.get_health().await.unwrap().total_events, 1);
    }

    #[tokio::test]
    async fn fresh_database_enables_incremental_auto_vacuum_and_reclaims_pages() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("vacuum.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();
        let diag = store.diagnostics(false).await.unwrap();
        assert_eq!(diag.auto_vacuum, 2, "expected auto_vacuum=INCREMENTAL (2)");
        assert!(diag.journal_mode.eq_ignore_ascii_case("wal"));

        let events: Vec<TaskActivityEvent> = (0..400)
            .map(|i| {
                let mut e = sample_event(&format!("evt-vac-{i}"), "2026-04-01T00:00:00Z", i);
                e.detail = Some("x".repeat(1000));
                e
            })
            .collect();
        assert_eq!(
            store
                .upsert_activity_events(checked_evs(events))
                .await
                .unwrap(),
            400
        );

        store
            .with_writer(|conn| {
                conn.execute("DELETE FROM activity_events", [])
                    .map_err(map_sql_err)?;
                Ok(())
            })
            .await
            .unwrap();

        let reclaimed = store.incremental_vacuum(10_000).await.unwrap();
        assert!(
            reclaimed > 0,
            "expected incremental_vacuum to reclaim pages"
        );
    }

    #[tokio::test]
    async fn concurrent_first_opens_of_0_10_fixture_all_succeed() {
        let ddl = extract_activity_events_ddl("tests/fixtures/upgrade/0.10-sqlite.sql");
        for round in 0..5 {
            let dir = tempdir().unwrap();
            let db_path = dir.path().join(format!("race_{round}.db"));
            {
                let conn = Connection::open(&db_path).unwrap();
                conn.execute_batch(&ddl).unwrap();
            }
            let mut tasks = Vec::new();
            for _ in 0..4 {
                let p = db_path.clone();
                tasks.push(tokio::spawn(async move { SqliteStore::open_rw(&p).await }));
            }
            for task in tasks {
                let res = task.await.unwrap();
                assert!(
                    res.is_ok(),
                    "concurrent open failed on round {round}: {:?}",
                    res.err()
                );
            }
        }
    }

    #[tokio::test]
    async fn upgrades_0_10_fixture_using_real_python_full_event_json() {
        let py_legacy_json = std::fs::read_to_string(repo_path(
            "tests/fixtures/telemetry_legacy_activity_event.json",
        ))
        .expect("python legacy fixture");

        for fixture in ["tests/fixtures/upgrade/0.10-sqlite.sql"] {
            let dir = tempdir().unwrap();
            let db_path = dir.path().join("legacy.db");
            let ddl = extract_activity_events_ddl(fixture);
            {
                let conn = Connection::open(&db_path).unwrap();
                conn.execute_batch(&ddl).unwrap();
                conn.execute(
                    "INSERT INTO activity_events (
                        activity_event_id, created_at, sequence, team_id, activity_type, stage,
                        summary, user_visible, details_json, full_event_json
                    ) VALUES ('evt-legacy-py', '2026-04-01T10:00:00+00:00', 1, 'team_test',
                              'tool_phase', 'running', 'stale column', 1, '{}', ?1)",
                    [py_legacy_json.trim()],
                )
                .unwrap();
            }

            assert!(matches!(
                SqliteStore::open_readonly(&db_path).await,
                Err(StorageError::SchemaTooOld(_))
            ));

            let store = SqliteStore::open_rw(&db_path).await.unwrap();
            let new_evt = sample_event("evt-new", "2026-04-02T10:00:00+00:00", 2);
            assert_eq!(
                store
                    .upsert_activity_events(vec![checked_ev(new_evt.clone())])
                    .await
                    .unwrap(),
                1
            );
            // Duplicate insert is a no-op and does not advance telemetry_seq (C32).
            let seq_after_insert = store.current_max_seq().await.unwrap();
            assert_eq!(
                store
                    .upsert_activity_events(vec![checked_ev(new_evt)])
                    .await
                    .unwrap(),
                0
            );
            assert_eq!(store.current_max_seq().await.unwrap(), seq_after_insert);

            // Newly written activity rows keep full_event_json empty (brief constraint, C32).
            {
                let conn = Connection::open(&db_path).unwrap();
                let full_json: String = conn
                    .query_row(
                        "SELECT full_event_json FROM activity_events WHERE activity_event_id = 'evt-new'",
                        [],
                        |r| r.get(0),
                    )
                    .unwrap();
                assert_eq!(full_json, "");
            }

            // Recent list returns new row then legacy row in newest-first order (C32).
            let all_events = store
                .list_recent_events(RecentEventsFilter {
                    limit: 10,
                    ..Default::default()
                })
                .await
                .unwrap();
            assert_eq!(all_events.len(), 2);
            assert_eq!(all_events[0].activity_event_id, "evt-new");
            assert_eq!(all_events[1].activity_event_id, "evt-legacy-py");

            let pre_upgrade = store
                .list_recent_events(RecentEventsFilter {
                    limit: 10,
                    through_sequence: Some(0),
                    ..Default::default()
                })
                .await
                .unwrap();
            assert_eq!(pre_upgrade.len(), 1);
            assert_eq!(pre_upgrade[0].activity_event_id, "evt-legacy-py");
            assert_eq!(
                pre_upgrade[0].summary,
                "Legacy event written by Python model_dump_json"
            );
            assert_eq!(pre_upgrade[0].details["nested"]["ok"], json!(true));
        }
    }

    fn select_row_map(
        conn: &Connection,
        sql: &str,
        param: &str,
    ) -> HashMap<String, rusqlite::types::Value> {
        let mut stmt = conn.prepare(sql).unwrap();
        let names: Vec<String> = stmt.column_names().map(str::to_string).collect();
        stmt.query_row([param], |row| {
            let mut map = HashMap::with_capacity(names.len());
            for (idx, name) in names.iter().enumerate() {
                map.insert(name.clone(), row.get::<_, rusqlite::types::Value>(idx)?);
            }
            Ok(map)
        })
        .unwrap()
    }

    #[tokio::test]
    async fn round_trips_turns_actions_spans_scopes_filters_and_readonly_refusal() {
        use rusqlite::types::Value as SqlVal;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("roundtrip.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();

        // 1. Turns round-trip (ALL 37 columns verified with distinct values) + duplicate idempotency.
        let turn = TelemetryTurnRecord {
            turn_id: "turn-rt-1".into(),
            ingest_seq: None,
            created_at: "2026-04-01T12:00:00Z".into(),
            team_id: Some("team_a".into()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: Some("conv-a".into()),
            top_level_task_id: Some("top-a".into()),
            task_id: Some("task-a".into()),
            parent_task_id: Some("parent-a".into()),
            objective_id: Some("obj-a".into()),
            schedule_id: Some("sched-a".into()),
            agent_id: Some("agent-a".into()),
            agent_name: Some("LeadA".into()),
            named_agent_type: Some("TeamArchitect".into()),
            provider: Some("anthropic".into()),
            model_id: Some("claude-sonnet-4".into()),
            usage_status: UsageStatus::Observed,
            input_tokens: Some(100),
            output_tokens: Some(50),
            total_tokens: Some(150),
            cache_read_tokens: Some(20),
            cache_write_tokens: Some(10),
            reasoning_tokens: Some(5),
            latency_ms: Some(420),
            first_token_ms: Some(110),
            cycle_count: Some(2),
            tool_call_count: Some(3),
            failover_occurred: true,
            failover_from_model: Some("model-1".into()),
            failover_to_model: Some("claude-sonnet-4-fo".into()),
            failover_reason: Some("rate_limit".into()),
            outcome: Some("completed".into()),
            error_kind: Some("TransientError".into()),
            trace_id: Some("tr-turn-a".into()),
            span_id: Some("sp-turn-a".into()),
            metadata: json!({"k": "v"}),
        }
        .into_checked(512)
        .unwrap();
        assert_eq!(store.upsert_turns(vec![turn.clone()]).await.unwrap(), 1);
        let seq_after_turn = store.current_max_seq().await.unwrap();
        assert_eq!(store.upsert_turns(vec![turn]).await.unwrap(), 0);
        assert_eq!(store.current_max_seq().await.unwrap(), seq_after_turn);

        {
            let conn = Connection::open(&db_path).unwrap();
            let row = select_row_map(
                &conn,
                "SELECT * FROM telemetry_turns WHERE turn_id = ?1",
                "turn-rt-1",
            );
            assert_eq!(row.len(), 37);
            let expected: Vec<(&str, SqlVal)> = vec![
                ("turn_id", SqlVal::Text("turn-rt-1".into())),
                ("ingest_seq", SqlVal::Integer(seq_after_turn)),
                (
                    "created_at",
                    SqlVal::Text("2026-04-01T12:00:00.000000+00:00".into()),
                ),
                ("team_id", SqlVal::Text("team_a".into())),
                ("owner_canonical_user_id", SqlVal::Text("alice".into())),
                ("visibility_scope", SqlVal::Text("person".into())),
                ("conversation_id", SqlVal::Text("conv-a".into())),
                ("top_level_task_id", SqlVal::Text("top-a".into())),
                ("task_id", SqlVal::Text("task-a".into())),
                ("parent_task_id", SqlVal::Text("parent-a".into())),
                ("objective_id", SqlVal::Text("obj-a".into())),
                ("schedule_id", SqlVal::Text("sched-a".into())),
                ("agent_id", SqlVal::Text("agent-a".into())),
                ("agent_name", SqlVal::Text("LeadA".into())),
                ("named_agent_type", SqlVal::Text("TeamArchitect".into())),
                ("provider", SqlVal::Text("anthropic".into())),
                ("model_id", SqlVal::Text("claude-sonnet-4".into())),
                ("usage_status", SqlVal::Text("observed".into())),
                ("input_tokens", SqlVal::Integer(100)),
                ("output_tokens", SqlVal::Integer(50)),
                ("total_tokens", SqlVal::Integer(150)),
                ("cache_read_tokens", SqlVal::Integer(20)),
                ("cache_write_tokens", SqlVal::Integer(10)),
                ("reasoning_tokens", SqlVal::Integer(5)),
                ("latency_ms", SqlVal::Integer(420)),
                ("first_token_ms", SqlVal::Integer(110)),
                ("cycle_count", SqlVal::Integer(2)),
                ("tool_call_count", SqlVal::Integer(3)),
                ("failover_occurred", SqlVal::Integer(1)),
                ("failover_from_model", SqlVal::Text("model-1".into())),
                (
                    "failover_to_model",
                    SqlVal::Text("claude-sonnet-4-fo".into()),
                ),
                ("failover_reason", SqlVal::Text("rate_limit".into())),
                ("outcome", SqlVal::Text("completed".into())),
                ("error_kind", SqlVal::Text("TransientError".into())),
                ("trace_id", SqlVal::Text("tr-turn-a".into())),
                ("span_id", SqlVal::Text("sp-turn-a".into())),
                ("metadata_json", SqlVal::Text(r#"{"k":"v"}"#.into())),
            ];
            for (col, val) in expected {
                assert_eq!(row.get(col), Some(&val), "turn column mismatch: {col}");
            }
        }

        // 2. Actions round-trip (ALL 36 columns verified) + duplicate idempotency + attempt 2.
        let mk_action = |attempt: u32| {
            TelemetryActionEvent {
                action_event_id: String::new(),
                action_id: "op_call_1".into(),
                raw_tool_use_id: Some("tu_1".into()),
                input_fingerprint: Some("fp_1".into()),
                ingest_seq: None,
                created_at: "2026-04-01T12:00:01Z".into(),
                team_id: Some("team_a".into()),
                owner_canonical_user_id: Some("alice".into()),
                visibility_scope: VisibilityScope::Person,
                conversation_id: Some("conv-act".into()),
                top_level_task_id: Some("top-act".into()),
                task_id: Some("task-act".into()),
                parent_task_id: Some("parent-act".into()),
                objective_id: Some("obj-act".into()),
                agent_id: Some("agent-act".into()),
                agent_name: Some("LeadAct".into()),
                named_agent_type: Some("WorkerAct".into()),
                tool_name: "file_read".into(),
                catalog_tool_id: Some("fn:files".into()),
                operation_name: Some("read_text".into()),
                phase: ActionPhase::Denied,
                status: Some("denied".into()),
                duration_ms: Some(35),
                error_kind: Some("PolicyError".into()),
                denial_reason: Some("missing_scope".into()),
                attempt_number: attempt,
                redacted_input_preview: Some("path=/tmp/a".into()),
                redacted_output_preview: Some("blocked".into()),
                debug_input_preview: Some("debug-in".into()),
                debug_output_preview: Some("debug-out".into()),
                input_bytes: Some(12),
                output_bytes: Some(7),
                redaction_applied: true,
                trace_id: Some("tr-act-a".into()),
                span_id: Some("sp-act-a".into()),
                metadata: json!({"step": 1}),
            }
            .into_checked(512, true, 4096)
            .unwrap()
        };
        let a1 = mk_action(1);
        let a1_id = a1.inner().action_event_id.clone();
        let a2 = mk_action(2);
        assert_eq!(store.upsert_actions(vec![a1.clone()]).await.unwrap(), 1);
        let seq_after_a1 = store.current_max_seq().await.unwrap();
        assert_eq!(store.upsert_actions(vec![a1]).await.unwrap(), 0);
        assert_eq!(store.current_max_seq().await.unwrap(), seq_after_a1);
        assert_eq!(store.upsert_actions(vec![a2]).await.unwrap(), 1);

        {
            let conn = Connection::open(&db_path).unwrap();
            let row = select_row_map(
                &conn,
                "SELECT * FROM telemetry_actions WHERE action_event_id = ?1",
                &a1_id,
            );
            assert_eq!(row.len(), 36);
            let expected: Vec<(&str, SqlVal)> = vec![
                ("action_event_id", SqlVal::Text(a1_id.clone())),
                ("action_id", SqlVal::Text("op_call_1".into())),
                ("raw_tool_use_id", SqlVal::Text("tu_1".into())),
                ("input_fingerprint", SqlVal::Text("fp_1".into())),
                ("ingest_seq", SqlVal::Integer(seq_after_a1)),
                (
                    "created_at",
                    SqlVal::Text("2026-04-01T12:00:01.000000+00:00".into()),
                ),
                ("team_id", SqlVal::Text("team_a".into())),
                ("owner_canonical_user_id", SqlVal::Text("alice".into())),
                ("visibility_scope", SqlVal::Text("person".into())),
                ("conversation_id", SqlVal::Text("conv-act".into())),
                ("top_level_task_id", SqlVal::Text("top-act".into())),
                ("task_id", SqlVal::Text("task-act".into())),
                ("parent_task_id", SqlVal::Text("parent-act".into())),
                ("objective_id", SqlVal::Text("obj-act".into())),
                ("agent_id", SqlVal::Text("agent-act".into())),
                ("agent_name", SqlVal::Text("LeadAct".into())),
                ("named_agent_type", SqlVal::Text("WorkerAct".into())),
                ("tool_name", SqlVal::Text("file_read".into())),
                ("catalog_tool_id", SqlVal::Text("fn:files".into())),
                ("operation_name", SqlVal::Text("read_text".into())),
                ("phase", SqlVal::Text("denied".into())),
                ("status", SqlVal::Text("denied".into())),
                ("duration_ms", SqlVal::Integer(35)),
                ("error_kind", SqlVal::Text("PolicyError".into())),
                ("denial_reason", SqlVal::Text("missing_scope".into())),
                ("attempt_number", SqlVal::Integer(1)),
                ("redacted_input_preview", SqlVal::Text("path=/tmp/a".into())),
                ("redacted_output_preview", SqlVal::Text("blocked".into())),
                ("debug_input_preview", SqlVal::Text("debug-in".into())),
                ("debug_output_preview", SqlVal::Text("debug-out".into())),
                ("input_bytes", SqlVal::Integer(12)),
                ("output_bytes", SqlVal::Integer(7)),
                ("redaction_applied", SqlVal::Integer(1)),
                ("trace_id", SqlVal::Text("tr-act-a".into())),
                ("span_id", SqlVal::Text("sp-act-a".into())),
                ("metadata_json", SqlVal::Text(r#"{"step":1}"#.into())),
            ];
            for (col, val) in expected {
                assert_eq!(row.get(col), Some(&val), "action column mismatch: {col}");
            }
        }

        // 3. Spans round-trip (ALL 24 columns verified) + duplicate idempotency.
        let span = TelemetrySpan {
            span_row_id: String::new(),
            ingest_seq: None,
            trace_id: "tr-span-rt".into(),
            span_id: "sp-span-rt".into(),
            parent_span_id: Some("sp-parent-rt".into()),
            service_name: Some("ua-worker".into()),
            scope_name: Some("strands.telemetry.tracer".into()),
            name: "execute_tool".into(),
            kind: 2,
            start_time_unix_nano: 1_700_000_000_000_000_000,
            end_time_unix_nano: 1_700_000_000_045_000_000,
            duration_ms: 45,
            status_code: 2,
            status_message: Some("tool failed".into()),
            created_at: "2026-04-01T12:00:02Z".into(),
            team_id: Some("team_span".into()),
            owner_canonical_user_id: Some("bob".into()),
            visibility_scope: VisibilityScope::Person,
            top_level_task_id: Some("top-span".into()),
            task_id: Some("task-span".into()),
            agent_id: Some("agent-span".into()),
            attributes: json!({"gen_ai.operation.name": "execute_tool", "gen_ai.prompt": "DROP ME"}),
            events: vec![
                json!({"name": "exception", "attributes": {"exception.type": "ValueError"}}),
                json!({"name": "gen_ai.user.message", "attributes": {"content": "DROP ME"}}),
            ],
            resource: json!({"service.name": "ua-worker", "process.command_line": "DROP ME"}),
        }
        .into_checked()
        .unwrap();
        let span_row_id = span.inner().span_row_id.clone();
        assert_eq!(store.upsert_spans(vec![span.clone()]).await.unwrap(), 1);
        let seq_after_span = store.current_max_seq().await.unwrap();
        assert_eq!(store.upsert_spans(vec![span]).await.unwrap(), 0);
        assert_eq!(store.current_max_seq().await.unwrap(), seq_after_span);

        {
            let conn = Connection::open(&db_path).unwrap();
            let row = select_row_map(
                &conn,
                "SELECT * FROM telemetry_spans WHERE span_row_id = ?1",
                &span_row_id,
            );
            assert_eq!(row.len(), 24);
            let expected: Vec<(&str, SqlVal)> = vec![
                ("span_row_id", SqlVal::Text("tr-span-rt:sp-span-rt".into())),
                ("ingest_seq", SqlVal::Integer(seq_after_span)),
                ("trace_id", SqlVal::Text("tr-span-rt".into())),
                ("span_id", SqlVal::Text("sp-span-rt".into())),
                ("parent_span_id", SqlVal::Text("sp-parent-rt".into())),
                ("service_name", SqlVal::Text("ua-worker".into())),
                (
                    "scope_name",
                    SqlVal::Text("strands.telemetry.tracer".into()),
                ),
                ("name", SqlVal::Text("execute_tool".into())),
                ("kind", SqlVal::Integer(2)),
                (
                    "start_time_unix_nano",
                    SqlVal::Integer(1_700_000_000_000_000_000),
                ),
                (
                    "end_time_unix_nano",
                    SqlVal::Integer(1_700_000_000_045_000_000),
                ),
                ("duration_ms", SqlVal::Integer(45)),
                ("status_code", SqlVal::Integer(2)),
                ("status_message", SqlVal::Text("tool failed".into())),
                (
                    "created_at",
                    SqlVal::Text("2026-04-01T12:00:02.000000+00:00".into()),
                ),
                ("team_id", SqlVal::Text("team_span".into())),
                ("owner_canonical_user_id", SqlVal::Text("bob".into())),
                ("visibility_scope", SqlVal::Text("person".into())),
                ("top_level_task_id", SqlVal::Text("top-span".into())),
                ("task_id", SqlVal::Text("task-span".into())),
                ("agent_id", SqlVal::Text("agent-span".into())),
                (
                    "attributes_json",
                    SqlVal::Text(r#"{"gen_ai.operation.name":"execute_tool"}"#.into()),
                ),
                (
                    "resource_json",
                    SqlVal::Text(r#"{"service.name":"ua-worker"}"#.into()),
                ),
            ];
            for (col, val) in expected {
                assert_eq!(row.get(col), Some(&val), "span column mismatch: {col}");
            }
            let events_text = match row.get("events_json") {
                Some(SqlVal::Text(s)) => s.as_str(),
                other => panic!("expected Text for events_json, got {other:?}"),
            };
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(events_text).unwrap(),
                json!([{"name": "exception", "attributes": {"exception.type": "ValueError"}}]),
                "span column mismatch: events_json"
            );
        }

        // 4. Scopes CRUD.
        let scope = TelemetryScope {
            scope_id: "scope-1".into(),
            name: "baseline".into(),
            description: Some("frozen snapshot".into()),
            created_at: "2026-04-01T12:05:00Z".into(),
            created_by: Some("admin".into()),
            team_id: Some("team_a".into()),
            through_sequence: store.current_max_seq().await.unwrap(),
            filters: json!({"agent_type": "TeamArchitect"}),
        };
        store.create_scope(scope.clone()).await.unwrap();
        assert_eq!(
            store.get_scope("scope-1".into()).await.unwrap(),
            Some(scope)
        );
        assert_eq!(store.get_scope("missing".into()).await.unwrap(), None);
        assert_eq!(
            store
                .list_scopes(Some("team_a".into()))
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            store
                .list_scopes(Some("team_b".into()))
                .await
                .unwrap()
                .len(),
            0
        );

        // 4. Activity filters (THINKING exclusion, team, conversation, latest top-level task).
        let mut thinking = sample_event("evt-think-1", "2026-04-01T12:10:00Z", 1);
        thinking.activity_type = TaskActivityType::Thinking;
        thinking.user_visible = false;
        let visible = sample_event("evt-vis-1", "2026-04-01T12:11:00Z", 2);
        store
            .upsert_activity_events(checked_evs(vec![thinking, visible]))
            .await
            .unwrap();

        let filtered = store
            .list_recent_events(RecentEventsFilter {
                limit: 10,
                team_id: Some("team_test".into()),
                exclude_activity_types: vec!["thinking".into()],
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].activity_event_id, "evt-vis-1");

        let latest_root = store
            .find_latest_top_level_task_id(
                "conv-1".into(),
                Some("team_test".into()),
                Some("2026-04-01T12:00:00Z".into()),
            )
            .await
            .unwrap();
        assert_eq!(latest_root.as_deref(), Some("root-1"));

        // 5. Read-only store refuses writes.
        let ro = SqliteStore::open_readonly(&db_path).await.unwrap();
        assert!(matches!(
            ro.upsert_activity_events(vec![checked_ev(sample_event(
                "evt-ro",
                "2026-04-01T12:12:00Z",
                3
            ))])
            .await,
            Err(StorageError::InvalidArgument(_))
        ));
    }

    fn mk_test_span(
        trace_id: &str,
        span_id: &str,
        team_id: Option<&str>,
        scope: VisibilityScope,
        owner: Option<&str>,
    ) -> Checked<TelemetrySpan> {
        TelemetrySpan {
            span_row_id: String::new(),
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
            status_code: 1,
            status_message: None,
            created_at: "2026-04-01T00:00:01Z".into(),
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
        .into_checked()
        .unwrap()
    }

    #[tokio::test]
    async fn span_trace_visibility_propagates_both_forward_and_retroactively() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("propagate.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();

        // Retroactive propagation: unstamped child arrives BEFORE stamped wrapper.
        store
            .upsert_spans(vec![mk_test_span(
                "tr-retro",
                "child-before",
                None,
                VisibilityScope::PrivateUnowned,
                None,
            )])
            .await
            .unwrap();
        store
            .upsert_spans(vec![mk_test_span(
                "tr-retro",
                "wrapper",
                Some("team_alpha"),
                VisibilityScope::Person,
                Some("alice"),
            )])
            .await
            .unwrap();
        // Forward propagation: unstamped child arrives AFTER stamped wrapper (and in a later batch).
        store
            .upsert_spans(vec![mk_test_span(
                "tr-retro",
                "child-after",
                None,
                VisibilityScope::PrivateUnowned,
                None,
            )])
            .await
            .unwrap();

        let conn = Connection::open(&db_path).unwrap();
        for sid in ["child-before", "wrapper", "child-after"] {
            let (vis, owner, team): (String, Option<String>, Option<String>) = conn
                .query_row(
                    "SELECT visibility_scope, owner_canonical_user_id, team_id
                     FROM telemetry_spans WHERE trace_id = 'tr-retro' AND span_id = ?1",
                    [sid],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .unwrap();
            assert_eq!(vis, "person", "span {sid} should inherit person scope");
            assert_eq!(owner.as_deref(), Some("alice"), "span {sid} owner");
            assert_eq!(team.as_deref(), Some("team_alpha"), "span {sid} team");
        }

        // C31/C34: Verify both lookup_trace_stamp queries run from the covering index.
        for sql in [
            "EXPLAIN QUERY PLAN
             SELECT DISTINCT visibility_scope, owner_canonical_user_id
             FROM telemetry_spans
             WHERE trace_id = 'tr-retro' AND visibility_scope != 'private_unowned'
             LIMIT 2",
            "EXPLAIN QUERY PLAN
             SELECT DISTINCT team_id
             FROM telemetry_spans
             WHERE trace_id = 'tr-retro' AND visibility_scope != 'private_unowned' AND team_id IS NOT NULL
             LIMIT 2",
        ] {
            let mut plan_stmt = conn.prepare(sql).unwrap();
            let plan_lines: Vec<String> = plan_stmt
                .query_map([], |r| r.get::<_, String>(3))
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            let plan_joined = plan_lines.join(" | ");
            assert!(
                plan_joined.contains("idx_telemetry_spans_trace_stamp"),
                "expected covering index in query plan, got: {plan_joined}"
            );
        }

        // C31: Timing-free check that a 200-span batch on one trace performs exactly 1 DB lookup
        // (199 per-batch cache hits) and inherits the unanimous stamp on every span.
        let batch: Vec<Checked<TelemetrySpan>> = (0..200)
            .map(|i| {
                mk_test_span(
                    "tr-retro",
                    &format!("child-batch-{i}"),
                    None,
                    VisibilityScope::PrivateUnowned,
                    None,
                )
            })
            .collect();
        let (inserted, db_lookups) = store.upsert_spans_counted(batch).await.unwrap();
        assert_eq!(inserted, 200);
        assert_eq!(
            db_lookups, 1,
            "per-batch trace_cache should perform exactly one DB lookup for 200 spans on one trace"
        );
        let inherited_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM telemetry_spans
                 WHERE trace_id = 'tr-retro'
                   AND visibility_scope = 'person'
                   AND owner_canonical_user_id = 'alice'
                   AND team_id = 'team_alpha'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(inherited_count, 203);
    }

    #[tokio::test]
    async fn span_trace_stamping_is_invariant_across_batch_boundaries_with_missing_team_ids() {
        // C34: All three sequences from C34 plus agreeing stamped spans (one team-less) must yield
        // identical stored rows whether sent as one batch or one batch per span.
        let sequences: Vec<(&str, Vec<Checked<TelemetrySpan>>)> = vec![
            (
                "tr-person-teamless-wrapper",
                vec![
                    mk_test_span(
                        "tr-person-teamless-wrapper",
                        "w",
                        None,
                        VisibilityScope::Person,
                        Some("alice"),
                    ),
                    mk_test_span(
                        "tr-person-teamless-wrapper",
                        "c1",
                        Some("team_a"),
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                    mk_test_span(
                        "tr-person-teamless-wrapper",
                        "c2",
                        Some("team_a"),
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                    mk_test_span(
                        "tr-person-teamless-wrapper",
                        "c3",
                        None,
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                ],
            ),
            (
                "tr-system-teamless-wrapper",
                vec![
                    mk_test_span(
                        "tr-system-teamless-wrapper",
                        "w",
                        None,
                        VisibilityScope::System,
                        None,
                    ),
                    mk_test_span(
                        "tr-system-teamless-wrapper",
                        "c1",
                        Some("team_a"),
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                    mk_test_span(
                        "tr-system-teamless-wrapper",
                        "c2",
                        Some("team_a"),
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                    mk_test_span(
                        "tr-system-teamless-wrapper",
                        "c3",
                        None,
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                ],
            ),
            (
                "tr-children-before-teamless-wrapper",
                vec![
                    mk_test_span(
                        "tr-children-before-teamless-wrapper",
                        "c1",
                        Some("team_a"),
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                    mk_test_span(
                        "tr-children-before-teamless-wrapper",
                        "w",
                        None,
                        VisibilityScope::Person,
                        Some("alice"),
                    ),
                    mk_test_span(
                        "tr-children-before-teamless-wrapper",
                        "c2",
                        Some("team_a"),
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                    mk_test_span(
                        "tr-children-before-teamless-wrapper",
                        "c3",
                        None,
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                ],
            ),
            (
                "tr-two-agreeing-stamped-one-teamless",
                vec![
                    mk_test_span(
                        "tr-two-agreeing-stamped-one-teamless",
                        "s1",
                        None,
                        VisibilityScope::Person,
                        Some("alice"),
                    ),
                    mk_test_span(
                        "tr-two-agreeing-stamped-one-teamless",
                        "s2",
                        Some("team_a"),
                        VisibilityScope::Person,
                        Some("alice"),
                    ),
                    mk_test_span(
                        "tr-two-agreeing-stamped-one-teamless",
                        "c1",
                        None,
                        VisibilityScope::PrivateUnowned,
                        None,
                    ),
                ],
            ),
        ];

        let dir = tempdir().unwrap();
        let one_batch_path = dir.path().join("one_batch.db");
        let per_span_path = dir.path().join("per_span.db");
        let reversed_path = dir.path().join("reversed.db");
        let one_batch = SqliteStore::open_rw(&one_batch_path).await.unwrap();
        let per_span = SqliteStore::open_rw(&per_span_path).await.unwrap();
        let reversed = SqliteStore::open_rw(&reversed_path).await.unwrap();

        let read_rows = |path: &Path,
                         trace_id: &str|
         -> Vec<(String, String, Option<String>, Option<String>)> {
            let conn = Connection::open(path).unwrap();
            let mut stmt = conn
                .prepare(
                    "SELECT span_id, visibility_scope, owner_canonical_user_id, team_id
                         FROM telemetry_spans WHERE trace_id = ?1 ORDER BY span_id ASC",
                )
                .unwrap();
            stmt.query_map([trace_id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
        };

        for (trace_id, spans) in &sequences {
            one_batch.upsert_spans(spans.clone()).await.unwrap();
            for span in spans {
                per_span.upsert_spans(vec![span.clone()]).await.unwrap();
            }
            let mut rev = spans.clone();
            rev.reverse();
            for span in &rev {
                reversed.upsert_spans(vec![span.clone()]).await.unwrap();
            }

            let rows_one = read_rows(&one_batch_path, trace_id);
            let rows_each = read_rows(&per_span_path, trace_id);
            let rows_rev = read_rows(&reversed_path, trace_id);
            assert_eq!(
                rows_one, rows_each,
                "batching changed stored visibility/team rows for trace {trace_id}"
            );
            assert_eq!(
                rows_one, rows_rev,
                "reversed arrival order changed stored visibility/team rows for trace {trace_id}"
            );
            assert!(
                rows_one
                    .iter()
                    .all(|(_, vis, _, team)| vis != "private_unowned"
                        && team.as_deref() == Some("team_a")),
                "every span in single-team trace {trace_id} should carry team_a and agreed visibility: {rows_one:?}"
            );
        }

        // C39a: Children of two teams under a team-less wrapper store identical rows whether
        // the wrapper arrives first or after the children (earliest team wins; second team stays private_unowned).
        let wrapper_first = vec![
            mk_test_span(
                "tr-two-teams-teamless-w",
                "w",
                None,
                VisibilityScope::Person,
                Some("alice"),
            ),
            mk_test_span(
                "tr-two-teams-teamless-w",
                "c1",
                Some("team_a"),
                VisibilityScope::PrivateUnowned,
                None,
            ),
            mk_test_span(
                "tr-two-teams-teamless-w",
                "c2",
                Some("team_b"),
                VisibilityScope::PrivateUnowned,
                None,
            ),
            mk_test_span(
                "tr-two-teams-teamless-w",
                "c3",
                None,
                VisibilityScope::PrivateUnowned,
                None,
            ),
        ];
        let children_first = vec![
            wrapper_first[1].clone(),
            wrapper_first[2].clone(),
            wrapper_first[0].clone(),
            wrapper_first[3].clone(),
        ];
        let wf_path = dir.path().join("wf.db");
        let cf_path = dir.path().join("cf.db");
        let wf_store = SqliteStore::open_rw(&wf_path).await.unwrap();
        let cf_store = SqliteStore::open_rw(&cf_path).await.unwrap();
        for s in &wrapper_first {
            wf_store.upsert_spans(vec![s.clone()]).await.unwrap();
        }
        for s in &children_first {
            cf_store.upsert_spans(vec![s.clone()]).await.unwrap();
        }
        let wf_rows = read_rows(&wf_path, "tr-two-teams-teamless-w");
        let cf_rows = read_rows(&cf_path, "tr-two-teams-teamless-w");
        assert_eq!(wf_rows, cf_rows);
        assert_eq!(
            wf_rows,
            vec![
                (
                    "c1".into(),
                    "person".into(),
                    Some("alice".into()),
                    Some("team_a".into())
                ),
                (
                    "c2".into(),
                    "private_unowned".into(),
                    None,
                    Some("team_b".into())
                ),
                (
                    "c3".into(),
                    "person".into(),
                    Some("alice".into()),
                    Some("team_a".into())
                ),
                (
                    "w".into(),
                    "person".into(),
                    Some("alice".into()),
                    Some("team_a".into())
                ),
            ]
        );
    }

    #[test]
    fn wal_switch_respects_elapsed_time_limit_when_reader_holds_rollback_lock() {
        // C36 / C41(1): A held rollback-journal read transaction fails bounded by max_elapsed.
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("held_rollback.db");
        let ddl = extract_activity_events_ddl("tests/fixtures/upgrade/0.10-sqlite.sql");
        let holder = Connection::open(&db_path).unwrap();
        holder.execute_batch(&ddl).unwrap();
        holder
            .execute_batch("BEGIN; SELECT COUNT(*) FROM activity_events;")
            .unwrap();

        let contender = Connection::open(&db_path).unwrap();
        contender.busy_timeout(Duration::from_millis(100)).unwrap();

        let started = Instant::now();
        let err = ensure_wal_mode_with_limit(&contender, &db_path, Duration::from_millis(300))
            .expect_err("WAL switch must fail when rollback reader holds lock past limit");
        let elapsed = started.elapsed();
        assert!(matches!(err, StorageError::Database(_)));
        assert!(
            elapsed < Duration::from_secs(2),
            "expected bounded WAL switch refusal under 2s, took {elapsed:?}"
        );
        let _ = holder.execute_batch("ROLLBACK;");
    }

    #[tokio::test]
    async fn span_trace_visibility_fails_closed_on_conflicting_stamps() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("conflict.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();

        // 1. Conflicting visibility/owner stamps (team vs person:alice) in one trace (C27, C32).
        store
            .upsert_spans(vec![
                mk_test_span(
                    "tr-mix",
                    "s1",
                    Some("team_test"),
                    VisibilityScope::Team,
                    None,
                ),
                mk_test_span(
                    "tr-mix",
                    "s2",
                    Some("team_test"),
                    VisibilityScope::Person,
                    Some("alice"),
                ),
                mk_test_span("tr-mix", "s3", None, VisibilityScope::PrivateUnowned, None),
            ])
            .await
            .unwrap();

        let conn = Connection::open(&db_path).unwrap();
        let fetch = |trace: &str, sid: &str| -> (String, Option<String>, Option<String>) {
            conn.query_row(
                "SELECT visibility_scope, owner_canonical_user_id, team_id
                 FROM telemetry_spans WHERE trace_id = ?1 AND span_id = ?2",
                [trace, sid],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap()
        };
        assert_eq!(
            fetch("tr-mix", "s1"),
            ("team".into(), None, Some("team_test".into()))
        );
        assert_eq!(
            fetch("tr-mix", "s2"),
            (
                "person".into(),
                Some("alice".into()),
                Some("team_test".into())
            )
        );
        assert_eq!(
            fetch("tr-mix", "s3"),
            ("private_unowned".into(), None, None)
        );

        // 2. Two-team conflict (team_a vs team_b on same trace) keeps unstamped span private_unowned (C31).
        store
            .upsert_spans(vec![
                mk_test_span(
                    "tr-teams",
                    "t1",
                    Some("team_a"),
                    VisibilityScope::Team,
                    None,
                ),
                mk_test_span(
                    "tr-teams",
                    "t2",
                    Some("team_b"),
                    VisibilityScope::Team,
                    None,
                ),
                mk_test_span(
                    "tr-teams",
                    "t3",
                    None,
                    VisibilityScope::PrivateUnowned,
                    None,
                ),
            ])
            .await
            .unwrap();
        assert_eq!(
            fetch("tr-teams", "t1"),
            ("team".into(), None, Some("team_a".into()))
        );
        assert_eq!(
            fetch("tr-teams", "t2"),
            ("team".into(), None, Some("team_b".into()))
        );
        assert_eq!(
            fetch("tr-teams", "t3"),
            ("private_unowned".into(), None, None)
        );
        // Subsequent batch on same conflicted trace also stays fail-closed.
        store
            .upsert_spans(vec![mk_test_span(
                "tr-teams",
                "t4",
                None,
                VisibilityScope::PrivateUnowned,
                None,
            )])
            .await
            .unwrap();
        assert_eq!(
            fetch("tr-teams", "t4"),
            ("private_unowned".into(), None, None)
        );
    }

    #[tokio::test]
    async fn online_backup_finishes_promptly_under_concurrent_writes_with_mode_600() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("busy.db");
        let backup_path = dir.path().join("backups/snapshot.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();
        // Seed >512 SQLite pages (~3 MiB) so a stepped 256-page backup would have to restart
        // repeatedly under concurrent writes (C21, C32).
        let payload = "x".repeat(2048);
        let seed_events: Vec<TaskActivityEvent> = (0..1200)
            .map(|i| {
                let mut e = sample_event(&format!("evt-seed-{i}"), "2026-04-01T00:00:00Z", i);
                e.detail = Some(payload.clone());
                e
            })
            .collect();
        assert_eq!(
            store
                .upsert_activity_events(checked_evs(seed_events))
                .await
                .unwrap(),
            1200
        );
        let page_count: i64 = Connection::open(&db_path)
            .unwrap()
            .query_row("PRAGMA page_count;", [], |r| r.get(0))
            .unwrap();
        assert!(
            page_count > 512,
            "expected seeded backup DB > 512 pages, got {page_count}"
        );

        let writer_store = store.clone();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let writer_handle = tokio::spawn(async move {
            let mut idx = 1i64;
            while !stop_flag.load(std::sync::atomic::Ordering::Relaxed) {
                let _ = writer_store
                    .upsert_activity_events(vec![checked_ev(sample_event(
                        &format!("evt-live-{idx}"),
                        "2026-04-01T00:00:01Z",
                        idx,
                    ))])
                    .await;
                idx += 1;
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            idx
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        tokio::time::timeout(Duration::from_secs(5), store.online_backup(&backup_path))
            .await
            .expect("online backup must not starve under concurrent WAL writes")
            .unwrap();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = writer_handle.await.unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&backup_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let snapshot = SqliteStore::open_readonly(&backup_path).await.unwrap();
        assert!(snapshot.get_health().await.unwrap().total_events >= 1);
        assert!(snapshot.diagnostics(true).await.unwrap().integrity_ok);
    }

    #[tokio::test]
    async fn seeds_telemetry_seq_from_max_across_all_four_tables() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("seeded.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();
        drop(store);

        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute("UPDATE telemetry_seq SET current_seq = 10 WHERE id = 1", [])
                .unwrap();
            conn.execute(
                "INSERT INTO telemetry_spans (
                    span_row_id, ingest_seq, trace_id, span_id, name, kind,
                    start_time_unix_nano, end_time_unix_nano, duration_ms, status_code,
                    created_at, visibility_scope, attributes_json, events_json, resource_json
                ) VALUES ('t1:s1', 500, 't1', 's1', 'op', 1, 0, 1000, 1, 0, '2026-04-01T00:00:00Z', 'system', '{}', '[]', '{}')",
                [],
            )
            .unwrap();
        }

        let reopened = SqliteStore::open_rw(&db_path).await.unwrap();
        assert_eq!(reopened.current_max_seq().await.unwrap(), 500);
        reopened
            .upsert_activity_events(vec![checked_ev(sample_event(
                "evt-501",
                "2026-04-01T01:00:00Z",
                1,
            ))])
            .await
            .unwrap();
        assert_eq!(reopened.current_max_seq().await.unwrap(), 501);
    }

    #[tokio::test]
    async fn lead_progress_and_delegation_summary_survive_worker_flood() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("flood.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();

        let mut events = Vec::new();
        let mut think = sample_event("evt-think", "2026-04-01T00:00:01Z", 1);
        think.activity_type = TaskActivityType::Thinking;
        think.user_visible = false;
        events.push(think);

        for idx in 1..=2 {
            let mut del = sample_event(
                &format!("evt-del-{idx}"),
                &format!("2026-04-01T00:00:0{}.0Z", idx + 1),
                idx + 1,
            );
            del.activity_type = TaskActivityType::Delegated;
            del.stage = TaskActivityStage::Delegating;
            del.task_id = Some(format!("child-{idx}"));
            del.parent_task_id = Some("root-1".into());
            del.details = json!({"subtask_id": format!("child-{idx}")});
            events.push(del);
        }

        let mut child_done = sample_event("evt-child-1-done", "2026-04-01T00:00:05Z", 4);
        child_done.activity_type = TaskActivityType::Completed;
        child_done.stage = TaskActivityStage::Completed;
        child_done.task_id = Some("child-1".into());
        child_done.parent_task_id = Some("root-1".into());
        events.push(child_done);

        for idx in 0..420 {
            let mut worker_evt = sample_event(
                &format!("evt-worker-{idx}"),
                &format!(
                    "2026-04-01T00:01:{:02}.{:03}Z",
                    (idx / 10) % 60,
                    (idx % 10) * 100
                ),
                10 + idx as i64,
            );
            worker_evt.task_id = Some("child-2".into());
            worker_evt.parent_task_id = Some("root-1".into());
            worker_evt.agent_id = Some("worker-2".into());
            events.push(worker_evt);
        }

        assert_eq!(
            store
                .upsert_activity_events(checked_evs(events))
                .await
                .unwrap(),
            424
        );

        let lead_events = store
            .list_lead_progress_events(LeadProgressQuery {
                top_level_task_id: "root-1".into(),
                lead_step_types: vec![
                    "task_started".into(),
                    "thinking".into(),
                    "tool_phase".into(),
                    "delegated".into(),
                    "waiting_on_agent".into(),
                ],
                team_id: Some("team_test".into()),
                conversation_id: Some("conv-1".into()),
                limit: 30,
            })
            .await
            .unwrap();
        let ids: Vec<&str> = lead_events
            .iter()
            .map(|e| e.activity_event_id.as_str())
            .collect();
        assert!(ids.contains(&"evt-think"));
        assert!(ids.contains(&"evt-del-1"));
        assert!(ids.contains(&"evt-del-2"));
        assert!(ids.iter().all(|id| !id.starts_with("evt-worker-")));

        // Different conversation returns zero steps for conv-1 events.
        let other_conv = store
            .list_lead_progress_events(LeadProgressQuery {
                top_level_task_id: "root-1".into(),
                lead_step_types: vec!["thinking".into(), "delegated".into()],
                team_id: Some("team_test".into()),
                conversation_id: Some("conv-other".into()),
                limit: 30,
            })
            .await
            .unwrap();
        assert!(other_conv.is_empty());

        let summary = store
            .summarize_root_delegations(
                "root-1".into(),
                Some("team_test".into()),
                Some("conv-1".into()),
            )
            .await
            .unwrap();
        assert_eq!(summary.delegated_total, 2);
        assert_eq!(summary.delegated_responded, 1);
    }

    #[tokio::test]
    async fn list_spans_for_trace_recovers_cleanly_from_unreadable_span_json() {
        // C53: Damaged/mistyped JSON columns log event=telemetry_span_json_unreadable and return
        // empty fallbacks instead of crashing or silently losing the span row.
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("corrupt_span_json.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute(
                "INSERT INTO telemetry_spans (
                    span_row_id, ingest_seq, trace_id, span_id, name, kind,
                    start_time_unix_nano, end_time_unix_nano, duration_ms, status_code,
                    created_at, visibility_scope, attributes_json, events_json, resource_json
                ) VALUES (
                    'tr-bad:sp-1', 1, 'tr-bad', 'sp-1', 'op', 1,
                    10, 20, 1, 0,
                    '2026-04-22T12:00:00+00:00', 'system', '{truncated', '{\"not\":\"array\"}', '[1,2]'
                )",
                [],
            )
            .unwrap();
        }
        let spans = store.list_spans_for_trace("tr-bad".into()).await.unwrap();
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].attributes, json!({}));
        assert!(spans[0].events.is_empty());
        assert_eq!(spans[0].resource, json!({}));
    }

    #[tokio::test]
    async fn fetch_expired_pks_uses_created_at_index_without_temp_sort() {
        // C58/C63: Every RetentionTable must satisfy the exact shared fetch_expired_sql query via
        // a created_at index without a full table scan or full-table temp B-tree sort.
        // `activity_events` reuses the existing 0.9/0.10 idx_activity_events_created_at (created_at
        // DESC) so upgrades avoid building a second created_at index, allowing SQLite's bounded
        // tie-break `USE TEMP B-TREE FOR LAST TERM OF ORDER BY`; the 3 new tables have covering
        // `(created_at, pk)` indexes and must emit zero TEMP B-TREE clauses.
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("retention_plan.db");
        let _store = SqliteStore::open_rw(&db_path).await.unwrap();
        let conn = Connection::open(&db_path).unwrap();

        for table in crate::storage::RetentionTable::ALL {
            let tbl = table.table_name();
            let sql = format!(
                "EXPLAIN QUERY PLAN {}",
                table.fetch_expired_sql(SqlDialect::Sqlite)
            );
            let mut stmt = conn.prepare(&sql).unwrap();
            let plans: Vec<String> = stmt
                .query_map(
                    rusqlite::params!["2026-04-01T00:00:00+00:00", 1000i64],
                    |r| r.get::<_, String>(3),
                )
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            let joined = plans.join(" | ");
            assert!(
                joined.contains("USING") && joined.contains("INDEX"),
                "Expected index usage for {tbl}, got EXPLAIN QUERY PLAN: {joined}"
            );
            assert!(
                !joined.contains(&format!("SCAN {tbl}")),
                "Unexpected full table scan for {tbl}: {joined}"
            );
            assert!(
                !joined.contains("USE TEMP B-TREE FOR ORDER BY"),
                "Unexpected full temp B-tree sort for {tbl}: {joined}"
            );
            if table != crate::storage::RetentionTable::ActivityEvents {
                assert!(
                    !joined.contains("TEMP B-TREE"),
                    "Unexpected temp B-tree for {tbl}: {joined}"
                );
            }
        }
    }

    #[tokio::test]
    async fn sqlite_immediate_tx_waits_for_held_write_lock_and_maps_timeout_to_unavailable() {
        // C78: A second connection holding BEGIN IMMEDIATE for ~1 s must NOT make ingest fail
        // immediately with SQLITE_BUSY; both event and span writes wait and commit cleanly.
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("busy_lock.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();

        let holder_path = db_path.clone();
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            let conn = Connection::open(&holder_path).unwrap();
            conn.execute_batch("BEGIN IMMEDIATE;").unwrap();
            locked_tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(800));
            conn.execute_batch("COMMIT;").unwrap();
        });
        locked_rx.recv().unwrap();

        let ev_store = store.clone();
        let sp_store = store.clone();
        let (ev_res, sp_res) = tokio::join!(
            ev_store.upsert_activity_events(vec![checked_ev(sample_event(
                "evt-waited-1",
                "2026-04-22T12:00:00Z",
                1,
            ))]),
            sp_store.upsert_spans(vec![mk_test_span(
                "trace-wait-1",
                "span-wait-1",
                None,
                VisibilityScope::System,
                Some("team_test"),
            )]),
        );
        holder.join().unwrap();
        assert_eq!(ev_res.unwrap(), 1);
        assert_eq!(sp_res.unwrap(), 1);

        // When the lock exceeds busy_timeout, map_sql_err returns StorageError::Unavailable (HTTP 503).
        store
            .with_writer(|conn| {
                conn.busy_timeout(Duration::from_millis(100))
                    .map_err(map_sql_err)
            })
            .await
            .unwrap();
        let long_holder_path = db_path.clone();
        let (l2_tx, l2_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let long_holder = std::thread::spawn(move || {
            let conn = Connection::open(&long_holder_path).unwrap();
            conn.execute_batch("BEGIN IMMEDIATE;").unwrap();
            l2_tx.send(()).unwrap();
            let _ = release_rx.recv();
            conn.execute_batch("ROLLBACK;").unwrap();
        });
        l2_rx.recv().unwrap();

        let err = store
            .upsert_activity_events(vec![checked_ev(sample_event(
                "evt-busy-timeout",
                "2026-04-22T12:00:01Z",
                2,
            ))])
            .await
            .unwrap_err();
        let _ = release_tx.send(());
        long_holder.join().unwrap();
        assert!(
            matches!(err, StorageError::Unavailable(_)),
            "expected StorageError::Unavailable on busy timeout, got {err:?}"
        );
    }

    #[tokio::test]
    async fn f4_online_backup_refuses_live_source_path_and_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("live.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();
        store
            .upsert_activity_events(vec![checked_ev(sample_event(
                "evt-keep",
                "2026-04-22T12:00:00Z",
                1,
            ))])
            .await
            .unwrap();

        let same_err = store.online_backup(&db_path).await.unwrap_err();
        assert!(
            matches!(same_err, StorageError::InvalidArgument(_)),
            "expected InvalidArgument for same path, got {same_err:?}"
        );

        #[cfg(unix)]
        {
            let link_path = dir.path().join("live-link.db");
            std::os::unix::fs::symlink(&db_path, &link_path).unwrap();
            let link_err = store.online_backup(&link_path).await.unwrap_err();
            assert!(
                matches!(link_err, StorageError::InvalidArgument(_)),
                "expected InvalidArgument for symlink to live DB, got {link_err:?}"
            );
        }

        // Live database remains completely intact and queryable.
        let rows = store
            .list_recent_events(RecentEventsFilter {
                limit: 10,
                ..RecentEventsFilter::default()
            })
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
    }

    #[tokio::test]
    async fn f9_delete_rows_by_pks_maps_write_lock_contention_to_lock_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("ret_lock.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();
        store
            .upsert_activity_events(vec![checked_ev(sample_event(
                "evt-del-lock",
                "2026-04-22T12:00:00Z",
                1,
            ))])
            .await
            .unwrap();
        store
            .set_busy_timeout_for_test(Duration::from_millis(40))
            .await
            .unwrap();

        let (tx_locked, rx_locked) = std::sync::mpsc::channel();
        let (tx_release, rx_release) = std::sync::mpsc::channel();
        let holder_path = db_path.clone();
        let holder = std::thread::spawn(move || {
            let conn = Connection::open(&holder_path).unwrap();
            conn.execute_batch("BEGIN IMMEDIATE;").unwrap();
            tx_locked.send(()).unwrap();
            let _ = rx_release.recv();
            conn.execute_batch("ROLLBACK;").unwrap();
        });
        rx_locked.recv().unwrap();

        let err = store
            .delete_rows_by_pks(
                RetentionTable::ActivityEvents,
                vec!["evt-del-lock".to_string()],
            )
            .await
            .unwrap_err();
        let _ = tx_release.send(());
        holder.join().unwrap();
        assert!(
            matches!(err, StorageError::LockTimeout(_)),
            "expected StorageError::LockTimeout on retention busy contention, got {err:?}"
        );
    }
}

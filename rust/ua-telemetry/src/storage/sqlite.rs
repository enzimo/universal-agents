//! SQLite WAL storage implementation running off Tokio worker threads via `spawn_blocking`.
//!
//! Uses one serialized writer connection and a bounded read-only WAL reader pool (C11), supports
//! in-place 0.9/0.10 upgrades, monotonic cross-table `telemetry_seq` allocation (C07),
//! `PRAGMA incremental_vacuum`, and atomic online hot backups via `rusqlite::backup::Backup`.

use crate::models::{
    TaskActivityEvent, TelemetryActionEvent, TelemetryScope, TelemetrySpan, TelemetryTurnRecord,
    VisibilityScope,
};
use crate::storage::{
    ACTIVITY_EVENT_COLUMNS, ActivityCollectorHealth, DelegationChildRow, LeadProgressQuery,
    REQUIRED_TELEMETRY_TABLES, RawActivityRow, RecentEventsFilter, RootDelegationSummary,
    SqlDialect, SqliteDiagnostics, StorageError, aggregate_root_delegations, canonical_schema_sql,
    reconstruct_activity_event,
};
use rusqlite::backup::Backup;
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OpenFlags, OptionalExtension, Transaction, params_from_iter};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Semaphore;

const SQLITE_READER_POOL_SIZE: usize = 4;
const SQLITE_BUSY_TIMEOUT_MS: u64 = 5_000;

const SELECT_EVENT_COLUMNS: &str = "activity_event_id, created_at, sequence, team_id, \
    manager_agent_id, manager_name, top_level_task_id, task_id, parent_task_id, \
    objective_id, objective_title, correlation_id, conversation_id, session_key, \
    agent_id, agent_name, named_agent_type, activity_type, stage, summary, detail, \
    user_visible, trace_id, span_id, details_json, full_event_json";

struct ReaderPool {
    semaphore: Semaphore,
    conns: Mutex<Vec<Connection>>,
}

impl ReaderPool {
    fn open(path: &Path, size: usize) -> Result<Self, StorageError> {
        let mut conns = Vec::with_capacity(size);
        for _ in 0..size {
            let conn = open_readonly_conn(path)?;
            conns.push(conn);
        }
        Ok(Self {
            semaphore: Semaphore::new(size),
            conns: Mutex::new(conns),
        })
    }

    async fn with_conn<T, F>(&self, func: F) -> Result<T, StorageError>
    where
        T: Send + 'static,
        F: FnOnce(&Connection) -> Result<T, StorageError> + Send + 'static,
    {
        let _permit = self
            .semaphore
            .acquire()
            .await
            .map_err(|err| StorageError::Database(format!("reader pool closed: {err}")))?;
        let mut conn = {
            let mut guard = self
                .conns
                .lock()
                .map_err(|_| StorageError::Database("reader pool lock poisoned".into()))?;
            guard
                .pop()
                .ok_or_else(|| StorageError::Database("reader pool unexpectedly empty".into()))?
        };
        let result = tokio::task::spawn_blocking(move || {
            let res = func(&conn);
            (conn, res)
        })
        .await;
        match result {
            Ok((returned_conn, res)) => {
                conn = returned_conn;
                if let Ok(mut guard) = self.conns.lock() {
                    guard.push(conn);
                }
                res
            }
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
    StorageError::Database(err.to_string())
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
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;",
    )
    .map_err(map_sql_err)?;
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

fn init_sqlite_schema(conn: &mut Connection) -> Result<(), StorageError> {
    let page_count: i64 = conn
        .query_row("PRAGMA page_count;", [], |row| row.get(0))
        .map_err(map_sql_err)?;
    if page_count == 0 {
        conn.execute_batch("PRAGMA auto_vacuum = INCREMENTAL;")
            .map_err(map_sql_err)?;
    }

    // Ensure pre-existing 0.9/0.10 activity_events tables gain missing columns BEFORE
    // creating new indexes (such as idx_activity_events_ingest_seq).
    let activity_exists: bool = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'activity_events' LIMIT 1",
            [],
            |_| Ok(()),
        )
        .optional()
        .map_err(map_sql_err)?
        .is_some();
    if activity_exists {
        ensure_sqlite_activity_columns(conn)?;
    }

    conn.execute_batch(canonical_schema_sql(SqlDialect::Sqlite))
        .map_err(map_sql_err)?;

    ensure_sqlite_activity_columns(conn)?;
    seed_telemetry_seq(conn)?;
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

impl SqliteStore {
    /// Open SQLite database read-write, enable WAL, and run idempotent schema setup/upgrade.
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

    async fn with_writer<T, F>(&self, func: F) -> Result<T, StorageError>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T, StorageError> + Send + 'static,
    {
        let writer = self.writer.as_ref().cloned().ok_or_else(|| {
            StorageError::InvalidArgument("write attempted on read-only SQLite store".into())
        })?;
        tokio::task::spawn_blocking(move || {
            let mut guard = writer
                .lock()
                .map_err(|_| StorageError::Database("SQLite writer lock poisoned".into()))?;
            func(&mut guard)
        })
        .await
        .map_err(|err| StorageError::Database(format!("SQLite writer task failed: {err}")))?
    }

    pub async fn upsert_activity_events(
        &self,
        events: Vec<TaskActivityEvent>,
    ) -> Result<usize, StorageError> {
        if events.is_empty() {
            return Ok(0);
        }
        self.with_writer(move |conn| {
            let tx = conn.transaction().map_err(map_sql_err)?;
            let mut inserted = 0usize;
            for event in events {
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
                if let Some(obj_id) = filter.objective_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND objective_id = ?");
                    params.push(SqlValue::Text(obj_id));
                }
                if let Some(agent_id) = filter.agent_id.filter(|s| !s.is_empty()) {
                    sql.push_str(" AND agent_id = ?");
                    params.push(SqlValue::Text(agent_id));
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
                    // C07: pre-upgrade 0.9/0.10 rows have NULL ingest_seq, treated as sequence 0.
                    sql.push_str(" AND COALESCE(ingest_seq, 0) <= ?");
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
                // Structural lead filter (survives lead replacement/takeover).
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
                let mut base_params: Vec<SqlValue> = vec![SqlValue::Text(top_level_task_id.clone())];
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
        turns: Vec<TelemetryTurnRecord>,
    ) -> Result<usize, StorageError> {
        if turns.is_empty() {
            return Ok(0);
        }
        self.with_writer(move |conn| {
            let tx = conn.transaction().map_err(map_sql_err)?;
            let mut inserted = 0usize;
            for turn in turns {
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
        actions: Vec<TelemetryActionEvent>,
    ) -> Result<usize, StorageError> {
        if actions.is_empty() {
            return Ok(0);
        }
        self.with_writer(move |conn| {
            let tx = conn.transaction().map_err(map_sql_err)?;
            let mut inserted = 0usize;
            for action in actions {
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

    /// Persist metadata-only OTLP spans and propagate explicit `visibility_scope` /
    /// `owner_canonical_user_id` across spans sharing the same `trace_id` (C01).
    pub async fn upsert_spans(&self, spans: Vec<TelemetrySpan>) -> Result<usize, StorageError> {
        if spans.is_empty() {
            return Ok(0);
        }
        self.with_writer(move |conn| {
            let tx = conn.transaction().map_err(map_sql_err)?;
            let mut inserted = 0usize;
            for mut span in spans {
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

                // If this span is unstamped (private_unowned), inherit an explicit stamp from
                // an earlier UA wrapper span in the same trace if one exists.
                if span.visibility_scope == VisibilityScope::PrivateUnowned {
                    struct TraceStamp {
                        visibility: String,
                        owner: Option<String>,
                        team_id: Option<String>,
                        top_level_task_id: Option<String>,
                        task_id: Option<String>,
                        agent_id: Option<String>,
                    }
                    let inherited: Option<TraceStamp> = tx
                        .query_row(
                            "SELECT visibility_scope, owner_canonical_user_id, team_id,
                                    top_level_task_id, task_id, agent_id
                             FROM telemetry_spans
                             WHERE trace_id = ?1 AND visibility_scope != 'private_unowned'
                             LIMIT 1",
                            [&span.trace_id],
                            |row| {
                                Ok(TraceStamp {
                                    visibility: row.get(0)?,
                                    owner: row.get(1)?,
                                    team_id: row.get(2)?,
                                    top_level_task_id: row.get(3)?,
                                    task_id: row.get(4)?,
                                    agent_id: row.get(5)?,
                                })
                            },
                        )
                        .optional()
                        .map_err(map_sql_err)?;
                    if let Some(stamp) = inherited {
                        span.visibility_scope = VisibilityScope::from_db_str(&stamp.visibility);
                        span.owner_canonical_user_id = stamp.owner;
                        if span.team_id.is_none() {
                            span.team_id = stamp.team_id;
                        }
                        if span.top_level_task_id.is_none() {
                            span.top_level_task_id = stamp.top_level_task_id;
                        }
                        if span.task_id.is_none() {
                            span.task_id = stamp.task_id;
                        }
                        if span.agent_id.is_none() {
                            span.agent_id = stamp.agent_id;
                        }
                    }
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
                    // Retroactively stamp earlier unstamped spans in the same trace when a UA
                    // wrapper span arrives after its child spans (C01).
                    if span.visibility_scope != VisibilityScope::PrivateUnowned {
                        tx.execute(
                            "UPDATE telemetry_spans
                             SET visibility_scope = ?1,
                                 owner_canonical_user_id = ?2,
                                 team_id = COALESCE(team_id, ?3),
                                 top_level_task_id = COALESCE(top_level_task_id, ?4),
                                 task_id = COALESCE(task_id, ?5),
                                 agent_id = COALESCE(agent_id, ?6)
                             WHERE trace_id = ?7 AND visibility_scope = 'private_unowned'",
                            rusqlite::params![
                                span.visibility_scope.as_str(),
                                span.owner_canonical_user_id,
                                span.team_id,
                                span.top_level_task_id,
                                span.task_id,
                                span.agent_id,
                                span.trace_id,
                            ],
                        )
                        .map_err(map_sql_err)?;
                    }
                }
            }
            tx.commit().map_err(map_sql_err)?;
            Ok(inserted)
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

    /// Run an atomic SQLite online hot backup safe under concurrent WAL writers, verifying
    /// `PRAGMA integrity_check` before renaming the temporary file into `dest`.
    pub async fn online_backup(&self, dest: &Path) -> Result<(), StorageError> {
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
                let result = (|| {
                    {
                        let mut dst_conn = Connection::open(&tmp_path).map_err(map_sql_err)?;
                        {
                            let backup =
                                Backup::new(src_conn, &mut dst_conn).map_err(map_sql_err)?;
                            backup
                                .run_to_completion(256, Duration::from_millis(5), None)
                                .map_err(map_sql_err)?;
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
                    std::fs::rename(&tmp_path, &dest_path)
                        .map_err(|err| StorageError::Io(err.to_string()))?;
                    Ok(())
                })();
                if result.is_err() {
                    let _ = std::fs::remove_file(&tmp_path);
                }
                result
            })
            .await
    }

    /// Collect SQLite integrity, WAL, and page diagnostics for `doctor`.
    pub async fn diagnostics(&self) -> Result<SqliteDiagnostics, StorageError> {
        self.readers
            .with_conn(|conn| {
                let integrity: String = conn
                    .query_row("PRAGMA integrity_check;", [], |row| row.get(0))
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
                    journal_mode,
                    auto_vacuum,
                    page_count,
                    freelist_count,
                })
            })
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{TaskActivityStage, TaskActivityType};
    use serde_json::json;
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

    fn extract_activity_events_ddl(fixture_rel: &str) -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(fixture_rel);
        let content = std::fs::read_to_string(&path).expect("upgrade fixture exists");
        let lines: Vec<&str> = content
            .lines()
            .filter(|line| {
                line.starts_with("CREATE TABLE activity_events")
                    || line.starts_with("CREATE INDEX idx_activity_events_")
            })
            .collect();
        assert!(
            !lines.is_empty(),
            "expected activity_events DDL in {fixture_rel}"
        );
        lines.join("\n")
    }

    #[tokio::test]
    async fn upgrades_0_9_and_0_10_sqlite_fixtures_reads_legacy_full_event_json_and_includes_in_scopes()
     {
        for fixture in [
            "tests/fixtures/upgrade/0.9-sqlite.sql",
            "tests/fixtures/upgrade/0.10-sqlite.sql",
        ] {
            let dir = tempdir().unwrap();
            let db_path = dir.path().join("legacy.db");
            let ddl = extract_activity_events_ddl(fixture);
            let legacy = sample_event("evt-legacy", "2026-04-01T10:00:00+00:00", 1);
            {
                let conn = Connection::open(&db_path).unwrap();
                conn.execute_batch(&ddl).unwrap();
                conn.execute(
                    "INSERT INTO activity_events (
                        activity_event_id, created_at, sequence, team_id, activity_type, stage,
                        summary, user_visible, details_json, full_event_json
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 1, '{}', ?8)",
                    rusqlite::params![
                        legacy.activity_event_id,
                        legacy.created_at,
                        legacy.sequence,
                        legacy.team_id,
                        legacy.activity_type.as_str(),
                        legacy.stage.as_str(),
                        "stale column summary",
                        serde_json::to_string(&legacy).unwrap(),
                    ],
                )
                .unwrap();
            }

            // Read-only open before upgrade must refuse without mutating (C11).
            assert!(matches!(
                SqliteStore::open_readonly(&db_path).await,
                Err(StorageError::SchemaTooOld(_))
            ));

            // RW open upgrades in place and adds ingest_seq + new tables.
            let store = SqliteStore::open_rw(&db_path).await.unwrap();
            let new_evt = sample_event("evt-new", "2026-04-02T10:00:00+00:00", 2);
            assert_eq!(
                store
                    .upsert_activity_events(vec![new_evt.clone()])
                    .await
                    .unwrap(),
                1
            );
            // Duplicate insert is idempotent and does not advance telemetry_seq.
            let seq_after_one = store.current_max_seq().await.unwrap();
            assert_eq!(
                store
                    .upsert_activity_events(vec![new_evt.clone()])
                    .await
                    .unwrap(),
                0
            );
            assert_eq!(store.current_max_seq().await.unwrap(), seq_after_one);

            // Verify new row wrote empty string "" to full_event_json.
            {
                let conn = Connection::open(&db_path).unwrap();
                let raw_full: String = conn
                    .query_row(
                        "SELECT full_event_json FROM activity_events WHERE activity_event_id = 'evt-new'",
                        [],
                        |row| row.get(0),
                    )
                    .unwrap();
                assert_eq!(raw_full, "");
            }

            // Scope at through_sequence = 0 still includes pre-upgrade NULL ingest_seq row (C07).
            let pre_upgrade = store
                .list_recent_events(RecentEventsFilter {
                    limit: 10,
                    through_sequence: Some(0),
                    ..Default::default()
                })
                .await
                .unwrap();
            assert_eq!(pre_upgrade.len(), 1);
            assert_eq!(pre_upgrade[0].activity_event_id, "evt-legacy");
            // Legacy row decoded from full_event_json, preserving full summary & details.
            assert_eq!(pre_upgrade[0].summary, "Summary evt-legacy");
            assert_eq!(pre_upgrade[0].details, json!({"tool_name": "file_read"}));

            // Full list returns both legacy and new rows.
            let all = store
                .list_recent_events(RecentEventsFilter {
                    limit: 10,
                    ..Default::default()
                })
                .await
                .unwrap();
            assert_eq!(all.len(), 2);
            assert_eq!(all[0].activity_event_id, "evt-new");
            assert_eq!(all[1].activity_event_id, "evt-legacy");
        }
    }

    #[tokio::test]
    async fn seeds_telemetry_seq_from_max_across_all_four_tables() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("seeded.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();
        drop(store);

        // Simulate a restored backup where telemetry_spans holds seq 500 while telemetry_seq is 10.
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
            .upsert_activity_events(vec![sample_event("evt-501", "2026-04-01T01:00:00Z", 1)])
            .await
            .unwrap();
        assert_eq!(reopened.current_max_seq().await.unwrap(), 501);
    }

    #[tokio::test]
    async fn span_trace_visibility_propagates_both_forward_and_retroactively() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("spans.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();

        let child_early = TelemetrySpan {
            span_row_id: "tr1:child1".into(),
            ingest_seq: None,
            trace_id: "tr1".into(),
            span_id: "child1".into(),
            parent_span_id: Some("root".into()),
            service_name: Some("ua".into()),
            scope_name: None,
            name: "model_call".into(),
            kind: 1,
            start_time_unix_nano: 100,
            end_time_unix_nano: 200,
            duration_ms: 1,
            status_code: 1,
            status_message: None,
            created_at: "2026-04-01T00:00:01Z".into(),
            team_id: None,
            owner_canonical_user_id: None,
            visibility_scope: VisibilityScope::PrivateUnowned,
            top_level_task_id: None,
            task_id: None,
            agent_id: None,
            attributes: json!({}),
            events: vec![],
            resource: json!({}),
        };
        assert_eq!(store.upsert_spans(vec![child_early]).await.unwrap(), 1);

        let wrapper = TelemetrySpan {
            span_row_id: "tr1:root".into(),
            ingest_seq: None,
            trace_id: "tr1".into(),
            span_id: "root".into(),
            parent_span_id: None,
            service_name: Some("ua".into()),
            scope_name: None,
            name: "ua.turn".into(),
            kind: 1,
            start_time_unix_nano: 50,
            end_time_unix_nano: 300,
            duration_ms: 2,
            status_code: 1,
            status_message: None,
            created_at: "2026-04-01T00:00:02Z".into(),
            team_id: Some("team_test".into()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            top_level_task_id: Some("top-1".into()),
            task_id: Some("task-1".into()),
            agent_id: Some("lead-1".into()),
            attributes: json!({}),
            events: vec![],
            resource: json!({}),
        };
        assert_eq!(store.upsert_spans(vec![wrapper]).await.unwrap(), 1);

        let child_late = TelemetrySpan {
            span_row_id: "tr1:child2".into(),
            ingest_seq: None,
            trace_id: "tr1".into(),
            span_id: "child2".into(),
            parent_span_id: Some("root".into()),
            service_name: Some("ua".into()),
            scope_name: None,
            name: "tool_call".into(),
            kind: 1,
            start_time_unix_nano: 210,
            end_time_unix_nano: 280,
            duration_ms: 1,
            status_code: 1,
            status_message: None,
            created_at: "2026-04-01T00:00:03Z".into(),
            team_id: None,
            owner_canonical_user_id: None,
            visibility_scope: VisibilityScope::PrivateUnowned,
            top_level_task_id: None,
            task_id: None,
            agent_id: None,
            attributes: json!({}),
            events: vec![],
            resource: json!({}),
        };
        assert_eq!(store.upsert_spans(vec![child_late]).await.unwrap(), 1);

        let conn = Connection::open(&db_path).unwrap();
        let mut stmt = conn
            .prepare(
                "SELECT span_id, visibility_scope, owner_canonical_user_id FROM telemetry_spans \
                 WHERE trace_id = 'tr1' ORDER BY span_id",
            )
            .unwrap();
        let rows: Vec<(String, String, Option<String>)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(
            rows,
            vec![
                ("child1".into(), "person".into(), Some("alice".into())),
                ("child2".into(), "person".into(), Some("alice".into())),
                ("root".into(), "person".into(), Some("alice".into())),
            ]
        );
    }

    #[tokio::test]
    async fn online_backup_produces_verified_copy_under_wal() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("live.db");
        let backup_path = dir.path().join("backups/snapshot.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();
        store
            .upsert_activity_events(vec![
                sample_event("evt-1", "2026-04-01T00:00:01Z", 1),
                sample_event("evt-2", "2026-04-01T00:00:02Z", 2),
            ])
            .await
            .unwrap();

        store.online_backup(&backup_path).await.unwrap();
        let snapshot = SqliteStore::open_readonly(&backup_path).await.unwrap();
        let health = snapshot.get_health().await.unwrap();
        assert_eq!(health.total_events, 2);
        let diag = snapshot.diagnostics().await.unwrap();
        assert!(diag.integrity_ok);
    }

    #[tokio::test]
    async fn lead_progress_and_delegation_summary_survive_worker_flood() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("flood.db");
        let store = SqliteStore::open_rw(&db_path).await.unwrap();

        let mut events = Vec::new();
        // Lead thinking (user_visible = false, task_id = root-1) + 2 direct delegations + 1 child completed.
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

        // Flood 420 worker TOOL_PHASE events on child-2.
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

        assert_eq!(store.upsert_activity_events(events).await.unwrap(), 424);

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
}

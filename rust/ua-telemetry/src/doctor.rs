//! Integrity, storage, retention-state, and posture diagnostics for `ua-telemetry doctor` and
//! `GET /api/admin/telemetry/doctor`.

use crate::config::{COLLECTOR_RECORD_FILENAME, CollectorRuntimeConfig, MANAGER_RECORD_FILENAME};
use crate::retention::read_retention_record;
use crate::storage::{
    RetentionTable, SqliteDiagnostics, StorageError, TableRowCounts, TelemetryStore,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One structured diagnostic check reported by `doctor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorCheck {
    pub name: String,
    pub status: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

/// Complete diagnostic report returned by `run_doctor` (never contains secrets or raw DSNs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoctorReport {
    pub ok: bool,
    pub backend: String,
    pub counts: TableRowCounts,
    pub oldest_retained_by_table: BTreeMap<String, Option<String>>,
    pub sqlite: Option<SqliteDiagnostics>,
    pub checks: Vec<DoctorCheck>,
    pub warnings: Vec<String>,
}

/// Run non-mutating storage, SQLite integrity, retention-state, and configuration posture checks.
pub async fn run_doctor(
    store: &TelemetryStore,
    config: Option<&CollectorRuntimeConfig>,
    state_dir: Option<&Path>,
) -> Result<DoctorReport, StorageError> {
    let backend = store.backend_name().to_string();
    let counts = store.table_row_counts().await?;
    let sqlite = store.sqlite_diagnostics().await?;

    let mut oldest_retained_by_table = BTreeMap::new();
    for table in RetentionTable::ALL {
        let oldest = store.oldest_row_timestamp(table).await?;
        oldest_retained_by_table.insert(table.table_name().to_string(), oldest);
    }

    let mut checks = Vec::new();
    let mut warnings = Vec::new();
    let mut ok = true;

    checks.push(DoctorCheck {
        name: "storage_connectivity".into(),
        status: "ok".into(),
        message: format!(
            "Connected to {backend} store (watermark seq={}).",
            counts.current_seq
        ),
        details: Some(json!({
            "backend": backend,
            "current_seq": counts.current_seq,
        })),
    });

    if let Some(ref diag) = sqlite {
        if diag.integrity_ok {
            checks.push(DoctorCheck {
                name: "sqlite_integrity".into(),
                status: "ok".into(),
                message: "SQLite PRAGMA quick_check passed.".into(),
                details: None,
            });
        } else {
            ok = false;
            checks.push(DoctorCheck {
                name: "sqlite_integrity".into(),
                status: "error".into(),
                message: format!("SQLite quick_check failed: {}", diag.integrity_message),
                details: None,
            });
        }

        let is_wal = diag.journal_mode.eq_ignore_ascii_case("wal");
        if is_wal {
            checks.push(DoctorCheck {
                name: "sqlite_wal".into(),
                status: "ok".into(),
                message: "SQLite journal_mode is WAL.".into(),
                details: None,
            });
        } else {
            warnings.push(format!(
                "SQLite journal_mode is '{}'; WAL mode is recommended for concurrent reads.",
                diag.journal_mode
            ));
            checks.push(DoctorCheck {
                name: "sqlite_wal".into(),
                status: "warn".into(),
                message: format!(
                    "SQLite journal_mode is '{}', expected 'wal'.",
                    diag.journal_mode
                ),
                details: None,
            });
        }

        if diag.page_count > 100 {
            let freelist_ratio = diag.freelist_count as f64 / diag.page_count as f64;
            if freelist_ratio > 0.30 {
                let msg = format!(
                    "SQLite freelist is {:.0}% of pages ({}/{}); run retention or incremental vacuum.",
                    freelist_ratio * 100.0,
                    diag.freelist_count,
                    diag.page_count
                );
                warnings.push(msg.clone());
                checks.push(DoctorCheck {
                    name: "sqlite_freelist".into(),
                    status: "warn".into(),
                    message: msg,
                    details: Some(json!({
                        "page_count": diag.page_count,
                        "freelist_count": diag.freelist_count,
                        "auto_vacuum": diag.auto_vacuum,
                    })),
                });
            } else {
                checks.push(DoctorCheck {
                    name: "sqlite_freelist".into(),
                    status: "ok".into(),
                    message: format!(
                        "SQLite freelist healthy ({}/{} pages, auto_vacuum={}).",
                        diag.freelist_count, diag.page_count, diag.auto_vacuum
                    ),
                    details: None,
                });
            }
        }
    }

    let resolved_collector_record: Option<PathBuf> = config
        .and_then(|c| c.manifest.retention_record_path.as_deref())
        .map(PathBuf::from)
        .or_else(|| {
            state_dir
                .map(Path::to_path_buf)
                .or_else(|| {
                    config
                        .and_then(|c| c.manifest.state_dir.as_deref())
                        .map(PathBuf::from)
                })
                .map(|dir| dir.join(COLLECTOR_RECORD_FILENAME))
        });

    let resolved_manager_record: Option<PathBuf> = config
        .and_then(|c| c.manifest.retention_grace_state_path.as_deref())
        .map(PathBuf::from)
        .or_else(|| {
            state_dir
                .map(Path::to_path_buf)
                .or_else(|| {
                    config
                        .and_then(|c| c.manifest.state_dir.as_deref())
                        .map(PathBuf::from)
                })
                .map(|dir| dir.join(MANAGER_RECORD_FILENAME))
        });

    if let Some(collector_path) = resolved_collector_record {
        let rec = read_retention_record(&collector_path);
        if rec.is_empty() {
            checks.push(DoctorCheck {
                name: "retention_state".into(),
                status: "info".into(),
                message: "No collector retention run record found yet.".into(),
                details: None,
            });
        } else {
            let ran_at = rec
                .get("last_run_at")
                .or_else(|| rec.get("ran_at"))
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            checks.push(DoctorCheck {
                name: "retention_state".into(),
                status: "ok".into(),
                message: format!("Last collector retention run recorded at {ran_at}."),
                details: Some(Value::Object(rec)),
            });
        }
    }

    if let Some(manager_path) = resolved_manager_record {
        let mgr = read_retention_record(&manager_path);
        if !mgr.is_empty() {
            let anchor = mgr
                .get("group_active_since")
                .and_then(|g| g.get("activity_events"))
                .and_then(Value::as_str)
                .unwrap_or("present");
            checks.push(DoctorCheck {
                name: "manager_retention_anchor".into(),
                status: "ok".into(),
                message: format!("Manager retention grace anchor active since {anchor}."),
                details: None,
            });
        }
    }

    if let Some(cfg) = config {
        let agent_query_enabled = cfg
            .agent_query_token
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        checks.push(DoctorCheck {
            name: "runtime_posture".into(),
            status: "ok".into(),
            message: format!(
                "otlp_ingest={}, debug_preview={}, agent_query_api={}",
                cfg.manifest.otlp_ingest_enabled,
                cfg.manifest.debug_preview_enabled,
                agent_query_enabled,
            ),
            details: Some(json!({
                "otlp_ingest_enabled": cfg.manifest.otlp_ingest_enabled,
                "debug_preview_enabled": cfg.manifest.debug_preview_enabled,
                "agent_query_enabled": agent_query_enabled,
                "preview_max_chars": cfg.manifest.preview_max_chars,
                "debug_preview_max_chars": cfg.manifest.debug_preview_max_chars,
                "retention_days": cfg.manifest.activity_events_days,
            })),
        });
    }

    Ok(DoctorReport {
        ok,
        backend,
        counts,
        oldest_retained_by_table,
        sqlite,
        checks,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::sqlite::SqliteStore;
    use tempfile::TempDir;

    #[tokio::test]
    async fn doctor_reports_sqlite_wal_integrity_counts_and_retention_state() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("telemetry.db");
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::write(
            state_dir.join(COLLECTOR_RECORD_FILENAME),
            r#"{"version":1,"last_run_at":"2026-04-22T12:00:00Z"}"#,
        )
        .unwrap();
        std::fs::write(
            state_dir.join(MANAGER_RECORD_FILENAME),
            r#"{"version":1,"group_active_since":{"activity_events":"2026-04-01T00:00:00Z"}}"#,
        )
        .unwrap();

        let store = TelemetryStore::Sqlite(SqliteStore::open_rw(&db_path).await.unwrap());
        let report = run_doctor(&store, None, Some(&state_dir)).await.unwrap();
        assert!(report.ok);
        assert_eq!(report.backend, "sqlite");
        assert!(report.sqlite.as_ref().unwrap().integrity_ok);
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.name == "sqlite_wal" && c.status == "ok")
        );
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.name == "retention_state" && c.status == "ok")
        );
        assert!(
            report
                .checks
                .iter()
                .any(|c| c.name == "manager_retention_anchor" && c.status == "ok")
        );
    }
}

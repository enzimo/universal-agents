//! Integrity, storage, retention-state, and posture diagnostics for `ua-telemetry doctor` and
//! `GET /api/admin/telemetry/doctor` (C99).

use crate::config::{
    ActivityCollectorRuntimeManifestV1, COLLECTOR_RECORD_FILENAME, CollectorRuntimeConfig,
    MANAGER_RECORD_FILENAME,
};
use crate::retention::{DEFAULT_RETENTION_INTERVAL_SECS, read_retention_record};
use crate::storage::{
    RetentionTable, SqliteDiagnostics, StorageError, TableRowCounts, TelemetryStore,
};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Controls how deep `run_doctor` checks run (fast on HTTP, optional full/exact from CLI, C99).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoctorOptions {
    /// Run full `PRAGMA integrity_check` instead of fast `PRAGMA quick_check(1)` on SQLite.
    pub full_integrity: bool,
    /// Run exact `COUNT(*)` on PostgreSQL instead of fast `pg_class.reltuples` estimates.
    pub exact_counts: bool,
}

impl DoctorOptions {
    /// Fast, non-blocking options for `GET /api/admin/telemetry/doctor`.
    pub const fn http_fast() -> Self {
        Self {
            full_integrity: false,
            exact_counts: false,
        }
    }
}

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

/// Derive the last live retention cutoff timestamp from `retention_run_activity_collector.json`,
/// returning `None` when retention has never run live deletes or is disabled (C97).
pub fn latest_live_retention_cutoff(
    config: Option<&CollectorRuntimeConfig>,
    state_dir: Option<&Path>,
) -> Option<String> {
    latest_live_retention_cutoff_with_manifest(config.map(|c| &c.manifest), state_dir)
}

/// Manifest-only variant of `latest_live_retention_cutoff` for read-only CLI commands that do not
/// require HTTP tokens.
pub fn latest_live_retention_cutoff_with_manifest(
    manifest: Option<&ActivityCollectorRuntimeManifestV1>,
    state_dir: Option<&Path>,
) -> Option<String> {
    let collector_path = resolve_collector_record_path(manifest, state_dir)?;
    let rec = read_retention_record(&collector_path);
    if rec.is_empty() {
        return None;
    }
    if rec.get("dry_run").and_then(Value::as_bool).unwrap_or(true) {
        return None;
    }
    let last_run_str = rec
        .get("last_run_at")
        .or_else(|| rec.get("ran_at"))
        .and_then(Value::as_str)?;
    let last_run = DateTime::parse_from_rfc3339(last_run_str)
        .ok()?
        .with_timezone(&Utc);
    let days = rec
        .get("group_days")
        .and_then(|g| g.get("activity_events"))
        .and_then(Value::as_i64)
        .or_else(|| manifest.map(|m| i64::from(m.activity_events_days)))
        .unwrap_or(0);
    if days <= 0 {
        return None;
    }
    let cutoff = last_run - ChronoDuration::days(days);
    Some(cutoff.to_rfc3339_opts(chrono::SecondsFormat::Micros, false))
}

fn resolve_collector_record_path(
    manifest: Option<&ActivityCollectorRuntimeManifestV1>,
    state_dir: Option<&Path>,
) -> Option<PathBuf> {
    manifest
        .and_then(|m| m.retention_record_path.as_deref())
        .map(PathBuf::from)
        .or_else(|| {
            state_dir
                .map(Path::to_path_buf)
                .or_else(|| {
                    manifest
                        .and_then(|m| m.state_dir.as_deref())
                        .map(PathBuf::from)
                })
                .map(|dir| dir.join(COLLECTOR_RECORD_FILENAME))
        })
}

fn resolve_manager_record_path(
    manifest: Option<&ActivityCollectorRuntimeManifestV1>,
    state_dir: Option<&Path>,
) -> Option<PathBuf> {
    manifest
        .and_then(|m| m.retention_grace_state_path.as_deref())
        .map(PathBuf::from)
        .or_else(|| {
            state_dir
                .map(Path::to_path_buf)
                .or_else(|| {
                    manifest
                        .and_then(|m| m.state_dir.as_deref())
                        .map(PathBuf::from)
                })
                .map(|dir| dir.join(MANAGER_RECORD_FILENAME))
        })
}

/// Run non-mutating storage, SQLite integrity, retention-state, and configuration posture checks.
pub async fn run_doctor(
    store: &TelemetryStore,
    config: Option<&CollectorRuntimeConfig>,
    state_dir: Option<&Path>,
    options: DoctorOptions,
) -> Result<DoctorReport, StorageError> {
    let agent_query_enabled = config.map(|cfg| {
        cfg.agent_query_token
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    });
    run_doctor_with_manifest(
        store,
        config.map(|c| &c.manifest),
        agent_query_enabled,
        state_dir,
        None,
        options,
    )
    .await
}

/// Manifest-only variant of `run_doctor` usable from read-only CLI commands without HTTP tokens.
pub async fn run_doctor_with_manifest(
    store: &TelemetryStore,
    manifest: Option<&ActivityCollectorRuntimeManifestV1>,
    agent_query_enabled: Option<bool>,
    state_dir: Option<&Path>,
    team_override: Option<&str>,
    options: DoctorOptions,
) -> Result<DoctorReport, StorageError> {
    let backend = store.backend_name().to_string();
    let counts = if options.exact_counts {
        store.table_row_counts().await?
    } else {
        store.estimated_table_row_counts().await?
    };
    let sqlite = store.sqlite_diagnostics(options.full_integrity).await?;

    let mut oldest_retained_by_table = BTreeMap::new();
    let team_filter = team_override
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            manifest
                .map(|m| m.team_id.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    for table in RetentionTable::ALL {
        let oldest = store
            .oldest_row_timestamp_for_team(table, team_filter.clone(), None)
            .await?;
        oldest_retained_by_table.insert(table.table_name().to_string(), oldest);
    }

    let mut checks = Vec::new();
    let mut warnings = Vec::new();
    let mut ok = true;

    checks.push(DoctorCheck {
        name: "storage_connectivity".into(),
        status: "ok".into(),
        message: format!(
            "Connected to {backend} store (watermark seq={}, counts={}).",
            counts.current_seq,
            if counts.estimated {
                "estimated"
            } else {
                "exact"
            }
        ),
        details: Some(json!({
            "backend": backend,
            "current_seq": counts.current_seq,
            "counts_estimated": counts.estimated,
        })),
    });

    if let Some(ref diag) = sqlite {
        if diag.integrity_ok {
            checks.push(DoctorCheck {
                name: "sqlite_integrity".into(),
                status: "ok".into(),
                message: format!("SQLite PRAGMA {} passed.", diag.integrity_check_kind),
                details: Some(json!({ "check": diag.integrity_check_kind })),
            });
        } else {
            ok = false;
            checks.push(DoctorCheck {
                name: "sqlite_integrity".into(),
                status: "error".into(),
                message: format!(
                    "SQLite PRAGMA {} failed: {}",
                    diag.integrity_check_kind, diag.integrity_message
                ),
                details: Some(json!({ "check": diag.integrity_check_kind })),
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

    if let Some(collector_path) = resolve_collector_record_path(manifest, state_dir) {
        let rec = read_retention_record(&collector_path);
        if rec.is_empty() {
            checks.push(DoctorCheck {
                name: "retention_state".into(),
                status: "info".into(),
                message: "No collector retention run record found yet.".into(),
                details: None,
            });
        } else {
            let ran_at_opt = rec
                .get("last_run_at")
                .or_else(|| rec.get("ran_at"))
                .and_then(Value::as_str);
            let stale_threshold =
                ChronoDuration::seconds((DEFAULT_RETENTION_INTERVAL_SECS * 2) as i64);
            let retention_enabled = manifest.is_none_or(|m| m.activity_events_days > 0);
            let is_stale = retention_enabled
                && ran_at_opt
                    .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                    .map(|dt| Utc::now() - dt.with_timezone(&Utc) > stale_threshold)
                    .unwrap_or(false);
            if is_stale {
                let msg = format!(
                    "Collector retention last ran at {} (older than {} hours); retention loop may be stalled.",
                    ran_at_opt.unwrap_or("unknown"),
                    (DEFAULT_RETENTION_INTERVAL_SECS * 2) / 3600
                );
                warnings.push(msg.clone());
                checks.push(DoctorCheck {
                    name: "retention_state".into(),
                    status: "warn".into(),
                    message: msg,
                    details: Some(Value::Object(rec)),
                });
            } else {
                checks.push(DoctorCheck {
                    name: "retention_state".into(),
                    status: "ok".into(),
                    message: format!(
                        "Last collector retention run recorded at {}.",
                        ran_at_opt.unwrap_or("pending")
                    ),
                    details: Some(Value::Object(rec)),
                });
            }
        }
    }

    if let Some(manager_path) = resolve_manager_record_path(manifest, state_dir) {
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

    if let Some(m) = manifest {
        let agent_query_api = agent_query_enabled.unwrap_or(m.agent_query_token.is_some());
        checks.push(DoctorCheck {
            name: "runtime_posture".into(),
            status: "ok".into(),
            message: format!(
                "otlp_ingest={}, debug_preview={}, agent_query_api={}",
                m.otlp_ingest_enabled, m.debug_preview_enabled, agent_query_api,
            ),
            details: Some(json!({
                "otlp_ingest_enabled": m.otlp_ingest_enabled,
                "debug_preview_enabled": m.debug_preview_enabled,
                "agent_query_enabled": agent_query_api,
                "preview_max_chars": m.preview_max_chars,
                "debug_preview_max_chars": m.debug_preview_max_chars,
                "retention_days": m.activity_events_days,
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
    use crate::retention::format_utc_iso;
    use crate::storage::sqlite::SqliteStore;
    use tempfile::TempDir;

    #[tokio::test]
    async fn doctor_uses_quick_check_on_http_full_on_cli_and_warns_on_stale_retention() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("telemetry.db");
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();
        let stale_ts = format_utc_iso(Utc::now() - ChronoDuration::hours(24));
        std::fs::write(
            state_dir.join(COLLECTOR_RECORD_FILENAME),
            format!(r#"{{"record_version":1,"last_run_at":"{stale_ts}","dry_run":false}}"#),
        )
        .unwrap();
        std::fs::write(
            state_dir.join(MANAGER_RECORD_FILENAME),
            r#"{"record_version":1,"group_active_since":{"activity_events":"2026-04-01T00:00:00Z"}}"#,
        )
        .unwrap();

        let store = TelemetryStore::Sqlite(SqliteStore::open_rw(&db_path).await.unwrap());
        let fast_report = run_doctor(&store, None, Some(&state_dir), DoctorOptions::http_fast())
            .await
            .unwrap();
        assert!(fast_report.ok);
        assert_eq!(fast_report.backend, "sqlite");
        assert_eq!(
            fast_report.sqlite.as_ref().unwrap().integrity_check_kind,
            "quick_check"
        );
        assert!(
            fast_report
                .checks
                .iter()
                .any(|c| c.name == "sqlite_integrity" && c.message.contains("quick_check"))
        );
        assert!(
            fast_report
                .checks
                .iter()
                .any(|c| c.name == "retention_state" && c.status == "warn")
        );
        assert!(!fast_report.warnings.is_empty());

        let full_report = run_doctor(
            &store,
            None,
            Some(&state_dir),
            DoctorOptions {
                full_integrity: true,
                exact_counts: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(
            full_report.sqlite.as_ref().unwrap().integrity_check_kind,
            "integrity_check"
        );
        assert!(
            full_report
                .checks
                .iter()
                .any(|c| c.name == "sqlite_integrity" && c.message.contains("integrity_check"))
        );
    }

    #[test]
    fn c101_latest_live_retention_cutoff_handles_dry_run_and_live_cutoffs() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        std::fs::create_dir_all(&state_dir).unwrap();

        // Missing record -> None.
        assert_eq!(latest_live_retention_cutoff(None, Some(&state_dir)), None);

        // dry_run=true -> None (never marks live queries aged out during grace/dry-run).
        let run_ts = Utc::now();
        let run_iso = format_utc_iso(run_ts);
        std::fs::write(
            state_dir.join(COLLECTOR_RECORD_FILENAME),
            format!(
                r#"{{"record_version":1,"last_run_at":"{run_iso}","dry_run":true,"group_days":{{"activity_events":45}}}}"#
            ),
        )
        .unwrap();
        assert_eq!(latest_live_retention_cutoff(None, Some(&state_dir)), None);

        // Live run with 45-day retention -> cutoff is last_run - 45 days.
        std::fs::write(
            state_dir.join(COLLECTOR_RECORD_FILENAME),
            format!(
                r#"{{"record_version":1,"last_run_at":"{run_iso}","dry_run":false,"group_days":{{"activity_events":45}}}}"#
            ),
        )
        .unwrap();
        let cutoff = latest_live_retention_cutoff(None, Some(&state_dir))
            .expect("live retention run must produce a cutoff");
        let since_recent = (run_ts - ChronoDuration::days(7))
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, false);
        let since_old = (run_ts - ChronoDuration::days(60))
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, false);
        assert!(
            cutoff < since_recent,
            "cutoff ({cutoff}) must be older than 7-day window ({since_recent})"
        );
        assert!(
            cutoff > since_old,
            "cutoff ({cutoff}) must be newer than 60-day window ({since_old})"
        );
    }
}

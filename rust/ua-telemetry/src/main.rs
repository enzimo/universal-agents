//! Entry point for the `ua-telemetry` binary.
//!
//! Security invariants:
//! - Secrets (tokens, PostgreSQL DSN) are NEVER accepted on CLI arguments; they are resolved
//!   exclusively from environment variables or `*_FILE` companions referenced by `UA_RUNTIME_MANIFEST`.
//! - Retention has no production clock-override flag (`--dry-run` can only force count-only mode,
//!   never bypass the 3-day manager grace window).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing_subscriber::EnvFilter;
use ua_telemetry::cli::run_operator_cli;
use ua_telemetry::config::{
    UA_RUNTIME_MANIFEST_ENV, load_manifest_and_storage_only, load_runtime_config,
};
use ua_telemetry::http::{AppState, serve_http};
use ua_telemetry::retention::{
    DEFAULT_RETENTION_INTERVAL_SECS, RetentionConfig, ensure_retention_record, run_retention_loop,
    run_retention_once,
};
use ua_telemetry::storage::{SqlDialect, TelemetryStore, canonical_schema_sql};

fn init_logging(default_level: &str) {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .try_init();
}

fn usage() -> &'static str {
    "Usage:
  ua-telemetry serve [--manifest <PATH>]
  ua-telemetry retention run [--manifest <PATH>] [--dry-run]
  ua-telemetry schema --dialect <sqlite|postgres>
  ua-telemetry summary [TARGET] [FILTERS] [--json]
  ua-telemetry timeline [TARGET] [FILTERS] [--json]
  ua-telemetry actions [TARGET] [FILTERS] [--action-id <ID>] [--include-debug] [--json]
  ua-telemetry usage [TARGET] [FILTERS] [--group-by <model|provider|agent|agent_type|task|objective|schedule|day>] [--json]
  ua-telemetry observations [TARGET] [FILTERS] [--json]
  ua-telemetry traces [TARGET] [FILTERS] [--json]
  ua-telemetry trace <TRACE_ID> [TARGET] [--team <TEAM>] [--scope <ID>] [--through-sequence <N>] [--limit <N>] [--json]
  ua-telemetry scope create --name <NAME> [TARGET] [FILTERS] [--json]
  ua-telemetry scope list [TARGET] [--team <TEAM>] [--json]
  ua-telemetry scope show <SCOPE_ID> [TARGET] [--json]
  ua-telemetry doctor [TARGET] [--full] [--fast|--exact] [--json]
  ua-telemetry backup <DEST_PATH> [TARGET] [--json]
  ua-telemetry --version | -V | --help | -h

TARGET: --db <SQLITE_PATH> | --manifest <PATH> | --backend postgres [--postgres-dsn-env <ENV_VAR>]
Secrets are read only from environment variables or *_FILE paths (never CLI arguments)."
}

fn resolve_manifest_path(explicit: Option<PathBuf>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        return Ok(path);
    }
    std::env::var(UA_RUNTIME_MANIFEST_ENV)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!(
                "No runtime manifest specified. Set {UA_RUNTIME_MANIFEST_ENV} or pass --manifest <PATH>."
            )
        })
}

fn parse_manifest_arg(args: &[String]) -> Result<(Option<PathBuf>, bool), String> {
    let mut manifest: Option<PathBuf> = None;
    let mut dry_run = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("--manifest requires a file path.".to_string());
                };
                manifest = Some(PathBuf::from(val));
            }
            "--dry-run" => {
                dry_run = true;
            }
            "--json" => {
                // JSON is the default output format for retention run.
            }
            other => {
                return Err(format!("Unknown argument: {other}"));
            }
        }
        i += 1;
    }
    Ok((manifest, dry_run))
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                let _ = sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
}

fn normalize_bind_host(host: &str) -> &str {
    // C126: Strip one pair of surrounding brackets from IPv6 literals like `[::1]` or `[::]`
    // so `TcpListener::bind((host, port))` parses them as IPv6 addresses instead of DNS lookups.
    host.strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host)
}

fn format_bind_display(host: &str, port: u16) -> String {
    let bare = normalize_bind_host(host);
    if bare.contains(':') {
        format!("[{bare}]:{port}")
    } else {
        format!("{bare}:{port}")
    }
}

async fn cmd_serve(args: &[String]) -> Result<(), String> {
    let (explicit_manifest, dry_run) = parse_manifest_arg(args)?;
    if dry_run {
        return Err("--dry-run is only supported on `ua-telemetry retention run`.".to_string());
    }
    let manifest_path = resolve_manifest_path(explicit_manifest)?;
    let cfg = load_runtime_config(&manifest_path).map_err(|e| e.to_string())?;
    let store = TelemetryStore::open_rw(&cfg.storage)
        .await
        .map_err(|e| e.to_string())?;

    // F12/C126: Bind via `(normalize_bind_host(host), port)` so both bare (`::1`, `::`)
    // and bracketed (`[::1]`, `[::]`) IPv6 literals work cleanly.
    let bind_host = normalize_bind_host(&cfg.manifest.bind_host);
    let bind_display = format_bind_display(&cfg.manifest.bind_host, cfg.manifest.bind_port);
    let listener = TcpListener::bind((bind_host, cfg.manifest.bind_port))
        .await
        .map_err(|err| format!("Failed to bind activity collector on {bind_display}: {err}"))?;
    let local_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| bind_display.clone());

    tracing::info!(
        event = "telemetry_collector_listening",
        address = %local_addr,
        team_id = %cfg.manifest.team_id,
        user_url_path = %cfg.manifest.user_url_path,
        admin_url_path = %cfg.manifest.admin_url_path,
        "Activity collector listening"
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let signal_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        tracing::info!(
            event = "telemetry_collector_shutdown_signal",
            "Received shutdown signal; draining HTTP server and retention loop"
        );
        let _ = signal_tx.send(true);
    });

    let retention_handle = RetentionConfig::from_runtime(&cfg).map(|ret_cfg| {
        let ret_store = store.clone();
        let ret_rx = shutdown_rx.clone();
        tokio::spawn(run_retention_loop(
            ret_store,
            ret_cfg,
            Duration::from_secs(DEFAULT_RETENTION_INTERVAL_SECS),
            ret_rx,
        ))
    });

    let state = Arc::new(AppState::new(cfg, store));
    let serve_result = serve_http(state, listener, shutdown_rx).await;

    let _ = shutdown_tx.send(true);
    if let Some(handle) = retention_handle {
        // C73d: Retention checks shutdown between batches; 8s stays safely inside the launcher's
        // 10s SIGTERM grace window so shutdown finishes cleanly without SIGKILL.
        match tokio::time::timeout(Duration::from_secs(8), handle).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                tracing::warn!(
                    event = "store_retention_task_join_error",
                    error = %err,
                    "Retention background task exited abnormally during shutdown"
                );
            }
            Err(_) => {
                tracing::warn!(
                    event = "store_retention_shutdown_timeout",
                    "Retention background task did not exit within 8s during shutdown"
                );
            }
        }
    }

    serve_result.map_err(|err| format!("HTTP server error: {err}"))
}

async fn cmd_retention_run(args: &[String]) -> Result<bool, String> {
    let (explicit_manifest, dry_run) = parse_manifest_arg(args)?;
    let manifest_path = resolve_manifest_path(explicit_manifest)?;
    // F11: Resolve storage + retention config without requiring HTTP bearer tokens.
    let (manifest, storage) =
        load_manifest_and_storage_only(&manifest_path).map_err(|e| e.to_string())?;
    let mut ret_cfg = RetentionConfig::from_manifest(&manifest).ok_or_else(|| {
        "Retention paths are not configured in the activity collector manifest.".to_string()
    })?;
    ret_cfg.force_dry_run = dry_run;

    let store = TelemetryStore::open_rw(&storage)
        .await
        .map_err(|e| e.to_string())?;
    // F5: Do not create or overwrite the retention record file on manual --dry-run.
    if !dry_run {
        ensure_retention_record(&ret_cfg, chrono::Utc::now());
    }
    let outcome = run_retention_once(&store, &ret_cfg)
        .await
        .map_err(|e| e.to_string())?;
    let serialized = serde_json::to_string_pretty(&outcome)
        .map_err(|e| format!("Failed to serialize retention result: {e}"))?;
    println!("{serialized}");
    Ok(outcome.succeeded)
}

fn cmd_schema(args: &[String]) -> Result<(), String> {
    let mut dialect: Option<SqlDialect> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    return Err("--dialect requires 'sqlite' or 'postgres'.".to_string());
                };
                dialect = match val.to_ascii_lowercase().as_str() {
                    "sqlite" => Some(SqlDialect::Sqlite),
                    "postgres" | "postgresql" => Some(SqlDialect::Postgres),
                    other => {
                        return Err(format!(
                            "Unsupported SQL dialect '{other}' (expected 'sqlite' or 'postgres')."
                        ));
                    }
                };
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
        i += 1;
    }
    let Some(dialect) = dialect else {
        return Err("--dialect <sqlite|postgres> is required.".to_string());
    };
    print!("{}", canonical_schema_sql(dialect));
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let default_log = if args.first().map(String::as_str) == Some("serve") {
        "info"
    } else {
        "warn"
    };
    init_logging(default_log);
    if args.is_empty() || matches!(args[0].as_str(), "--help" | "-h" | "help") {
        println!("{}", usage());
        return ExitCode::SUCCESS;
    }
    if matches!(args[0].as_str(), "--version" | "-V") {
        println!("ua-telemetry {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "serve" => match cmd_serve(&args[1..]).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(msg) => {
                eprintln!("{msg}");
                ExitCode::FAILURE
            }
        },
        "retention" => {
            if args.get(1).map(String::as_str) != Some("run") {
                eprintln!("Usage: ua-telemetry retention run [--manifest <PATH>] [--dry-run]");
                return ExitCode::from(2);
            }
            match cmd_retention_run(&args[2..]).await {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::FAILURE,
                Err(msg) => {
                    eprintln!("{msg}");
                    ExitCode::FAILURE
                }
            }
        }
        "schema" => match cmd_schema(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(msg) => {
                eprintln!("{msg}");
                ExitCode::from(2)
            }
        },
        other => match run_operator_cli(other, &args[1..]).await {
            Ok(Some(out)) => {
                if !out.stdout.is_empty() {
                    println!("{}", out.stdout);
                }
                ExitCode::from(out.exit_code)
            }
            Ok(None) => {
                eprintln!("Unknown command '{other}'.\n\n{}", usage());
                ExitCode::from(2)
            }
            Err(msg) => {
                eprintln!("{msg}");
                ExitCode::FAILURE
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f12_format_bind_display_brackets_bare_ipv6_literals() {
        assert_eq!(format_bind_display("127.0.0.1", 8765), "127.0.0.1:8765");
        assert_eq!(format_bind_display("::1", 8765), "[::1]:8765");
        assert_eq!(format_bind_display("::", 8765), "[::]:8765");
        assert_eq!(format_bind_display("[::1]", 8765), "[::1]:8765");
    }

    #[tokio::test]
    async fn f12_tcp_listener_binds_bare_ipv6_loopback_tuple() {
        // F12/C126: Bind BOTH bare `::1` and bracketed `[::1]` through normalize_bind_host.
        for raw_host in ["::1", "[::1]"] {
            let bind_host = normalize_bind_host(raw_host);
            match TcpListener::bind((bind_host, 0u16)).await {
                Ok(listener) => {
                    let addr = listener.local_addr().unwrap();
                    assert!(addr.is_ipv6());
                    assert!(addr.port() > 0);
                }
                Err(err) if err.kind() == std::io::ErrorKind::AddrNotAvailable => {}
                Err(err) => panic!("unexpected error binding {raw_host} via {bind_host}: {err}"),
            }
        }
    }
}

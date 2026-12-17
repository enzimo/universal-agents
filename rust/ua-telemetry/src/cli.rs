//! Operator CLI command execution for `ua-telemetry` (Phase 3 / CP8).
//!
//! Design invariants:
//! - Secrets (PostgreSQL DSN, bearer tokens) are NEVER accepted on CLI arguments; PostgreSQL DSNs
//!   are resolved exclusively from `--manifest`, `UA_RUNTIME_MANIFEST`, or `--postgres-dsn-env`
//!   (default `ACTIVITY_COLLECTOR_POSTGRES_DSN` plus its `*_FILE` companion).
//! - All read-only inspection commands (`summary`, `timeline`, `actions`, `usage`, `observations`,
//!   `traces`, `trace`, `scope list`, `scope show`, `doctor`, `backup`) open the store with
//!   `TelemetryStore::open_readonly` so they NEVER run schema migrations or mutate a database.
//! - Only `scope create` opens read-write (`TelemetryStore::open_rw`).

use crate::analytics::{
    ActionsReport, AnalyticsRequest, AudienceView, ObservationsReport, SCOPE_LOWER_BOUNDS_KEY,
    TelemetrySummaryReport, TimelineReport, TraceDetailReport, TraceListReport, UsageReport,
    capture_scope_lower_bounds, parse_time_bound, query_actions, query_observations, query_summary,
    query_timeline, query_trace_detail, query_traces, query_usage,
};
use crate::config::{
    ActivityCollectorRuntimeManifestV1, ResolvedStorageConfig, RuntimeSecretReferenceV1,
    UA_RUNTIME_MANIFEST_ENV, parse_and_verify_manifest, resolve_secret_ref, resolve_storage_only,
};
use crate::doctor::{
    DoctorOptions, DoctorReport, latest_live_retention_cutoff_with_manifest,
    run_doctor_with_manifest,
};
use crate::models::TelemetryScope;
use crate::retention::format_utc_iso;
use crate::storage::TelemetryStore;
use chrono::Utc;
use serde_json::{Map, Value, json};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Default environment variable name holding the collector PostgreSQL DSN when `--backend postgres`
/// is used without `--manifest`.
pub const DEFAULT_POSTGRES_DSN_ENV: &str = "ACTIVITY_COLLECTOR_POSTGRES_DSN";

/// CLI command output ready for printing by `main.rs` or asserting directly in tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOutput {
    pub stdout: String,
    pub exit_code: u8,
}

impl CliOutput {
    fn ok(stdout: String) -> Self {
        Self {
            stdout,
            exit_code: 0,
        }
    }

    fn with_code(stdout: String, exit_code: u8) -> Self {
        Self { stdout, exit_code }
    }
}

/// Resolved storage connection and optional manifest metadata for CLI commands.
struct ResolvedCliTarget {
    storage: ResolvedStorageConfig,
    manifest: Option<ActivityCollectorRuntimeManifestV1>,
    state_dir: Option<PathBuf>,
    default_team_id: Option<String>,
}

#[derive(Debug, Default)]
struct CommonCliArgs {
    manifest: Option<PathBuf>,
    db: Option<PathBuf>,
    backend: Option<String>,
    postgres_dsn_env: Option<String>,
    state_dir: Option<PathBuf>,
    team_id: Option<String>,
    since: Option<String>,
    until: Option<String>,
    scope_id: Option<String>,
    through_sequence: Option<i64>,
    task_id: Option<String>,
    top_level_task_id: Option<String>,
    conversation_id: Option<String>,
    agent_id: Option<String>,
    named_agent_type: Option<String>,
    provider: Option<String>,
    model_id: Option<String>,
    tool_name: Option<String>,
    action_id: Option<String>,
    trace_id: Option<String>,
    group_by: Option<String>,
    limit: Option<usize>,
    include_debug: bool,
    json: bool,
    // Doctor-specific flags
    full: bool,
    fast: bool,
    // Scope create flags
    name: Option<String>,
    description: Option<String>,
    created_by: Option<String>,
    // Help flag (`-h` / `--help`, C108)
    help: bool,
    // Positional arguments (e.g. trace_id, scope_id, backup dest)
    positionals: Vec<String>,
}

fn check_forbidden_secret_flag(flag: &str) -> Result<(), String> {
    let base = flag.split('=').next().unwrap_or(flag);
    if matches!(
        base,
        "--postgres-dsn"
            | "--dsn"
            | "--database-url"
            | "--token"
            | "--admin-token"
            | "--user-token"
            | "--ingest-token"
            | "--agent-query-token"
            | "--password"
    ) {
        return Err(format!(
            "Refusing secret flag '{base}' on command-line arguments. Pass credentials only via --manifest, {UA_RUNTIME_MANIFEST_ENV}, or --postgres-dsn-env <ENV_VAR> (default {DEFAULT_POSTGRES_DSN_ENV})."
        ));
    }
    Ok(())
}

fn validate_no_nul(args: &[String]) -> Result<(), String> {
    for arg in args {
        if arg.contains('\0') {
            return Err("CLI arguments must not contain NUL bytes.".to_string());
        }
    }
    Ok(())
}

fn reject_unexpected_positionals(
    parsed: &CommonCliArgs,
    max_allowed: usize,
    cmd_name: &str,
) -> Result<(), String> {
    if parsed.positionals.len() > max_allowed {
        return Err(format!(
            "Unexpected positional argument(s) for `{cmd_name}`: {:?}. Flags must start with `--`.",
            &parsed.positionals[max_allowed..]
        ));
    }
    Ok(())
}

fn parse_common_args(args: &[String]) -> Result<CommonCliArgs, String> {
    validate_no_nul(args)?;
    let mut parsed = CommonCliArgs::default();
    let mut i = 0usize;
    let mut after_double_dash = false;
    while i < args.len() {
        let raw = &args[i];
        if after_double_dash {
            parsed.positionals.push(raw.clone());
            i += 1;
            continue;
        }
        if raw == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }
        if matches!(raw.as_str(), "-h" | "--help") {
            parsed.help = true;
            i += 1;
            continue;
        }
        check_forbidden_secret_flag(raw)?;
        let (flag, inline_val) = if raw.starts_with("--") {
            match raw.split_once('=') {
                Some((k, v)) => (k, Some(v.to_string())),
                None => (raw.as_str(), None),
            }
        } else if raw.starts_with('-') && raw.len() > 1 {
            // C108: Never treat unknown short flags like `-x` as positional filenames/IDs.
            return Err(format!(
                "Unknown option: {raw}. Pass `--` before a positional argument starting with `-`."
            ));
        } else {
            parsed.positionals.push(raw.clone());
            i += 1;
            continue;
        };

        let mut next_val = |flag_name: &str| -> Result<String, String> {
            if let Some(v) = inline_val.clone() {
                return Ok(v);
            }
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{flag_name} requires a value."))
        };

        match flag {
            "--manifest" => parsed.manifest = Some(PathBuf::from(next_val(flag)?)),
            "--db" | "--sqlite-path" => parsed.db = Some(PathBuf::from(next_val(flag)?)),
            "--backend" => parsed.backend = Some(next_val(flag)?),
            "--postgres-dsn-env" => parsed.postgres_dsn_env = Some(next_val(flag)?),
            "--state-dir" => parsed.state_dir = Some(PathBuf::from(next_val(flag)?)),
            "--team" | "--team-id" => parsed.team_id = Some(next_val(flag)?),
            "--since" => parsed.since = Some(next_val(flag)?),
            "--until" => parsed.until = Some(next_val(flag)?),
            "--scope" | "--scope-id" => parsed.scope_id = Some(next_val(flag)?),
            "--through-sequence" => {
                let raw_seq = next_val(flag)?;
                let seq = raw_seq.trim().parse::<i64>().map_err(|_| {
                    "--through-sequence must be a non-negative integer.".to_string()
                })?;
                if seq < 0 {
                    return Err("--through-sequence must be a non-negative integer.".to_string());
                }
                parsed.through_sequence = Some(seq);
            }
            "--task-id" | "--task" => parsed.task_id = Some(next_val(flag)?),
            "--top-level-task-id" | "--root-task" => {
                parsed.top_level_task_id = Some(next_val(flag)?)
            }
            "--conversation-id" | "--conversation" => {
                parsed.conversation_id = Some(next_val(flag)?)
            }
            "--agent-id" | "--agent" => parsed.agent_id = Some(next_val(flag)?),
            "--agent-type" | "--named-agent-type" => {
                parsed.named_agent_type = Some(next_val(flag)?)
            }
            "--provider" => parsed.provider = Some(next_val(flag)?),
            "--model" | "--model-id" => parsed.model_id = Some(next_val(flag)?),
            "--tool" | "--tool-name" => parsed.tool_name = Some(next_val(flag)?),
            "--action-id" => parsed.action_id = Some(next_val(flag)?),
            "--trace-id" => parsed.trace_id = Some(next_val(flag)?),
            "--group-by" => parsed.group_by = Some(next_val(flag)?),
            "--limit" => {
                let raw_lim = next_val(flag)?;
                let lim = raw_lim
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "--limit must be a positive integer.".to_string())?;
                if lim == 0 {
                    return Err("--limit must be a positive integer.".to_string());
                }
                parsed.limit = Some(lim);
            }
            "--name" => parsed.name = Some(next_val(flag)?),
            "--description" => parsed.description = Some(next_val(flag)?),
            "--created-by" => parsed.created_by = Some(next_val(flag)?),
            "--include-debug" => parsed.include_debug = true,
            "--json" => parsed.json = true,
            "--full" => parsed.full = true,
            "--fast" => parsed.fast = true,
            "--exact" => parsed.fast = false,
            other => return Err(format!("Unknown option: {other}")),
        }
        i += 1;
    }
    Ok(parsed)
}

fn resolve_target_with_env<F>(
    args: &CommonCliArgs,
    env_lookup: F,
) -> Result<ResolvedCliTarget, String>
where
    F: Fn(&str) -> Option<String>,
{
    // 1. Direct SQLite path (--db)
    if let Some(ref db_path) = args.db {
        if args.manifest.is_some() {
            return Err("Specify either --db or --manifest, not both.".to_string());
        }
        if args
            .backend
            .as_deref()
            .is_some_and(|b| !b.eq_ignore_ascii_case("sqlite"))
        {
            return Err("--db is only valid with SQLite storage.".to_string());
        }
        return Ok(ResolvedCliTarget {
            storage: ResolvedStorageConfig::Sqlite {
                path: db_path.clone(),
            },
            manifest: None,
            state_dir: args.state_dir.clone(),
            default_team_id: args.team_id.clone(),
        });
    }

    // 2. Explicit PostgreSQL env var mode (--backend postgres)
    if let Some(ref backend) = args.backend {
        let lower = backend.trim().to_ascii_lowercase();
        if lower == "postgres" || lower == "postgresql" {
            let env_name = args
                .postgres_dsn_env
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_POSTGRES_DSN_ENV);
            let secret_ref = RuntimeSecretReferenceV1 {
                env_var: env_name.to_string(),
                file_env_var: format!("{env_name}_FILE"),
            };
            let dsn = resolve_secret_ref(&secret_ref, &env_lookup)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| {
                    format!(
                        "PostgreSQL DSN environment variable '{env_name}' (or '{env_name}_FILE') is not set."
                    )
                })?;
            return Ok(ResolvedCliTarget {
                storage: ResolvedStorageConfig::Postgres { dsn },
                manifest: None,
                state_dir: args.state_dir.clone(),
                default_team_id: args.team_id.clone(),
            });
        } else if lower != "sqlite" {
            return Err(format!(
                "Unsupported --backend '{backend}'. Expected 'sqlite' or 'postgres'."
            ));
        }
    }

    // 3. Manifest path (--manifest or UA_RUNTIME_MANIFEST) — resolves storage ONLY (no HTTP tokens required).
    let manifest_path = args
        .manifest
        .clone()
        .or_else(|| {
            env_lookup(UA_RUNTIME_MANIFEST_ENV)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .ok_or_else(|| {
            format!(
                "No telemetry database target specified. Pass --db <SQLITE_PATH>, --manifest <PATH>, --backend postgres, or set {UA_RUNTIME_MANIFEST_ENV}."
            )
        })?;
    let raw = std::fs::read_to_string(&manifest_path)
        .map_err(|err| format!("Failed to read manifest {}: {err}", manifest_path.display()))?;
    let manifest = parse_and_verify_manifest(&raw).map_err(|e| e.to_string())?;
    let storage = resolve_storage_only(&manifest, &env_lookup).map_err(|e| e.to_string())?;
    let state_dir = args
        .state_dir
        .clone()
        .or_else(|| manifest.state_dir.as_deref().map(PathBuf::from));
    let default_team_id = args.team_id.clone().or_else(|| {
        let t = manifest.team_id.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    });
    Ok(ResolvedCliTarget {
        storage,
        manifest: Some(manifest),
        state_dir,
        default_team_id,
    })
}

fn build_analytics_request(args: &CommonCliArgs, target: &ResolvedCliTarget) -> AnalyticsRequest {
    let team_id = args
        .team_id
        .clone()
        .or_else(|| target.default_team_id.clone());
    let live_retention_cutoff = latest_live_retention_cutoff_with_manifest(
        target.manifest.as_ref(),
        target.state_dir.as_deref(),
    );
    AnalyticsRequest {
        team_id,
        since: args.since.clone(),
        until: args.until.clone(),
        scope_id: args.scope_id.clone(),
        through_sequence: args.through_sequence,
        task_id: args.task_id.clone(),
        top_level_task_id: args.top_level_task_id.clone(),
        conversation_id: args.conversation_id.clone(),
        agent_id: args.agent_id.clone(),
        named_agent_type: args.named_agent_type.clone(),
        provider: args.provider.clone(),
        model_id: args.model_id.clone(),
        tool_name: args.tool_name.clone(),
        action_id: args.action_id.clone(),
        trace_id: args.trace_id.clone(),
        group_by: args.group_by.clone(),
        limit: args.limit,
        live_retention_cutoff,
    }
}

fn cli_audience(args: &CommonCliArgs) -> AudienceView {
    AudienceView::Admin {
        include_debug: args.include_debug,
    }
}

/// Dispatch any Phase 3 operator CLI subcommand. Returns `Ok(Some(output))` if handled,
/// `Ok(None)` if `cmd` is not a Phase 3 operator subcommand (e.g. `serve`, `retention`, `schema`).
pub async fn run_operator_cli(cmd: &str, rest: &[String]) -> Result<Option<CliOutput>, String> {
    run_operator_cli_with_env(cmd, rest, |k| std::env::var(k).ok()).await
}

/// Testable entry point accepting an explicit environment lookup closure.
pub async fn run_operator_cli_with_env<F>(
    cmd: &str,
    rest: &[String],
    env_lookup: F,
) -> Result<Option<CliOutput>, String>
where
    F: Fn(&str) -> Option<String>,
{
    match cmd {
        "summary" => cmd_summary(rest, env_lookup).await.map(Some),
        "timeline" => cmd_timeline(rest, env_lookup).await.map(Some),
        "actions" => cmd_actions(rest, env_lookup).await.map(Some),
        "usage" => cmd_usage(rest, env_lookup).await.map(Some),
        "observations" => cmd_observations(rest, env_lookup).await.map(Some),
        "traces" => cmd_traces(rest, env_lookup).await.map(Some),
        "trace" => cmd_trace_detail(rest, env_lookup).await.map(Some),
        "scope" => cmd_scope(rest, env_lookup).await.map(Some),
        "doctor" => cmd_doctor(rest, env_lookup).await.map(Some),
        "backup" => cmd_backup(rest, env_lookup).await.map(Some),
        _ => Ok(None),
    }
}

async fn open_readonly_target(target: &ResolvedCliTarget) -> Result<TelemetryStore, String> {
    TelemetryStore::open_readonly(&target.storage)
        .await
        .map_err(|err| err.to_string())
}

fn to_pretty_json<T: serde::Serialize>(val: &T) -> Result<String, String> {
    serde_json::to_string_pretty(val).map_err(|err| format!("Failed to serialize JSON: {err}"))
}

fn subcommand_usage(name: &str) -> String {
    match name {
        "summary" => "Usage: ua-telemetry summary [TARGET] [FILTERS] [--json]".into(),
        "timeline" => "Usage: ua-telemetry timeline [TARGET] [FILTERS] [--json]".into(),
        "actions" => "Usage: ua-telemetry actions [ACTION_ID] [TARGET] [FILTERS] [--action-id <ID>] [--include-debug] [--json]".into(),
        "usage" => "Usage: ua-telemetry usage [TARGET] [FILTERS] [--group-by <model|provider|agent|agent_type|task|objective|schedule|day>] [--json]".into(),
        "observations" => "Usage: ua-telemetry observations [TARGET] [FILTERS] [--json]".into(),
        "traces" => "Usage: ua-telemetry traces [TARGET] [FILTERS] [--json]".into(),
        "trace" => "Usage: ua-telemetry trace <TRACE_ID> [TARGET] [--team <TEAM>] [--scope <ID>] [--through-sequence <N>] [--limit <N>] [--json]".into(),
        "scope" => "Usage: ua-telemetry scope <create|list|show> [options]".into(),
        "scope create" => "Usage: ua-telemetry scope create --name <NAME> [TARGET] [FILTERS] [--json]".into(),
        "scope list" => "Usage: ua-telemetry scope list [TARGET] [--team <TEAM>] [--json]".into(),
        "scope show" => "Usage: ua-telemetry scope show <SCOPE_ID> [TARGET] [--json]".into(),
        "doctor" => "Usage: ua-telemetry doctor [TARGET] [--full] [--fast|--exact] [--json]".into(),
        "backup" => "Usage: ua-telemetry backup <DEST_PATH> [TARGET] [--json]".into(),
        _ => format!("Usage: ua-telemetry {name} [options]"),
    }
}

async fn cmd_summary<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("summary")));
    }
    reject_unexpected_positionals(&parsed, 0, "summary")?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let req = build_analytics_request(&parsed, &target);
    let report = query_summary(&store, &cli_audience(&parsed), &req)
        .await
        .map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&report)?
    } else {
        format_summary_text(&report)
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_timeline<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("timeline")));
    }
    reject_unexpected_positionals(&parsed, 0, "timeline")?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let req = build_analytics_request(&parsed, &target);
    let report = query_timeline(&store, &cli_audience(&parsed), &req)
        .await
        .map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&report)?
    } else {
        format_timeline_text(&report)
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_actions<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let mut parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("actions")));
    }
    let max_pos = usize::from(parsed.action_id.is_none());
    reject_unexpected_positionals(&parsed, max_pos, "actions")?;
    if parsed.action_id.is_none()
        && let Some(pos) = parsed.positionals.first()
    {
        parsed.action_id = Some(pos.clone());
    }
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let req = build_analytics_request(&parsed, &target);
    let report = query_actions(&store, &cli_audience(&parsed), &req)
        .await
        .map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&report)?
    } else {
        format_actions_text(&report)
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_usage<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("usage")));
    }
    reject_unexpected_positionals(&parsed, 0, "usage")?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let req = build_analytics_request(&parsed, &target);
    let report = query_usage(&store, &cli_audience(&parsed), &req)
        .await
        .map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&report)?
    } else {
        format_usage_text(&report)
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_observations<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("observations")));
    }
    reject_unexpected_positionals(&parsed, 0, "observations")?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let req = build_analytics_request(&parsed, &target);
    let report = query_observations(&store, &cli_audience(&parsed), &req)
        .await
        .map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&report)?
    } else {
        format_observations_text(&report)
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_traces<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("traces")));
    }
    reject_unexpected_positionals(&parsed, 0, "traces")?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let req = build_analytics_request(&parsed, &target);
    let report = query_traces(&store, &cli_audience(&parsed), &req)
        .await
        .map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&report)?
    } else {
        format_traces_text(&report)
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_trace_detail<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("trace")));
    }
    let max_pos = usize::from(parsed.trace_id.is_none());
    reject_unexpected_positionals(&parsed, max_pos, "trace")?;
    let trace_id = parsed
        .trace_id
        .clone()
        .or_else(|| parsed.positionals.first().cloned())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| subcommand_usage("trace"))?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let req = build_analytics_request(&parsed, &target);
    let Some(detail) = query_trace_detail(
        &store,
        &cli_audience(&parsed),
        &trace_id,
        req.team_id,
        req.scope_id,
        req.through_sequence,
        req.limit,
    )
    .await
    .map_err(|e| e.to_string())?
    else {
        return Err(format!("Trace '{trace_id}' was not found."));
    };
    let stdout = if parsed.json {
        to_pretty_json(&detail)?
    } else {
        format_trace_detail_text(&detail)
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_scope<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(subcommand_usage("scope"));
    };
    if matches!(sub, "-h" | "--help" | "help") {
        return Ok(CliOutput::ok(subcommand_usage("scope")));
    }
    let sub_args = &args[1..];
    match sub {
        "create" => cmd_scope_create(sub_args, env_lookup).await,
        "list" => cmd_scope_list(sub_args, env_lookup).await,
        "show" | "get" => cmd_scope_show(sub_args, env_lookup).await,
        other => Err(format!(
            "Unknown scope subcommand '{other}'. Expected: create, list, show."
        )),
    }
}

async fn cmd_scope_create<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("scope create")));
    }
    let max_pos = usize::from(parsed.name.is_none());
    reject_unexpected_positionals(&parsed, max_pos, "scope create")?;
    let name = parsed
        .name
        .clone()
        .or_else(|| parsed.positionals.first().cloned())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            "Scope name is required (`--name <NAME>` or positional name, 1..=160 characters)."
                .to_string()
        })?;
    if name.len() > 160 {
        return Err("Scope name must be at most 160 characters.".to_string());
    }
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    // `scope create` is the only telemetry CLI subcommand that opens read-write.
    let store = TelemetryStore::open_rw(&target.storage)
        .await
        .map_err(|e| e.to_string())?;
    let current_seq = store.current_max_seq().await.map_err(|e| e.to_string())?;
    let through_sequence = match parsed.through_sequence {
        Some(seq) => seq.min(current_seq),
        None => current_seq,
    };
    let team_id = parsed
        .team_id
        .clone()
        .or_else(|| target.default_team_id.clone());

    let mut filters = Map::new();
    let parsed_since = match parsed
        .since
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => {
            let norm = parse_time_bound(raw, false).map_err(|e| e.to_string())?;
            filters.insert("since".into(), Value::String(norm.clone()));
            Some(norm)
        }
        None => None,
    };
    let parsed_until = match parsed
        .until
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => {
            let norm = parse_time_bound(raw, true).map_err(|e| e.to_string())?;
            filters.insert("until".into(), Value::String(norm.clone()));
            Some(norm)
        }
        None => None,
    };
    if let (Some(s), Some(u)) = (&parsed_since, &parsed_until)
        && s > u
    {
        return Err("'since' timestamp must not be later than 'until' timestamp.".to_string());
    }

    for (key, val) in [
        ("task_id", parsed.task_id.as_deref()),
        ("top_level_task_id", parsed.top_level_task_id.as_deref()),
        ("conversation_id", parsed.conversation_id.as_deref()),
        ("agent_id", parsed.agent_id.as_deref()),
        ("named_agent_type", parsed.named_agent_type.as_deref()),
        ("provider", parsed.provider.as_deref()),
        ("model_id", parsed.model_id.as_deref()),
        ("tool_name", parsed.tool_name.as_deref()),
    ] {
        if let Some(v) = val.map(str::trim).filter(|s| !s.is_empty()) {
            filters.insert(key.into(), Value::String(v.to_string()));
        }
    }

    // C97 & C101: Record per-table lower bounds conditioned on the scope's `since` so pruning
    // older rows outside the scope never triggers `retention_aged_out`.
    let lower_bounds =
        capture_scope_lower_bounds(&store, team_id.as_deref(), parsed_since.as_deref())
            .await
            .map_err(|e| e.to_string())?;
    filters.insert(SCOPE_LOWER_BOUNDS_KEY.into(), Value::Object(lower_bounds));

    let scope = TelemetryScope {
        scope_id: format!("scope_{}", uuid::Uuid::new_v4().simple()),
        name,
        description: parsed
            .description
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        created_at: format_utc_iso(Utc::now()),
        created_by: parsed
            .created_by
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| Some("cli_operator".to_string())),
        team_id,
        through_sequence,
        filters: Value::Object(filters),
    };
    let created = store.create_scope(scope).await.map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&created)?
    } else {
        format!(
            "Created frozen analysis scope '{}' ({}) at through_sequence={}.",
            created.name, created.scope_id, created.through_sequence
        )
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_scope_list<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("scope list")));
    }
    reject_unexpected_positionals(&parsed, 0, "scope list")?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let team_id = parsed
        .team_id
        .clone()
        .or_else(|| target.default_team_id.clone());
    let scopes = store
        .list_scopes(team_id)
        .await
        .map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&json!({ "scopes": scopes }))?
    } else if scopes.is_empty() {
        "No saved telemetry scopes found.".to_string()
    } else {
        let mut out = String::from("Saved telemetry scopes:\n");
        for s in &scopes {
            let _ = writeln!(
                out,
                "  {}  name={:?}  through_sequence={}  created_at={}",
                s.scope_id, s.name, s.through_sequence, s.created_at
            );
        }
        out.trim_end().to_string()
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_scope_show<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("scope show")));
    }
    let max_pos = usize::from(parsed.scope_id.is_none());
    reject_unexpected_positionals(&parsed, max_pos, "scope show")?;
    let scope_id = parsed
        .scope_id
        .clone()
        .or_else(|| parsed.positionals.first().cloned())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| subcommand_usage("scope show"))?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let Some(scope) = store
        .get_scope(scope_id.clone())
        .await
        .map_err(|e| e.to_string())?
    else {
        return Err(format!("Telemetry scope '{scope_id}' was not found."));
    };
    let stdout = if parsed.json {
        to_pretty_json(&scope)?
    } else {
        format!(
            "Scope: {} ({})\nTeam: {}\nThrough sequence: {}\nCreated: {} by {}\nFilters: {}",
            scope.name,
            scope.scope_id,
            scope.team_id.as_deref().unwrap_or("all"),
            scope.through_sequence,
            scope.created_at,
            scope.created_by.as_deref().unwrap_or("unknown"),
            scope.filters
        )
    };
    Ok(CliOutput::ok(stdout))
}

async fn cmd_doctor<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("doctor")));
    }
    reject_unexpected_positionals(&parsed, 0, "doctor")?;
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    let options = DoctorOptions {
        full_integrity: parsed.full,
        exact_counts: !parsed.fast,
    };
    let report = run_doctor_with_manifest(
        &store,
        target.manifest.as_ref(),
        None,
        target.state_dir.as_deref(),
        parsed.team_id.as_deref(),
        options,
    )
    .await
    .map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&report)?
    } else {
        format_doctor_text(&report)
    };
    let code = if report.ok { 0 } else { 1 };
    Ok(CliOutput::with_code(stdout, code))
}

async fn cmd_backup<F>(args: &[String], env_lookup: F) -> Result<CliOutput, String>
where
    F: Fn(&str) -> Option<String>,
{
    let parsed = parse_common_args(args)?;
    if parsed.help {
        return Ok(CliOutput::ok(subcommand_usage("backup")));
    }
    reject_unexpected_positionals(&parsed, 1, "backup")?;
    let dest_str = parsed
        .positionals
        .first()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| subcommand_usage("backup"))?;
    let dest = Path::new(&dest_str);
    let target = resolve_target_with_env(&parsed, env_lookup)?;
    let store = open_readonly_target(&target).await?;
    store.online_backup(dest).await.map_err(|e| e.to_string())?;
    let stdout = if parsed.json {
        to_pretty_json(&json!({
            "ok": true,
            "backend": store.backend_name(),
            "destination": dest.display().to_string(),
        }))?
    } else {
        format!(
            "Created verified SQLite telemetry backup at {}.",
            dest.display()
        )
    };
    Ok(CliOutput::ok(stdout))
}

// ---------------------------------------------------------------------------
// Plain-language text formatters for terminal operators
// ---------------------------------------------------------------------------

fn format_summary_text(r: &TelemetrySummaryReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Telemetry Summary (window: {} .. {})",
        r.scope.since.as_deref().unwrap_or("beginning"),
        r.scope.until.as_deref().unwrap_or("now")
    );
    if let Some(ref sid) = r.scope.scope_id {
        let _ = writeln!(
            out,
            "  Scope: {} ({}) through_sequence={} aged_out={}",
            r.scope.scope_name.as_deref().unwrap_or(sid),
            sid,
            r.scope.through_sequence.unwrap_or(0),
            r.scope.retention_aged_out
        );
    }
    let _ = writeln!(
        out,
        "  Turns: {}  Actions: {} (completed={} failed={} denied={} unresolved={} retried={})",
        r.counts.turns,
        r.counts.actions,
        r.counts.completed_actions,
        r.counts.failed_actions,
        r.counts.denied_actions,
        r.counts.unresolved_actions,
        r.counts.retried_actions
    );
    let _ = writeln!(
        out,
        "  Spans: {}  Traces: {}  Tasks: {}  Agents: {}",
        r.counts.spans, r.counts.distinct_traces, r.counts.distinct_tasks, r.counts.distinct_agents
    );
    let _ = writeln!(
        out,
        "  Tokens: total={} (in={} out={} cache_read={} cache_write={} reasoning={}) coverage={:.1}% (observed={} partial={} missing={})",
        r.usage_totals.total_tokens,
        r.usage_totals.input_tokens,
        r.usage_totals.output_tokens,
        r.usage_totals.cache_read_tokens,
        r.usage_totals.cache_write_tokens,
        r.usage_totals.reasoning_tokens,
        r.usage_totals.usage_coverage_pct,
        r.usage_totals.observed_turns,
        r.usage_totals.partial_turns,
        r.usage_totals.missing_turns
    );
    if !r.top_models.is_empty() {
        out.push_str("  Top models:\n");
        for m in r.top_models.iter().take(10) {
            let _ = writeln!(
                out,
                "    - {}: turns={} tokens={} coverage={:.1}% failovers={}",
                m.group_key, m.turn_count, m.total_tokens, m.usage_coverage_pct, m.failover_count
            );
        }
    }
    if !r.top_tools.is_empty() {
        out.push_str("  Top tools:\n");
        for t in r.top_tools.iter().take(10) {
            let _ = writeln!(
                out,
                "    - {}: calls={} ok={} fail={} denied={} unresolved={}",
                t.tool_name, t.calls, t.completed, t.failed, t.denied, t.unresolved
            );
        }
    }
    out.trim_end().to_string()
}

fn format_timeline_text(r: &TimelineReport) -> String {
    if r.items.is_empty() {
        return "No timeline entries found in the selected window.".to_string();
    }
    let mut out = format!("Timeline ({} entries):\n", r.items.len());
    for e in &r.items {
        let _ = writeln!(
            out,
            "  {}  [{:<8}]  {:<12}  {}  {}",
            e.timestamp,
            e.kind,
            e.status.as_deref().unwrap_or("-"),
            e.agent_name
                .as_deref()
                .or(e.agent_id.as_deref())
                .unwrap_or("-"),
            e.title
        );
    }
    out.trim_end().to_string()
}

fn format_actions_text(r: &ActionsReport) -> String {
    if r.actions.is_empty() {
        return "No correlated tool actions found in the selected window.".to_string();
    }
    let mut out = format!("Correlated Actions ({} shown):\n", r.actions.len());
    for a in &r.actions {
        let retry_tag = if a.is_retry { " [retry]" } else { "" };
        let _ = writeln!(
            out,
            "  {}  tool={}  status={}  attempts={}  dur={}ms  err={}{}",
            a.action_id,
            a.tool_name,
            a.final_status,
            a.attempt_count,
            a.duration_ms
                .map(|d| d.to_string())
                .unwrap_or_else(|| "-".into()),
            a.error_kind.as_deref().unwrap_or("-"),
            retry_tag
        );
    }
    out.trim_end().to_string()
}

fn format_usage_text(r: &UsageReport) -> String {
    let mut out = format!(
        "Token Usage (group_by={}, total={} tokens, coverage={:.1}%):\n",
        r.group_by, r.totals.total_tokens, r.totals.usage_coverage_pct
    );
    for g in &r.groups {
        let _ = writeln!(
            out,
            "  {:<32} turns={:<6} total={:<10} in={:<8} out={:<8} cov={:>5.1}% failovers={}",
            g.group_key,
            g.turn_count,
            g.total_tokens,
            g.input_tokens,
            g.output_tokens,
            g.usage_coverage_pct,
            g.failover_count
        );
    }
    out.trim_end().to_string()
}

fn format_observations_text(r: &ObservationsReport) -> String {
    let mut out = String::new();
    if r.observations.is_empty() {
        out.push_str("No diagnostic observations in the selected window.\n");
    } else {
        out.push_str("Observations:\n");
        for o in &r.observations {
            let _ = writeln!(out, "  [{}] {}: {}", o.severity, o.title, o.summary);
        }
    }
    if !r.skill_candidates.is_empty() {
        out.push_str("Skill Candidates:\n");
        for c in &r.skill_candidates {
            let _ = writeln!(
                out,
                "  - {} (occurrences={}, tasks={})",
                c.tool_sequence.join(" -> "),
                c.occurrences,
                c.distinct_tasks
            );
        }
    }
    out.trim_end().to_string()
}

fn format_traces_text(r: &TraceListReport) -> String {
    if r.traces.is_empty() {
        return "No local OTLP traces found in the selected window.".to_string();
    }
    let mut out = format!("Local Traces ({} shown):\n", r.traces.len());
    for t in &r.traces {
        let _ = writeln!(
            out,
            "  {}  root={:?}  spans={}  dur={}ms  errors={}",
            t.trace_id, t.root_span_name, t.span_count, t.duration_ms, t.error_spans
        );
    }
    out.trim_end().to_string()
}

fn format_trace_detail_text(r: &TraceDetailReport) -> String {
    // C106: `r.spans` is already cycle-safe depth-first ordered with precomputed `depth` by
    // `analytics::order_spans_depth_first`, so never recurse on parent pointers here.
    let error_spans = r.spans.iter().filter(|s| s.status_code == 2).count();
    let span_summary = if r.truncated {
        format!(
            "showing {} of {} spans, truncated",
            r.returned_span_count, r.span_count
        )
    } else {
        format!("spans={}", r.span_count)
    };
    let mut out = format!(
        "Trace {} ({} duration={}ms errors={}):\n",
        r.trace_id, span_summary, r.total_duration_ms, error_spans
    );
    for s in &r.spans {
        let indent = "  ".repeat(s.depth.min(32) + 1);
        let _ = writeln!(
            out,
            "{}{} [{}] {}ms status={}",
            indent, s.name, s.span_id, s.duration_ms, s.status_code
        );
    }
    out.trim_end().to_string()
}

fn format_doctor_text(r: &DoctorReport) -> String {
    let mut out = format!(
        "Telemetry Doctor: {} (backend={})\n",
        if r.ok { "OK" } else { "FAILED" },
        r.backend
    );
    let est = if r.counts.estimated {
        " (estimated)"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "  Row counts{est}: activity_events={} turns={} actions={} spans={} scopes={} current_seq={}",
        r.counts.activity_events,
        r.counts.telemetry_turns,
        r.counts.telemetry_actions,
        r.counts.telemetry_spans,
        r.counts.telemetry_scopes,
        r.counts.current_seq
    );
    for c in &r.checks {
        let _ = writeln!(out, "  [{}] {}: {}", c.status, c.name, c.message);
    }
    if !r.warnings.is_empty() {
        out.push_str("  Warnings:\n");
        for w in &r.warnings {
            let _ = writeln!(out, "    - {w}");
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        ActionPhase, TelemetryActionEvent, TelemetrySpan, TelemetryTurnRecord, UsageStatus,
        VisibilityScope,
    };
    use crate::storage::sqlite::SqliteStore;
    use chrono::Duration as ChronoDuration;
    use tempfile::TempDir;

    fn mk_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[tokio::test]
    async fn cli_refuses_secret_flags_and_nul_bytes() {
        let err = run_operator_cli_with_env(
            "summary",
            &mk_args(&["--postgres-dsn", "postgres://user:pass@localhost/db"]),
            |_| None,
        )
        .await
        .unwrap_err();
        assert!(err.contains("Refusing secret flag"));

        let err_tok =
            run_operator_cli_with_env("summary", &mk_args(&["--admin-token=secret"]), |_| None)
                .await
                .unwrap_err();
        assert!(err_tok.contains("Refusing secret flag"));

        let err_nul = run_operator_cli_with_env(
            "summary",
            &mk_args(&["--db", "/tmp/a.db", "--task-id", "t\0bad"]),
            |_| None,
        )
        .await
        .unwrap_err();
        assert!(err_nul.contains("NUL"));
    }

    #[tokio::test]
    async fn cli_readonly_commands_refuse_unupgraded_0_9_db_without_mutating_it() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("legacy_0_9.db");
        {
            let conn = rusqlite::Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE activity_events (
                    activity_event_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );",
            )
            .unwrap();
        }
        let err = run_operator_cli_with_env(
            "summary",
            &mk_args(&["--db", db_path.to_str().unwrap(), "--json"]),
            |_| None,
        )
        .await
        .unwrap_err();
        assert!(
            err.to_ascii_lowercase().contains("upgrade")
                || err.to_ascii_lowercase().contains("schema")
                || err.to_ascii_lowercase().contains("column")
                || err.to_ascii_lowercase().contains("table"),
            "unexpected error on unupgraded DB: {err}"
        );
        // Confirm read-only open did NOT create telemetry_turns or mutate the legacy DB!
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='telemetry_turns'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            count, 0,
            "read-only CLI must never create tables or migrate"
        );
    }

    #[tokio::test]
    async fn cli_end_to_end_queries_scopes_doctor_and_backup() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("telemetry.db");
        let store = TelemetryStore::Sqlite(SqliteStore::open_rw(&db_path).await.unwrap());
        let now = Utc::now();
        let ts1 = format_utc_iso(now - ChronoDuration::minutes(10));
        let ts2 = format_utc_iso(now - ChronoDuration::minutes(9));
        let ts3 = format_utc_iso(now - ChronoDuration::minutes(8));

        let mut turn1 = TelemetryTurnRecord {
            turn_id: "cli_turn_1".into(),
            ingest_seq: None,
            created_at: ts1.clone(),
            team_id: Some("team_cli".into()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: Some("conv_1".into()),
            top_level_task_id: Some("root_1".into()),
            task_id: Some("task_1".into()),
            parent_task_id: None,
            objective_id: Some("obj_1".into()),
            schedule_id: Some("sched_1".into()),
            agent_id: Some("worker_1".into()),
            agent_name: Some("Worker-1".into()),
            named_agent_type: Some("Researcher".into()),
            provider: Some("anthropic".into()),
            model_id: Some("claude-sonnet-4".into()),
            usage_status: UsageStatus::Observed,
            input_tokens: Some(120),
            output_tokens: Some(80),
            total_tokens: Some(200),
            cache_read_tokens: Some(40),
            cache_write_tokens: None,
            reasoning_tokens: None,
            latency_ms: Some(350),
            first_token_ms: Some(90),
            cycle_count: Some(1),
            tool_call_count: Some(1),
            failover_occurred: false,
            failover_from_model: None,
            failover_to_model: None,
            failover_reason: None,
            outcome: Some("completed".into()),
            error_kind: None,
            trace_id: Some("trace_cli_1".into()),
            span_id: Some("span_cli_1".into()),
            metadata: json!({}),
        };
        turn1.normalize_and_validate(512).unwrap();
        store
            .upsert_turns(vec![turn1.into_checked(512).unwrap()])
            .await
            .unwrap();

        let mk_act = |action_id: &str, phase: ActionPhase, ts: &str| {
            TelemetryActionEvent {
                action_event_id: String::new(),
                ingest_seq: None,
                action_id: action_id.into(),
                attempt_number: 1,
                created_at: ts.into(),
                team_id: Some("team_cli".into()),
                agent_id: Some("worker_1".into()),
                agent_name: Some("Worker-1".into()),
                named_agent_type: Some("Researcher".into()),
                task_id: Some("task_1".into()),
                top_level_task_id: Some("root_1".into()),
                parent_task_id: None,
                objective_id: Some("obj_1".into()),
                conversation_id: Some("conv_1".into()),
                owner_canonical_user_id: Some("alice".into()),
                visibility_scope: VisibilityScope::Person,
                trace_id: Some("trace_cli_1".into()),
                span_id: Some("span_cli_1".into()),
                tool_name: "web_search".into(),
                catalog_tool_id: Some("fn:web_search".into()),
                operation_name: Some("search".into()),
                phase,
                status: Some(phase.as_str().into()),
                duration_ms: (phase == ActionPhase::Completed).then_some(140),
                error_kind: None,
                denial_reason: None,
                raw_tool_use_id: None,
                input_fingerprint: Some("fp_1".into()),
                redacted_input_preview: Some("{\"q\":\"rust\"}".into()),
                redacted_output_preview: None,
                debug_input_preview: None,
                debug_output_preview: None,
                input_bytes: Some(12),
                output_bytes: Some(24),
                redaction_applied: false,
                metadata: json!({}),
            }
            .into_checked(512, false, 4096)
            .unwrap()
        };
        store
            .upsert_actions(vec![
                mk_act("act_cli_1", ActionPhase::Started, &ts1),
                mk_act("act_cli_1", ActionPhase::Completed, &ts2),
            ])
            .await
            .unwrap();

        store
            .upsert_spans(vec![
                TelemetrySpan {
                    span_row_id: String::new(),
                    ingest_seq: None,
                    trace_id: "trace_cli_1".into(),
                    span_id: "span_cli_1".into(),
                    parent_span_id: None,
                    service_name: Some("ua".into()),
                    scope_name: Some("ua.test".into()),
                    name: "agent.turn".into(),
                    kind: 1,
                    start_time_unix_nano: 1_000_000_000,
                    end_time_unix_nano: 1_350_000_000,
                    duration_ms: 350,
                    status_code: 1,
                    status_message: None,
                    created_at: ts1.clone(),
                    team_id: Some("team_cli".into()),
                    owner_canonical_user_id: Some("alice".into()),
                    visibility_scope: VisibilityScope::Person,
                    top_level_task_id: Some("root_1".into()),
                    task_id: Some("task_1".into()),
                    agent_id: Some("worker_1".into()),
                    attributes: json!({"gen_ai.system": "anthropic"}),
                    events: vec![],
                    resource: json!({"service.name": "ua"}),
                }
                .into_checked()
                .unwrap(),
            ])
            .await
            .unwrap();

        let db = db_path.to_str().unwrap();

        // 1. Create frozen scope via CLI
        let scope_out = run_operator_cli_with_env(
            "scope",
            &mk_args(&[
                "create", "--db", db, "--team", "team_cli", "--name", "snap-1", "--json",
            ]),
            |_| None,
        )
        .await
        .unwrap()
        .unwrap();
        let scope_json: Value = serde_json::from_str(&scope_out.stdout).unwrap();
        let scope_id = scope_json["scope_id"].as_str().unwrap().to_string();
        assert!(scope_json["through_sequence"].as_i64().unwrap() >= 4);

        // Insert a post-freeze turn that must NOT appear when querying the frozen scope!
        let mut post_turn = TelemetryTurnRecord {
            turn_id: "cli_turn_post_freeze".into(),
            ingest_seq: None,
            created_at: ts3,
            team_id: Some("team_cli".into()),
            owner_canonical_user_id: Some("alice".into()),
            visibility_scope: VisibilityScope::Person,
            conversation_id: None,
            top_level_task_id: Some("root_2".into()),
            task_id: Some("task_2".into()),
            parent_task_id: None,
            objective_id: Some("obj_2".into()),
            schedule_id: Some("sched_2".into()),
            agent_id: Some("worker_1".into()),
            agent_name: Some("Worker-1".into()),
            named_agent_type: Some("Researcher".into()),
            provider: Some("openai".into()),
            model_id: Some("gpt-5".into()),
            usage_status: UsageStatus::Observed,
            input_tokens: Some(500),
            output_tokens: Some(500),
            total_tokens: Some(1000),
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
            latency_ms: Some(400),
            first_token_ms: Some(50),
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
        };
        post_turn.normalize_and_validate(512).unwrap();
        store
            .upsert_turns(vec![post_turn.into_checked(512).unwrap()])
            .await
            .unwrap();

        // 2. Frozen scope summary sees ONLY the 1 pre-freeze turn (200 tokens), NOT the post-freeze turn!
        let frozen_sum = run_operator_cli_with_env(
            "summary",
            &mk_args(&[
                "--db", db, "--team", "team_cli", "--scope", &scope_id, "--json",
            ]),
            |_| None,
        )
        .await
        .unwrap()
        .unwrap();
        let frozen_json: Value = serde_json::from_str(&frozen_sum.stdout).unwrap();
        assert_eq!(frozen_json["counts"]["turns"], json!(1));
        assert_eq!(frozen_json["usage_totals"]["total_tokens"], json!(200));

        // 3. Live usage grouped by provider / objective / schedule
        for gb in ["provider", "objective", "schedule"] {
            let u = run_operator_cli_with_env(
                "usage",
                &mk_args(&["--db", db, "--team", "team_cli", "--group-by", gb, "--json"]),
                |_| None,
            )
            .await
            .unwrap()
            .unwrap();
            let u_json: Value = serde_json::from_str(&u.stdout).unwrap();
            assert_eq!(u_json["group_by"], json!(gb));
            assert_eq!(u_json["totals"]["turn_count"], json!(2));
            assert_eq!(u_json["groups"].as_array().unwrap().len(), 2);
        }

        // 4. Single-action lookup via --action-id
        let act_out = run_operator_cli_with_env(
            "actions",
            &mk_args(&[
                "--db",
                db,
                "--team",
                "team_cli",
                "--action-id",
                "act_cli_1",
                "--json",
            ]),
            |_| None,
        )
        .await
        .unwrap()
        .unwrap();
        let act_json: Value = serde_json::from_str(&act_out.stdout).unwrap();
        assert_eq!(act_json["actions"].as_array().unwrap().len(), 1);
        assert_eq!(act_json["actions"][0]["final_status"], json!("completed"));

        // 5. Trace detail + scope list/show + timeline + observations
        let tr_out = run_operator_cli_with_env(
            "trace",
            &mk_args(&["trace_cli_1", "--db", db, "--team", "team_cli", "--json"]),
            |_| None,
        )
        .await
        .unwrap()
        .unwrap();
        let tr_json: Value = serde_json::from_str(&tr_out.stdout).unwrap();
        assert_eq!(tr_json["span_count"], json!(1));

        let list_out = run_operator_cli_with_env(
            "scope",
            &mk_args(&["list", "--db", db, "--team", "team_cli", "--json"]),
            |_| None,
        )
        .await
        .unwrap()
        .unwrap();
        assert!(list_out.stdout.contains(&scope_id));

        let show_out = run_operator_cli_with_env(
            "scope",
            &mk_args(&["show", &scope_id, "--db", db, "--json"]),
            |_| None,
        )
        .await
        .unwrap()
        .unwrap();
        assert!(show_out.stdout.contains("snap-1"));

        // 6. Doctor (--full uses full integrity_check; default uses quick_check)
        let doc_full = run_operator_cli_with_env(
            "doctor",
            &mk_args(&["--db", db, "--full", "--json"]),
            |_| None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(doc_full.exit_code, 0);
        let doc_json: Value = serde_json::from_str(&doc_full.stdout).unwrap();
        assert_eq!(doc_json["ok"], json!(true));
        assert_eq!(
            doc_json["sqlite"]["integrity_check_kind"],
            json!("integrity_check")
        );

        // 7. Online SQLite backup from read-only CLI open
        let backup_path = tmp.path().join("snapshot.db");
        let bak_out = run_operator_cli_with_env(
            "backup",
            &mk_args(&[backup_path.to_str().unwrap(), "--db", db, "--json"]),
            |_| None,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(bak_out.exit_code, 0);
        let snap_store = SqliteStore::open_readonly(&backup_path).await.unwrap();
        assert!(snap_store.diagnostics(true).await.unwrap().integrity_ok);
        assert_eq!(
            snap_store.table_row_counts().await.unwrap().telemetry_turns,
            2
        );
    }

    #[test]
    fn c106_format_trace_detail_text_handles_cycles_without_overflow() {
        use crate::analytics::ProjectedSpan;
        let mk_span = |id: &str, parent: Option<&str>, depth: usize| ProjectedSpan {
            span_row_id: format!("tr_cyc:{id}"),
            trace_id: "tr_cyc".into(),
            span_id: id.into(),
            parent_span_id: parent.map(ToString::to_string),
            service_name: Some("ua".into()),
            scope_name: None,
            name: format!("span_{id}"),
            kind: 1,
            start_time_unix_nano: 100,
            end_time_unix_nano: 200,
            duration_ms: 10,
            status_code: 1,
            status_message: None,
            created_at: "2026-04-22T12:00:00Z".into(),
            team_id: Some("team_cli".into()),
            visibility_scope: VisibilityScope::Team,
            owner_canonical_user_id: None,
            top_level_task_id: None,
            task_id: None,
            agent_id: None,
            depth,
            attributes: json!({}),
            events: vec![],
            resource: json!({}),
        };
        let detail = TraceDetailReport {
            trace_id: "tr_cyc".into(),
            span_count: 3,
            returned_span_count: 3,
            truncated: false,
            total_duration_ms: 30,
            spans: vec![
                mk_span("a", Some("b"), 0),
                mk_span("b", Some("a"), 1),
                mk_span("self_ref", Some("self_ref"), 0),
            ],
        };
        let rendered = format_trace_detail_text(&detail);
        assert!(rendered.contains("span_a [a]"));
        assert!(rendered.contains("span_b [b]"));
        assert!(rendered.contains("span_self_ref [self_ref]"));

        // C123: truncated trace text clearly reports "showing N of M spans".
        let mut trunc_detail = detail.clone();
        trunc_detail.span_count = 400;
        trunc_detail.returned_span_count = 3;
        trunc_detail.truncated = true;
        let trunc_rendered = format_trace_detail_text(&trunc_detail);
        assert!(trunc_rendered.contains("showing 3 of 400 spans, truncated"));
        assert!(subcommand_usage("trace").contains("[--limit <N>]"));
    }

    #[tokio::test]
    async fn c108_cli_handles_help_and_rejects_short_flags_and_extra_positionals() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("telemetry.db");
        let _store = SqliteStore::open_rw(&db_path).await.unwrap();
        let db = db_path.to_str().unwrap();

        // `backup -h` prints usage and MUST NOT create a file named `-h`!
        let bak_help = run_operator_cli_with_env("backup", &mk_args(&["-h", "--db", db]), |_| None)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(bak_help.exit_code, 0);
        assert!(bak_help.stdout.contains("Usage: ua-telemetry backup"));
        assert!(!Path::new("-h").exists());

        // `summary -h` prints usage instead of running summary
        let sum_help =
            run_operator_cli_with_env("summary", &mk_args(&["-h", "--db", db]), |_| None)
                .await
                .unwrap()
                .unwrap();
        assert_eq!(sum_help.exit_code, 0);
        assert!(sum_help.stdout.contains("Usage: ua-telemetry summary"));

        // Unknown short flag `-x` is rejected
        let bad_short =
            run_operator_cli_with_env("summary", &mk_args(&["-x", "--db", db]), |_| None)
                .await
                .unwrap_err();
        assert!(bad_short.contains("Unknown option: -x"));

        // `doctor full` (missing `--`) fails instead of silently running quick_check
        let bad_pos =
            run_operator_cli_with_env("doctor", &mk_args(&["full", "--db", db]), |_| None)
                .await
                .unwrap_err();
        assert!(bad_pos.contains("Unexpected positional"));

        // Extra positional on `trace` and `scope list` rejected
        assert!(
            run_operator_cli_with_env("trace", &mk_args(&["tr1", "extra", "--db", db]), |_| None,)
                .await
                .is_err()
        );
        assert!(
            run_operator_cli_with_env("scope", &mk_args(&["list", "extra", "--db", db]), |_| None,)
                .await
                .is_err()
        );
    }
}

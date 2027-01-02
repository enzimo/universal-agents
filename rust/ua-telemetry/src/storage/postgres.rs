//! PostgreSQL telemetry store backed by `tokio-postgres`, `deadpool-postgres`, and pure-Rust
//! `rustls` (`ring` provider, zero OpenSSL/system-libpq runtime dependency).
//!
//! Key invariants:
//! - Libpq URL (`postgres://`, `postgresql://`) and keyword/value DSNs are parsed with strict
//!   setting allowlisting; unknown settings are refused naming ONLY the key name (never values or
//!   passwords, C02/C08).
//! - All 6 libpq `sslmode` values (`disable`, `allow`, `prefer`, `require`, `verify-ca`,
//!   `verify-full`), `sslrootcert` (including libpq 16+ `sslrootcert=system` enforcement, C44),
//!   and `options` (`-c search_path=...`, default `statement_timeout=30000`, C46) are supported.
//! - Pool wait/create/recycle timeouts, TCP keepalives, and default `connect_timeout` ensure an
//!   unresponsive database fails cleanly with `StorageError::Unavailable` and
//!   `event=storage_unavailable` instead of hanging (C46).
//! - Schema setup and additive 0.9/0.10 upgrades serialize under
//!   `pg_advisory_xact_lock(hashtextextended('schema_setup:ua_telemetry', 0))`, add missing
//!   `activity_events` columns *before* creating `idx_activity_events_ingest_seq` (C42), and
//!   inspect `pg_attribute` via `to_regclass` so non-`public` `search_path` schemas work.
//! - Every write transaction runs explicitly at `READ COMMITTED` (C48), uses `prepare_cached`,
//!   batches duplicate checks via `= ANY($1)`, and allocates `telemetry_seq` in a single atomic
//!   `UPDATE` right before inserts to minimize lock hold time (C45).
//! - `upsert_spans` shares `decide_span_stamp` and `plan_retroactive_update` with SQLite (C40/C47)
//!   and acquires per-`trace_id` `pg_advisory_xact_lock`s in sorted order.

use crate::models::{
    ActionPhase, Checked, TaskActivityEvent, TelemetryActionEvent, TelemetryScope, TelemetrySpan,
    TelemetryTurnRecord, UsageStatus, VisibilityScope,
};
use crate::storage::{
    ACTIVITY_EVENT_COLUMNS, ActivityCollectorHealth, DelegationChildRow, LeadProgressQuery,
    REQUIRED_TELEMETRY_TABLES, RawActivityRow, RecentEventsFilter, RetentionTable,
    RootDelegationSummary, SqlActionAggregation, SqlDialect, SqlFailoverPair, SqlSpanCounts,
    SqlToolDenialOpRow, SqlToolErrorKindRow, SqlToolOutcomeRow, SqlUsageAggregation,
    SqlUsageGroupRow, StorageError, TableRowCounts, TelemetryQueryFilter,
    TelemetryVisibilityFilter, TraceStamp, TraceStampLookup, UsageGroupBy,
    aggregate_root_delegations, canonical_schema_sql, decide_span_stamp, parse_span_json_fields,
    plan_retroactive_update, reconstruct_activity_event,
};
use deadpool_postgres::{
    Manager, ManagerConfig, Pool, PoolError, RecyclingMethod, Runtime, Timeouts, Transaction,
};
use der::{Decode as _, Encode as _};
use percent_encoding::percent_decode_str;
use rustls::client::WebPkiServerVerifier;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, SubjectPublicKeyInfoDer, UnixTime};
use rustls::{
    CertificateError, ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme,
};
use rustls_pki_types::pem::PemObject as _;
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_postgres::config::{ChannelBinding, SslMode as PgSslMode, TargetSessionAttrs};
use tokio_postgres::types::ToSql;
use tokio_postgres::{Config as PgConfig, IsolationLevel, NoTls, Row, Statement};
use tokio_postgres_rustls::MakeRustlsConnect;

const POSTGRES_MAX_POOL_SIZE: usize = 16;
const POSTGRES_DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;
const POSTGRES_POOL_WAIT_TIMEOUT: Duration = Duration::from_secs(10);
const POSTGRES_POOL_CREATE_TIMEOUT: Duration = Duration::from_secs(15);
const POSTGRES_POOL_RECYCLE_TIMEOUT: Duration = Duration::from_secs(10);
const POSTGRES_KEEPALIVES_IDLE: Duration = Duration::from_secs(30);
const POSTGRES_KEEPALIVES_INTERVAL: Duration = Duration::from_secs(10);
const POSTGRES_KEEPALIVES_RETRIES: u32 = 3;
#[cfg(any(target_os = "linux", target_os = "android"))]
const POSTGRES_TCP_USER_TIMEOUT: Duration = Duration::from_secs(60);
const POSTGRES_DEFAULT_STATEMENT_TIMEOUT_MS: u64 = 30_000;
const POSTGRES_DEFAULT_IDLE_IN_TX_TIMEOUT_MS: u64 = 60_000;
const SCHEMA_SETUP_LOCK_KEY: &str = "schema_setup:ua_telemetry";

const SELECT_EVENT_COLUMNS: &str = "activity_event_id, created_at, sequence, team_id, \
    manager_agent_id, manager_name, top_level_task_id, task_id, parent_task_id, \
    objective_id, objective_title, correlation_id, conversation_id, session_key, \
    agent_id, agent_name, named_agent_type, activity_type, stage, summary, detail, \
    user_visible, trace_id, span_id, details_json, full_event_json";

const SQL_RESERVE_SEQ_BATCH: &str =
    "UPDATE telemetry_seq SET current_seq = current_seq + $1 WHERE id = 1 RETURNING current_seq";
const SQL_EXISTS_EVENTS: &str =
    "SELECT activity_event_id FROM activity_events WHERE activity_event_id = ANY($1)";
const SQL_EXISTS_TURNS: &str = "SELECT turn_id FROM telemetry_turns WHERE turn_id = ANY($1)";
const SQL_EXISTS_ACTIONS: &str =
    "SELECT action_event_id FROM telemetry_actions WHERE action_event_id = ANY($1)";
const SQL_EXISTS_SPANS: &str =
    "SELECT span_row_id FROM telemetry_spans WHERE span_row_id = ANY($1)";
const SQL_TRACE_LOCK: &str = "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))";
const SQL_TRACE_STAMP_SCOPES: &str = "SELECT DISTINCT visibility_scope, owner_canonical_user_id \
    FROM telemetry_spans WHERE trace_id = $1 AND visibility_scope != 'private_unowned' LIMIT 2";
const SQL_TRACE_STAMP_TEAMS: &str = "SELECT DISTINCT team_id \
    FROM telemetry_spans WHERE trace_id = $1 AND visibility_scope != 'private_unowned' \
    AND team_id IS NOT NULL LIMIT 2";
const SQL_TRACE_EARLIEST_WAITING_TEAM: &str = "SELECT team_id FROM telemetry_spans \
    WHERE trace_id = $1 AND visibility_scope = 'private_unowned' AND team_id IS NOT NULL \
    ORDER BY ingest_seq ASC, span_id ASC LIMIT 1";
const SQL_TRACE_RETRO_UPDATE: &str = "UPDATE telemetry_spans \
    SET visibility_scope = $1, owner_canonical_user_id = $2, team_id = COALESCE(team_id, $3) \
    WHERE trace_id = $4 AND visibility_scope = 'private_unowned' \
      AND ($3::TEXT IS NULL OR team_id IS NULL OR team_id = $3)";
const SQL_TRACE_BACKFILL_TEAM: &str = "UPDATE telemetry_spans SET team_id = $1 \
    WHERE trace_id = $2 AND visibility_scope != 'private_unowned' AND team_id IS NULL";

const SQL_INSERT_EVENT: &str = "INSERT INTO activity_events (
    activity_event_id, created_at, sequence, team_id, manager_agent_id,
    manager_name, top_level_task_id, task_id, parent_task_id, objective_id,
    objective_title, correlation_id, conversation_id, session_key, agent_id,
    agent_name, named_agent_type, activity_type, stage, summary, detail,
    user_visible, trace_id, span_id, details_json, full_event_json, ingest_seq
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15,
    $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27
) ON CONFLICT (activity_event_id) DO NOTHING";

const SQL_INSERT_TURN: &str = "INSERT INTO telemetry_turns (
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
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15,
    $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27, $28,
    $29, $30, $31, $32, $33, $34, $35, $36, $37
) ON CONFLICT (turn_id) DO NOTHING";

const SQL_INSERT_ACTION: &str = "INSERT INTO telemetry_actions (
    action_event_id, action_id, raw_tool_use_id, input_fingerprint,
    ingest_seq, created_at, team_id, owner_canonical_user_id,
    visibility_scope, conversation_id, top_level_task_id, task_id,
    parent_task_id, objective_id, agent_id, agent_name, named_agent_type,
    tool_name, catalog_tool_id, operation_name, phase, status, duration_ms,
    error_kind, denial_reason, attempt_number, redacted_input_preview,
    redacted_output_preview, debug_input_preview, debug_output_preview,
    input_bytes, output_bytes, redaction_applied, trace_id, span_id,
    metadata_json
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15,
    $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27, $28,
    $29, $30, $31, $32, $33, $34, $35, $36
) ON CONFLICT (action_event_id) DO NOTHING";

const SQL_INSERT_SPAN: &str = "INSERT INTO telemetry_spans (
    span_row_id, ingest_seq, trace_id, span_id, parent_span_id,
    service_name, scope_name, name, kind, start_time_unix_nano,
    end_time_unix_nano, duration_ms, status_code, status_message,
    created_at, team_id, owner_canonical_user_id, visibility_scope,
    top_level_task_id, task_id, agent_id, attributes_json, events_json,
    resource_json
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14,
    $15, $16, $17, $18, $19, $20, $21, $22, $23, $24
) ON CONFLICT (span_row_id) DO NOTHING";

/// Libpq SSL mode parsed from the PostgreSQL DSN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostgresSslMode {
    Disable,
    Allow,
    Prefer,
    Require,
    VerifyCa,
    VerifyFull,
}

impl PostgresSslMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Disable => "disable",
            Self::Allow => "allow",
            Self::Prefer => "prefer",
            Self::Require => "require",
            Self::VerifyCa => "verify-ca",
            Self::VerifyFull => "verify-full",
        }
    }

    fn parse(raw: &str) -> Result<Self, StorageError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "disable" => Ok(Self::Disable),
            "allow" => Ok(Self::Allow),
            "prefer" => Ok(Self::Prefer),
            "require" => Ok(Self::Require),
            "verify-ca" => Ok(Self::VerifyCa),
            "verify-full" => Ok(Self::VerifyFull),
            // C76(b): Never echo the supplied sslmode value in error messages.
            _ => Err(StorageError::InvalidArgument(
                "Unsupported PostgreSQL sslmode. Expected one of: disable, allow, prefer, require, verify-ca, verify-full.".into(),
            )),
        }
    }
}

/// Parsed, validated PostgreSQL connection configuration ready for pool construction.
#[derive(Debug, Clone)]
pub struct ParsedPostgresDsn {
    pub pg_config: PgConfig,
    pub host_display: String,
    pub port: u16,
    pub dbname_display: String,
    pub ssl_mode: PostgresSslMode,
    pub ssl_root_cert: Option<String>,
    pub options: Option<String>,
    pub connect_timeout_secs: u64,
}

impl ParsedPostgresDsn {
    /// Return a log-safe redacted target string (never contains username or password).
    pub fn redacted_target(&self) -> String {
        format!(
            "postgres://{}:{}/{}?sslmode={}",
            self.host_display,
            self.port,
            self.dbname_display,
            self.ssl_mode.as_str()
        )
    }
}

/// Parse a PostgreSQL libpq URL (`postgres://...`, `postgresql://...`) or keyword/value DSN.
///
/// Refuses unknown settings with an error naming ONLY the setting key (never values or passwords).
/// Enforces libpq 16+ `sslrootcert=system` semantics (defaults `sslmode` to `verify-full` and
/// refuses weaker modes, C44), applies default `connect_timeout` / keepalives / `statement_timeout`
/// (C46).
pub fn parse_postgres_dsn(raw_dsn: &str) -> Result<ParsedPostgresDsn, StorageError> {
    let trimmed = raw_dsn.trim();
    if trimmed.is_empty() {
        return Err(StorageError::InvalidArgument(
            "PostgreSQL DSN must not be empty.".into(),
        ));
    }

    let mut params: HashMap<String, String> = HashMap::new();
    if let Some(rest) = trimmed
        .strip_prefix("postgresql://")
        .or_else(|| trimmed.strip_prefix("postgres://"))
    {
        parse_uri_into_params(rest, &mut params)?;
    } else if trimmed
        .split_once('=')
        .map_or(trimmed, |(before_eq, _)| before_eq)
        .contains("://")
    {
        // C68 / C76(c): Refuse unsupported URI schemes (checked only before the first '=' so a
        // valid keyword-form password containing '://' is still parsed normally).
        return Err(StorageError::InvalidArgument(
            "Unsupported PostgreSQL DSN URI scheme; expected 'postgres://' or 'postgresql://'."
                .into(),
        ));
    } else {
        parse_keyword_dsn_into_params(trimmed, &mut params)?;
    }

    let mut cfg = PgConfig::new();
    let mut host_display = String::from("localhost");
    let mut has_host = false;
    let mut port: u16 = 5432;
    let mut dbname_display = String::new();
    let mut ssl_mode = PostgresSslMode::Prefer;
    let mut ssl_mode_explicit = false;
    let mut ssl_root_cert: Option<String> = None;
    let mut options: Option<String> = None;
    let mut connect_timeout_secs: u64 = POSTGRES_DEFAULT_CONNECT_TIMEOUT_SECS;
    let mut app_name_set = false;

    let mut keys: Vec<String> = params.keys().cloned().collect();
    keys.sort();

    for key in keys {
        let value = params.remove(&key).unwrap_or_default();
        match key.as_str() {
            "host" => {
                if !value.is_empty() {
                    cfg.host(&value);
                    host_display = value;
                    has_host = true;
                }
            }
            "hostaddr" => {
                let ip: std::net::IpAddr = value.parse().map_err(|_| {
                    StorageError::InvalidArgument(
                        "PostgreSQL DSN 'hostaddr' must be a valid IPv4 or IPv6 address.".into(),
                    )
                })?;
                cfg.hostaddr(ip);
                if !has_host {
                    host_display = ip.to_string();
                    has_host = true;
                }
            }
            "port" => {
                let parsed_port: u16 = value.parse().map_err(|_| {
                    StorageError::InvalidArgument(
                        "PostgreSQL DSN 'port' must be an integer between 1 and 65535.".into(),
                    )
                })?;
                if parsed_port == 0 {
                    return Err(StorageError::InvalidArgument(
                        "PostgreSQL DSN 'port' must be between 1 and 65535.".into(),
                    ));
                }
                cfg.port(parsed_port);
                port = parsed_port;
            }
            "user" => {
                if !value.is_empty() {
                    cfg.user(&value);
                }
            }
            "password" => {
                cfg.password(&value);
            }
            "dbname" => {
                if !value.is_empty() {
                    cfg.dbname(&value);
                    dbname_display = value;
                }
            }
            "sslmode" => {
                ssl_mode = PostgresSslMode::parse(&value)?;
                ssl_mode_explicit = true;
            }
            "sslrootcert" => {
                let cert = value.trim().to_string();
                if !cert.is_empty() {
                    ssl_root_cert = Some(cert);
                }
            }
            "options" => {
                if !value.is_empty() {
                    options = Some(value);
                }
            }
            "connect_timeout" => {
                let secs: u64 = value.parse().map_err(|_| {
                    StorageError::InvalidArgument(
                        "PostgreSQL DSN 'connect_timeout' must be a non-negative integer (seconds)."
                            .into(),
                    )
                })?;
                if secs > 0 {
                    connect_timeout_secs = secs;
                }
            }
            "application_name" => {
                if !value.is_empty() {
                    cfg.application_name(&value);
                    app_name_set = true;
                }
            }
            "channel_binding" => match value.trim().to_ascii_lowercase().as_str() {
                "disable" => {
                    cfg.channel_binding(ChannelBinding::Disable);
                }
                "prefer" => {
                    cfg.channel_binding(ChannelBinding::Prefer);
                }
                "require" => {
                    cfg.channel_binding(ChannelBinding::Require);
                }
                _ => {
                    return Err(StorageError::InvalidArgument(
                        "Unsupported PostgreSQL channel_binding. Expected disable, prefer, or require.".into(),
                    ));
                }
            },
            "target_session_attrs" => match value.trim().to_ascii_lowercase().as_str() {
                "any" => {
                    cfg.target_session_attrs(TargetSessionAttrs::Any);
                }
                "read-write" => {
                    cfg.target_session_attrs(TargetSessionAttrs::ReadWrite);
                }
                _ => {
                    return Err(StorageError::InvalidArgument(
                        "Unsupported PostgreSQL target_session_attrs. Expected any or read-write."
                            .into(),
                    ));
                }
            },
            unknown => {
                // C02/C08/C68/C76/C83(2): Name ONLY a known libpq setting; use a full sentence otherwise.
                if let Some(known) = known_libpq_setting_name(unknown) {
                    return Err(StorageError::InvalidArgument(format!(
                        "Unsupported PostgreSQL DSN setting '{known}'. Supported settings: host, hostaddr, port, user, password, dbname, sslmode, sslrootcert, options, connect_timeout, application_name, channel_binding, target_session_attrs."
                    )));
                }
                return Err(StorageError::InvalidArgument(
                    "The PostgreSQL connection string has a setting this collector does not support (name not shown). Supported settings: host, hostaddr, port, user, password, dbname, sslmode, sslrootcert, options, connect_timeout, application_name, channel_binding, target_session_attrs.".into(),
                ));
            }
        }
    }

    // C44: Follow libpq 16+ rules for sslrootcert=system: default sslmode to verify-full and
    // refuse weaker modes (disable, allow, prefer, require) instead of leaving certs unchecked.
    if ssl_root_cert
        .as_deref()
        .is_some_and(|v| v.eq_ignore_ascii_case("system"))
    {
        if !ssl_mode_explicit {
            ssl_mode = PostgresSslMode::VerifyFull;
        } else if !matches!(
            ssl_mode,
            PostgresSslMode::VerifyFull | PostgresSslMode::VerifyCa
        ) {
            return Err(StorageError::InvalidArgument(format!(
                "PostgreSQL sslrootcert=system requires sslmode=verify-full or verify-ca (got sslmode={}).",
                ssl_mode.as_str()
            )));
        }
    }

    if !has_host {
        cfg.host("localhost");
    }
    if !app_name_set {
        cfg.application_name("ua-telemetry");
    }

    // C46/C51: Always bound TCP connect, dead-peer keepalive detection, and server-side statement
    // and idle-in-transaction timeouts so an abandoned writer releases telemetry_seq promptly.
    cfg.connect_timeout(Duration::from_secs(connect_timeout_secs));
    cfg.keepalives(true);
    cfg.keepalives_idle(POSTGRES_KEEPALIVES_IDLE);
    cfg.keepalives_interval(POSTGRES_KEEPALIVES_INTERVAL);
    cfg.keepalives_retries(POSTGRES_KEEPALIVES_RETRIES);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    cfg.tcp_user_timeout(POSTGRES_TCP_USER_TIMEOUT);

    let mut effective_options = options.unwrap_or_default();
    let lower_opts = effective_options.to_ascii_lowercase();
    if !lower_opts.contains("statement_timeout") {
        if !effective_options.is_empty() {
            effective_options.push(' ');
        }
        effective_options.push_str(&format!(
            "-c statement_timeout={POSTGRES_DEFAULT_STATEMENT_TIMEOUT_MS}"
        ));
    }
    if !lower_opts.contains("idle_in_transaction_session_timeout") {
        if !effective_options.is_empty() {
            effective_options.push(' ');
        }
        effective_options.push_str(&format!(
            "-c idle_in_transaction_session_timeout={POSTGRES_DEFAULT_IDLE_IN_TX_TIMEOUT_MS}"
        ));
    }
    cfg.options(&effective_options);

    cfg.ssl_mode(match ssl_mode {
        PostgresSslMode::Disable => PgSslMode::Disable,
        PostgresSslMode::Allow | PostgresSslMode::Prefer => PgSslMode::Prefer,
        PostgresSslMode::Require | PostgresSslMode::VerifyCa | PostgresSslMode::VerifyFull => {
            PgSslMode::Require
        }
    });

    Ok(ParsedPostgresDsn {
        pg_config: cfg,
        host_display,
        port,
        dbname_display,
        ssl_mode,
        ssl_root_cert,
        options: Some(effective_options),
        connect_timeout_secs,
    })
}

fn decode_uri_component(raw: &str, field: &str) -> Result<String, StorageError> {
    percent_decode_str(raw)
        .decode_utf8()
        .map(|s| s.into_owned())
        .map_err(|_| {
            StorageError::InvalidArgument(format!(
                "PostgreSQL DSN contains invalid UTF-8 percent-encoding in '{field}'."
            ))
        })
}

fn parse_uri_into_params(
    rest: &str,
    params: &mut HashMap<String, String>,
) -> Result<(), StorageError> {
    let (before_query, query) = match rest.split_once('?') {
        Some((a, b)) => (a, Some(b)),
        None => (rest, None),
    };
    let (authority, path) = match before_query.split_once('/') {
        Some((a, p)) => (a, Some(p)),
        None => (before_query, None),
    };

    if let Some(db_raw) = path
        && !db_raw.is_empty()
    {
        params.insert(
            "dbname".to_string(),
            decode_uri_component(db_raw, "dbname")?,
        );
    }

    let host_port = if let Some((userinfo, hp)) = authority.rsplit_once('@') {
        if let Some((u, p)) = userinfo.split_once(':') {
            if !u.is_empty() {
                params.insert("user".to_string(), decode_uri_component(u, "user")?);
            }
            params.insert("password".to_string(), decode_uri_component(p, "password")?);
        } else if !userinfo.is_empty() {
            params.insert("user".to_string(), decode_uri_component(userinfo, "user")?);
        }
        hp
    } else {
        authority
    };

    if !host_port.is_empty() {
        if host_port.contains(',') {
            return Err(StorageError::InvalidArgument(
                "Multi-host PostgreSQL DSNs are not supported; specify a single host.".into(),
            ));
        }
        if let Some(after_open) = host_port.strip_prefix('[') {
            let Some((ipv6_host, tail)) = after_open.split_once(']') else {
                return Err(StorageError::InvalidArgument(
                    "PostgreSQL DSN contains an unterminated IPv6 bracket in host.".into(),
                ));
            };
            params.insert("host".to_string(), ipv6_host.to_string());
            if let Some(port_raw) = tail.strip_prefix(':') {
                if !port_raw.is_empty() {
                    params.insert("port".to_string(), port_raw.to_string());
                }
            } else if !tail.is_empty() {
                return Err(StorageError::InvalidArgument(
                    "PostgreSQL DSN has unexpected characters after IPv6 host.".into(),
                ));
            }
        } else if let Some((h, p)) = host_port.rsplit_once(':') {
            if !h.is_empty() {
                params.insert("host".to_string(), decode_uri_component(h, "host")?);
            }
            if !p.is_empty() {
                params.insert("port".to_string(), p.to_string());
            }
        } else {
            params.insert("host".to_string(), decode_uri_component(host_port, "host")?);
        }
    }

    if let Some(q) = query {
        for pair in q.split('&') {
            if pair.is_empty() {
                continue;
            }
            let Some((k_raw, v_raw)) = pair.split_once('=') else {
                return Err(StorageError::InvalidArgument(
                    "PostgreSQL DSN query parameter must have 'key=value' form.".into(),
                ));
            };
            let k = decode_uri_component(k_raw, "query_key")?
                .trim()
                .to_ascii_lowercase();
            let v = decode_uri_component(v_raw, &k)?;
            if !k.is_empty() {
                params.insert(k, v);
            }
        }
    }
    Ok(())
}

/// C76(a): Only echo a setting name when it is on the fixed list of known libpq parameters
/// (supported or common unsupported ones); never echo arbitrary text from a malformed DSN.
const KNOWN_LIBPQ_SETTING_NAMES: &[&str] = &[
    // Supported by ua-telemetry
    "host",
    "hostaddr",
    "port",
    "dbname",
    "user",
    "password",
    "sslmode",
    "sslrootcert",
    "options",
    "application_name",
    "connect_timeout",
    "keepalives_idle",
    "target_session_attrs",
    // Common unsupported libpq parameters safe to name in error output
    "sslcert",
    "sslkey",
    "sslpassword",
    "sslcrl",
    "sslcrldir",
    "sslsni",
    "sslcompression",
    "ssl_min_protocol_version",
    "ssl_max_protocol_version",
    "gssencmode",
    "gsslib",
    "krbsrvname",
    "channel_binding",
    "keepalives",
    "keepalives_interval",
    "keepalives_count",
    "tcp_user_timeout",
    "passfile",
    "service",
    "load_balance_hosts",
    "requirepeer",
    "requiressl",
    "fallback_application_name",
    "client_encoding",
    "replication",
];

fn known_libpq_setting_name(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim();
    KNOWN_LIBPQ_SETTING_NAMES
        .iter()
        .copied()
        .find(|&name| name == trimmed)
}

fn parse_keyword_dsn_into_params(
    input: &str,
    params: &mut HashMap<String, String>,
) -> Result<(), StorageError> {
    let mut chars = input.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_ascii_whitespace() {
            chars.next();
            continue;
        }
        let mut key = String::new();
        while let Some(&c) = chars.peek() {
            if c == '=' || c.is_ascii_whitespace() {
                break;
            }
            key.push(c);
            chars.next();
        }
        while let Some(&c) = chars.peek() {
            if c.is_ascii_whitespace() {
                chars.next();
            } else {
                break;
            }
        }
        if chars.next() != Some('=') {
            return Err(StorageError::InvalidArgument(
                "PostgreSQL DSN keyword parameter is missing '='.".into(),
            ));
        }
        while let Some(&c) = chars.peek() {
            if c.is_ascii_whitespace() {
                chars.next();
            } else {
                break;
            }
        }

        let mut value = String::new();
        if chars.peek() == Some(&'\'') {
            chars.next();
            let mut closed = false;
            while let Some(c) = chars.next() {
                if c == '\\' {
                    if let Some(escaped) = chars.next() {
                        value.push(escaped);
                    } else {
                        let lower_key = key.to_ascii_lowercase();
                        let msg = match known_libpq_setting_name(&lower_key) {
                            Some(known) => format!(
                                "PostgreSQL DSN value for '{known}' ends with a trailing backslash."
                            ),
                            None => "A PostgreSQL DSN setting value ends with a trailing backslash (setting name not shown).".to_string(),
                        };
                        return Err(StorageError::InvalidArgument(msg));
                    }
                } else if c == '\'' {
                    closed = true;
                    break;
                } else {
                    value.push(c);
                }
            }
            if !closed {
                let lower_key = key.to_ascii_lowercase();
                let msg = match known_libpq_setting_name(&lower_key) {
                    Some(known) => format!(
                        "PostgreSQL DSN value for '{known}' has an unterminated single quote."
                    ),
                    None => "A PostgreSQL DSN setting value has an unterminated single quote (setting name not shown).".to_string(),
                };
                return Err(StorageError::InvalidArgument(msg));
            }
        } else {
            while let Some(&c) = chars.peek() {
                if c.is_ascii_whitespace() {
                    break;
                }
                chars.next();
                if c == '\\' {
                    if let Some(escaped) = chars.next() {
                        value.push(escaped);
                    }
                } else {
                    value.push(c);
                }
            }
        }

        let norm_key = key.trim().to_ascii_lowercase();
        if norm_key.is_empty() {
            return Err(StorageError::InvalidArgument(
                "PostgreSQL DSN contains an empty parameter key.".into(),
            ));
        }
        params.insert(norm_key, value);
    }
    Ok(())
}

/// Match a certificate Common Name against `server_name` following libpq's CN fallback rules
/// (exact case-insensitive match, or a single leading `*.` wildcard over a single non-empty DNS
/// label with at least two remaining labels; never wildcard on IP literals, C54).
fn cn_matches_server_name(cn: &str, server_name: &ServerName<'_>) -> bool {
    let cn_trimmed = cn.trim();
    if cn_trimmed.is_empty() {
        return false;
    }
    match server_name {
        ServerName::DnsName(dns) => {
            let host = dns.as_ref().trim_end_matches('.');
            let pat = cn_trimmed.trim_end_matches('.');
            if pat.eq_ignore_ascii_case(host) {
                return true;
            }
            if let Some(rest) = pat.strip_prefix("*.") {
                // Require at least two labels after "*." (e.g. "*.example.internal") and no extra wildcards.
                if rest.contains('*') || !rest.contains('.') {
                    return false;
                }
                let suffix = format!(".{rest}");
                if host.len() > suffix.len()
                    && host[host.len() - suffix.len()..].eq_ignore_ascii_case(&suffix)
                {
                    let label = &host[..host.len() - suffix.len()];
                    return !label.is_empty() && !label.contains('.');
                }
            }
            false
        }
        ServerName::IpAddress(ip) => {
            let ip_str = std::net::IpAddr::from(*ip).to_string();
            cn_trimmed.eq_ignore_ascii_case(&ip_str)
        }
        _ => false,
    }
}

/// Check libpq-compatible CN fallback ONLY when the certificate has NO `subjectAltName` extension
/// (OID 2.5.29.17). If any SAN extension exists, returns `false` per RFC 6125 and libpq (C54).
fn cert_matches_cn_without_san(
    end_entity: &CertificateDer<'_>,
    server_name: &ServerName<'_>,
) -> bool {
    const OID_SUBJECT_ALT_NAME: &str = "2.5.29.17";
    const OID_COMMON_NAME: &str = "2.5.4.3";

    let Ok(cert) = x509_cert::Certificate::from_der(end_entity.as_ref()) else {
        return false;
    };
    if let Some(exts) = cert.tbs_certificate.extensions.as_deref()
        && exts
            .iter()
            .any(|ext| ext.extn_id.to_string() == OID_SUBJECT_ALT_NAME)
    {
        return false;
    }
    for rdn in &cert.tbs_certificate.subject.0 {
        for atv in rdn.0.iter() {
            if atv.oid.to_string() == OID_COMMON_NAME
                && let Ok(cn) = std::str::from_utf8(atv.value.value())
                && cn_matches_server_name(cn, server_name)
            {
                return true;
            }
        }
    }
    false
}

/// Certificate verifier for libpq `sslmode=verify-full`, `verify-ca`, and `require` with
/// explicit `sslrootcert` (C49, C50, C54).
///
/// Behavior:
/// - Always delegates normal chain, expiry, and TLS 1.2/1.3 handshake signature verification to
///   `WebPkiServerVerifier`.
/// - When `verify_hostname == false` (`verify-ca` or `require` + `sslrootcert`), permits
///   `NotValidForName` / `NotValidForNameContext` after chain verification succeeds.
/// - When `verify_hostname == true` (`verify-full`) and `WebPkiServerVerifier` fails only on
///   hostname mismatch, falls back to subject Common Name ONLY if the certificate has NO
///   `subjectAltName` extension (matching libpq/OpenSSL, C54).
/// - Narrowly preserves libpq/psycopg compatibility for self-signed `CA:TRUE` server certificates
///   explicitly pinned in `sslrootcert` (C50a): when `WebPkiServerVerifier` returns
///   `webpki::Error::CaUsedAsEndEntity` (after validity-time checks have already passed), accepts
///   ONLY if `end_entity` byte-equals one of the explicitly loaded `pinned_root_certs` (never
///   system roots!), and when `verify_hostname == true` still enforces SAN or CN-without-SAN check.
#[derive(Debug)]
struct PostgresCertVerifier {
    inner: Arc<WebPkiServerVerifier>,
    verify_hostname: bool,
    pinned_root_certs: Vec<Vec<u8>>,
}

impl PostgresCertVerifier {
    fn is_ca_used_as_end_entity(err: &rustls::Error) -> bool {
        // C57a: Downcast the locked rustls-webpki error directly instead of matching display text.
        matches!(
            err,
            rustls::Error::InvalidCertificate(CertificateError::Other(other))
                if other.0.downcast_ref::<webpki::Error>() == Some(&webpki::Error::CaUsedAsEndEntity)
        )
    }

    fn verify_pinned_self_signed(
        &self,
        end_entity: &CertificateDer<'_>,
        server_name: &ServerName<'_>,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let matched = self
            .pinned_root_certs
            .iter()
            .any(|pinned| pinned.as_slice() == end_entity.as_ref());
        if !matched {
            return Err(rustls::Error::InvalidCertificate(
                CertificateError::UnknownIssuer,
            ));
        }
        if self.verify_hostname {
            let parsed = webpki::EndEntityCert::try_from(end_entity)
                .map_err(|_| rustls::Error::InvalidCertificate(CertificateError::BadEncoding))?;
            if parsed
                .verify_is_valid_for_subject_name(server_name)
                .is_err()
                && !cert_matches_cn_without_san(end_entity, server_name)
            {
                return Err(rustls::Error::InvalidCertificate(
                    CertificateError::NotValidForName,
                ));
            }
        }
        Ok(ServerCertVerified::assertion())
    }
}

impl ServerCertVerifier for PostgresCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        match self.inner.verify_server_cert(
            end_entity,
            intermediates,
            server_name,
            ocsp_response,
            now,
        ) {
            Ok(verified) => Ok(verified),
            Err(rustls::Error::InvalidCertificate(
                CertificateError::NotValidForName | CertificateError::NotValidForNameContext { .. },
            )) if !self.verify_hostname => Ok(ServerCertVerified::assertion()),
            Err(rustls::Error::InvalidCertificate(
                CertificateError::NotValidForName | CertificateError::NotValidForNameContext { .. },
            )) if self.verify_hostname && cert_matches_cn_without_san(end_entity, server_name) => {
                Ok(ServerCertVerified::assertion())
            }
            Err(err)
                if Self::is_ca_used_as_end_entity(&err) && !self.pinned_root_certs.is_empty() =>
            {
                self.verify_pinned_self_signed(end_entity, server_name)
                    .map_err(|_| err)
            }
            Err(err) => Err(err),
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
    }
}

/// Verify a TLS 1.2 or TLS 1.3 handshake signature against `cert`, falling back to
/// `x509_cert` SPKI extraction + `webpki::RawPublicKeyEntity` when `webpki::EndEntityCert`
/// rejects an X.509 v1 certificate (F3, C127). Any invalid/tampered signature is still refused.
fn verify_cert_handshake_signature(
    message: &[u8],
    cert: &CertificateDer<'_>,
    scheme: SignatureScheme,
    signature: &[u8],
    algorithms: &rustls::crypto::WebPkiSupportedAlgorithms,
    tls13: bool,
) -> Result<HandshakeSignatureValid, rustls::Error> {
    if tls13
        && matches!(
            scheme,
            SignatureScheme::RSA_PKCS1_SHA1
                | SignatureScheme::ECDSA_SHA1_Legacy
                | SignatureScheme::RSA_PKCS1_SHA256
                | SignatureScheme::RSA_PKCS1_SHA384
                | SignatureScheme::RSA_PKCS1_SHA512
        )
    {
        return Err(rustls::PeerMisbehaved::SignedHandshakeWithUnadvertisedSigScheme.into());
    }
    let possible_algs = algorithms
        .mapping
        .iter()
        .find_map(|(s, algs)| (*s == scheme).then_some(*algs))
        .filter(|algs| !algs.is_empty())
        .ok_or(rustls::PeerMisbehaved::SignedHandshakeWithUnadvertisedSigScheme)?;

    if let Ok(end_entity) = webpki::EndEntityCert::try_from(cert) {
        if tls13 {
            end_entity
                .verify_signature(possible_algs[0], message, signature)
                .map_err(|_| rustls::Error::InvalidCertificate(CertificateError::BadSignature))?;
            return Ok(HandshakeSignatureValid::assertion());
        }
        for alg in possible_algs {
            match end_entity.verify_signature(*alg, message, signature) {
                Ok(()) => return Ok(HandshakeSignatureValid::assertion()),
                Err(webpki::Error::UnsupportedSignatureAlgorithmForPublicKeyContext(_)) => {
                    continue;
                }
                Err(_) => {
                    return Err(rustls::Error::InvalidCertificate(
                        CertificateError::BadSignature,
                    ));
                }
            }
        }
        return Err(rustls::Error::InvalidCertificate(
            CertificateError::BadSignature,
        ));
    }

    // C127: `rustls-webpki` refuses X.509 v1 certificates (`UnsupportedCertVersion`), which
    // libpq accepts under `sslmode=require` without `sslrootcert`. Parse SPKI with `x509_cert`
    // and cryptographically verify the signature through `webpki::RawPublicKeyEntity`.
    let parsed = x509_cert::Certificate::from_der(cert.as_ref())
        .map_err(|_| rustls::Error::InvalidCertificate(CertificateError::BadEncoding))?;
    let spki_bytes = parsed
        .tbs_certificate
        .subject_public_key_info
        .to_der()
        .map_err(|_| rustls::Error::InvalidCertificate(CertificateError::BadEncoding))?;
    let spki_der = SubjectPublicKeyInfoDer::from(spki_bytes);
    let raw_key = webpki::RawPublicKeyEntity::try_from(&spki_der)
        .map_err(|_| rustls::Error::InvalidCertificate(CertificateError::BadEncoding))?;

    if tls13 {
        raw_key
            .verify_signature(possible_algs[0], message, signature)
            .map_err(|_| rustls::Error::InvalidCertificate(CertificateError::BadSignature))?;
        return Ok(HandshakeSignatureValid::assertion());
    }
    for alg in possible_algs {
        match raw_key.verify_signature(*alg, message, signature) {
            Ok(()) => return Ok(HandshakeSignatureValid::assertion()),
            Err(webpki::Error::UnsupportedSignatureAlgorithmForPublicKeyContext(_)) => {
                continue;
            }
            Err(_) => {
                return Err(rustls::Error::InvalidCertificate(
                    CertificateError::BadSignature,
                ));
            }
        }
    }
    Err(rustls::Error::InvalidCertificate(
        CertificateError::BadSignature,
    ))
}

/// Certificate verifier for libpq `sslmode=allow|prefer|require` without `sslrootcert`:
/// encrypts the transport without rejecting self-signed or X.509 v1 certificates (matching libpq)
/// while still cryptographically verifying TLS 1.2/1.3 `CertificateVerify` handshake signatures so
/// SCRAM channel binding stays cryptographically bound to the peer's certificate key (F3, C127).
#[derive(Debug)]
struct EncryptedNoVerifyCertVerifier {
    algorithms: rustls::crypto::WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for EncryptedNoVerifyCertVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_cert_handshake_signature(
            message,
            cert,
            dss.scheme,
            dss.signature(),
            &self.algorithms,
            false,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_cert_handshake_signature(
            message,
            cert,
            dss.scheme,
            dss.signature(),
            &self.algorithms,
            true,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

fn expand_tilde_path(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
}

/// Load root CA store plus the raw DER bytes of explicitly configured `sslrootcert` entries
/// (empty when using system roots so system CAs are never accepted as end-entity certs, C50a).
fn load_root_cert_store(
    ssl_root_cert: Option<&str>,
) -> Result<(RootCertStore, Vec<Vec<u8>>), StorageError> {
    let mut store = RootCertStore::empty();
    let mut pinned = Vec::new();
    if let Some(raw_path) = ssl_root_cert
        && !raw_path.eq_ignore_ascii_case("system")
    {
        let path = expand_tilde_path(raw_path);
        let file = File::open(&path).map_err(|err| {
            StorageError::Io(format!(
                "Could not open PostgreSQL sslrootcert '{}': {err}",
                path.display()
            ))
        })?;
        let mut reader = BufReader::new(file);
        let mut added = 0usize;
        for cert_res in CertificateDer::pem_reader_iter(&mut reader) {
            let cert = cert_res.map_err(|err| {
                StorageError::InvalidArgument(format!(
                    "Invalid PEM certificate in sslrootcert '{}': {err}",
                    path.display()
                ))
            })?;
            let raw_der = cert.as_ref().to_vec();
            store.add(cert).map_err(|err| {
                StorageError::InvalidArgument(format!(
                    "Unusable certificate in sslrootcert '{}': {err}",
                    path.display()
                ))
            })?;
            pinned.push(raw_der);
            added += 1;
        }
        if added == 0 {
            return Err(StorageError::InvalidArgument(format!(
                "PostgreSQL sslrootcert '{}' contains no PEM certificates.",
                path.display()
            )));
        }
        return Ok((store, pinned));
    }

    let native = rustls_native_certs::load_native_certs();
    let mut added = 0usize;
    for cert in native.certs {
        if store.add(cert).is_ok() {
            added += 1;
        }
    }
    if added == 0 {
        return Err(StorageError::Io(
            "Could not load any system root CA certificates for PostgreSQL TLS verification."
                .into(),
        ));
    }
    Ok((store, pinned))
}

fn build_postgres_cert_verifier(
    ssl_root_cert: Option<&str>,
    verify_hostname: bool,
    provider: Arc<rustls::crypto::CryptoProvider>,
) -> Result<Arc<PostgresCertVerifier>, StorageError> {
    let (roots, pinned_root_certs) = load_root_cert_store(ssl_root_cert)?;
    let webpki = WebPkiServerVerifier::builder_with_provider(Arc::new(roots), provider)
        .build()
        .map_err(|err| StorageError::Database(format!("Failed to build CA verifier: {err}")))?;
    Ok(Arc::new(PostgresCertVerifier {
        inner: webpki,
        verify_hostname,
        pinned_root_certs,
    }))
}

/// Build the `rustls::ClientConfig` matching libpq `sslmode` and optional `sslrootcert`.
/// Returns `Ok(None)` when `ssl_mode == PostgresSslMode::Disable`.
pub fn build_rustls_client_config(
    ssl_mode: PostgresSslMode,
    ssl_root_cert: Option<&str>,
) -> Result<Option<ClientConfig>, StorageError> {
    if ssl_mode == PostgresSslMode::Disable {
        return Ok(None);
    }
    // Intentionally pin the pure-Rust `ring` crypto provider so Docker/release builds stay free
    // of cmake/nasm/`aws-lc-sys` native toolchains while retaining TLS 1.2/1.3 verification.
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let builder = ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|err| {
            StorageError::Database(format!("Failed to configure TLS versions: {err}"))
        })?;

    let config = match ssl_mode {
        PostgresSslMode::Disable => unreachable!(),
        PostgresSslMode::VerifyFull => {
            let verifier =
                build_postgres_cert_verifier(ssl_root_cert, true, Arc::clone(&provider))?;
            builder
                .dangerous()
                .with_custom_certificate_verifier(verifier)
                .with_no_client_auth()
        }
        PostgresSslMode::VerifyCa => {
            let verifier =
                build_postgres_cert_verifier(ssl_root_cert, false, Arc::clone(&provider))?;
            builder
                .dangerous()
                .with_custom_certificate_verifier(verifier)
                .with_no_client_auth()
        }
        PostgresSslMode::Require if ssl_root_cert.is_some() => {
            let verifier =
                build_postgres_cert_verifier(ssl_root_cert, false, Arc::clone(&provider))?;
            builder
                .dangerous()
                .with_custom_certificate_verifier(verifier)
                .with_no_client_auth()
        }
        PostgresSslMode::Allow | PostgresSslMode::Prefer | PostgresSslMode::Require => {
            let algorithms = provider.signature_verification_algorithms;
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(EncryptedNoVerifyCertVerifier {
                    algorithms,
                }))
                .with_no_client_auth()
        }
    };

    Ok(Some(config))
}

fn error_chain_contains_tls_error(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = current {
        if e.downcast_ref::<rustls::Error>().is_some() {
            return true;
        }
        if let Some(io_err) = e.downcast_ref::<std::io::Error>()
            && let Some(inner) = io_err.get_ref()
            && inner.downcast_ref::<rustls::Error>().is_some()
        {
            return true;
        }
        current = e.source();
    }
    false
}

fn error_chain_contains_io_error(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = current {
        if e.downcast_ref::<std::io::Error>().is_some() {
            return true;
        }
        current = e.source();
    }
    false
}

/// Classify PostgreSQL SQLSTATE codes into transient (`true` -> `StorageError::Unavailable`,
/// retryable) vs permanent (`false` -> `StorageError::Database`) (C55).
///
/// Transient: class 08 (connection exception), class 53 (insufficient resources, e.g. 53300
/// too_many_connections), 57P01 (admin_shutdown), 57P02 (crash_shutdown), 57P03
/// (cannot_connect_now / starting up), 55P03 (lock_not_available), 57014 (query_canceled /
/// lock or statement timeout), 40P01 (deadlock_detected), and 40001 (serialization_failure) (C78).
/// Permanent: class 28 (auth), 3D000 (unknown database), 42501 (privilege), and all others.
pub(crate) fn is_transient_pg_sqlstate(code: &str) -> bool {
    code.starts_with("08")
        || code.starts_with("53")
        || matches!(
            code,
            "57P01" | "57P02" | "57P03" | "55P03" | "57014" | "40P01" | "40001"
        )
}

fn map_pg_err(err: tokio_postgres::Error) -> StorageError {
    if let Some(db) = err.as_db_error() {
        let code = db.code().code();
        let msg = format!("PostgreSQL error ({code}): {}", db.message());
        return if is_transient_pg_sqlstate(code) {
            StorageError::Unavailable(msg)
        } else {
            StorageError::Database(msg)
        };
    }
    if error_chain_contains_tls_error(&err) {
        return StorageError::Database(format!("PostgreSQL TLS error: {err}"));
    }
    if err.is_closed() || error_chain_contains_io_error(&err) {
        return StorageError::Unavailable(format!("PostgreSQL connection interrupted: {err}"));
    }
    StorageError::Database(format!("PostgreSQL client error: {err}"))
}

/// Classify pool acquisition errors (C46, C50, C55):
/// - Timeouts, closed pool, network I/O errors, and transient server SQLSTATEs (57P03 starting up,
///   53300 too_many_connections, 57P01/57P02 shutdown, class 08) map to `StorageError::Unavailable`
///   and log `event = "storage_unavailable"`.
/// - Permanent database errors (class 28 auth, 3D000 unknown database, etc.) and TLS refusals map
///   to `StorageError::Database` and log `event = "storage_connect_refused"` with `target`.
fn map_pool_err(target: &str, err: PoolError) -> StorageError {
    match err {
        PoolError::Backend(pg_err) => {
            if let Some(db) = pg_err.as_db_error() {
                let code = db.code().code();
                if is_transient_pg_sqlstate(code) {
                    tracing::warn!(
                        event = "storage_unavailable",
                        target = %target,
                        sqlstate = code,
                        error = %db.message(),
                        "PostgreSQL target temporarily unavailable"
                    );
                    return StorageError::Unavailable(format!(
                        "PostgreSQL target '{target}' is temporarily unavailable ({code}): {}",
                        db.message()
                    ));
                }
                tracing::warn!(
                    event = "storage_connect_refused",
                    target = %target,
                    sqlstate = code,
                    error = %db.message(),
                    "PostgreSQL refused connection"
                );
                return StorageError::Database(format!(
                    "PostgreSQL error on '{target}' ({code}): {}",
                    db.message()
                ));
            }
            if error_chain_contains_tls_error(&pg_err) {
                tracing::warn!(
                    event = "storage_connect_refused",
                    target = %target,
                    kind = "tls",
                    error = %pg_err,
                    "PostgreSQL TLS handshake failed"
                );
                return StorageError::Database(format!(
                    "PostgreSQL TLS handshake failed for '{target}': {pg_err}"
                ));
            }
            tracing::warn!(
                event = "storage_unavailable",
                target = %target,
                error = %pg_err,
                "PostgreSQL backend connection failed"
            );
            StorageError::Unavailable(format!(
                "PostgreSQL target '{target}' is unavailable: {pg_err}"
            ))
        }
        other => {
            tracing::warn!(
                event = "storage_unavailable",
                target = %target,
                error = %other,
                "PostgreSQL connection pool unavailable or timed out"
            );
            StorageError::Unavailable(format!(
                "PostgreSQL target '{target}' is unavailable: {other}"
            ))
        }
    }
}

fn to_pg_i32(field: &str, value: i64) -> Result<i32, StorageError> {
    i32::try_from(value).map_err(|_| {
        StorageError::InvalidArgument(format!(
            "{field} value {value} exceeds PostgreSQL INTEGER range."
        ))
    })
}

/// Start a write transaction explicitly at `READ COMMITTED` (C48).
/// Both the per-trace advisory locks (C40) and `UPDATE telemetry_seq` watermark ordering (C07)
/// depend on `READ COMMITTED` snapshot visibility even when a role/database sets `REPEATABLE READ`.
async fn begin_write_tx<'a>(
    client: &'a mut deadpool_postgres::Object,
) -> Result<Transaction<'a>, StorageError> {
    client
        .build_transaction()
        .isolation_level(IsolationLevel::ReadCommitted)
        .start()
        .await
        .map_err(map_pg_err)
}

fn raw_row_from_pg(row: &Row) -> Result<RawActivityRow, StorageError> {
    let sequence: i32 = row.try_get(2).map_err(map_pg_err)?;
    let user_visible: i32 = row.try_get(21).map_err(map_pg_err)?;
    Ok(RawActivityRow {
        activity_event_id: row.try_get(0).map_err(map_pg_err)?,
        created_at: row.try_get(1).map_err(map_pg_err)?,
        sequence: i64::from(sequence),
        team_id: row.try_get(3).map_err(map_pg_err)?,
        manager_agent_id: row.try_get(4).map_err(map_pg_err)?,
        manager_name: row.try_get(5).map_err(map_pg_err)?,
        top_level_task_id: row.try_get(6).map_err(map_pg_err)?,
        task_id: row.try_get(7).map_err(map_pg_err)?,
        parent_task_id: row.try_get(8).map_err(map_pg_err)?,
        objective_id: row.try_get(9).map_err(map_pg_err)?,
        objective_title: row.try_get(10).map_err(map_pg_err)?,
        correlation_id: row.try_get(11).map_err(map_pg_err)?,
        conversation_id: row.try_get(12).map_err(map_pg_err)?,
        session_key: row.try_get(13).map_err(map_pg_err)?,
        agent_id: row.try_get(14).map_err(map_pg_err)?,
        agent_name: row.try_get(15).map_err(map_pg_err)?,
        named_agent_type: row.try_get(16).map_err(map_pg_err)?,
        activity_type: row.try_get(17).map_err(map_pg_err)?,
        stage: row.try_get(18).map_err(map_pg_err)?,
        summary: row.try_get(19).map_err(map_pg_err)?,
        detail: row.try_get(20).map_err(map_pg_err)?,
        user_visible: i64::from(user_visible),
        trace_id: row.try_get(22).map_err(map_pg_err)?,
        span_id: row.try_get(23).map_err(map_pg_err)?,
        details_json: row.try_get(24).map_err(map_pg_err)?,
        full_event_json: row.try_get(25).map_err(map_pg_err)?,
    })
}

/// Async PostgreSQL telemetry store backed by a bounded `deadpool-postgres` pool.
#[derive(Clone)]
pub struct PostgresStore {
    pool: Pool,
    read_only: bool,
    redacted_target: String,
}

impl std::fmt::Debug for PostgresStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PostgresStore")
            .field("read_only", &self.read_only)
            .field("target", &self.redacted_target)
            .finish()
    }
}

const RETENTION_ADVISORY_LOCK_KEY: &str = "retention:ua_telemetry";
const SQL_ADVISORY_LOCK_TRY: &str =
    "SELECT pg_try_advisory_lock(hashtextextended($1 || ':' || COALESCE(current_schema(), ''), 0))";
const SQL_ADVISORY_LOCK_UNLOCK: &str =
    "SELECT pg_advisory_unlock(hashtextextended($1 || ':' || COALESCE(current_schema(), ''), 0))";
const SQL_SCHEMA_SETUP_XACT_LOCK: &str = "SELECT pg_advisory_xact_lock(hashtextextended($1 || ':' || COALESCE(current_schema(), ''), 0))";

/// Session-level PostgreSQL advisory lock guard for single-flight retention.
/// Released explicitly via `unlock()`, or if dropped early (e.g. cancelled task/panic) or if
/// `pg_advisory_unlock` fails/returns `false` (C61b), detaches the connection from the pool via
/// `Object::take` so closing the session immediately releases the PostgreSQL advisory lock instead
/// of returning a locked session to the pool.
pub struct PostgresRetentionLockGuard {
    client: Option<deadpool_postgres::Object>,
}

impl PostgresRetentionLockGuard {
    pub async fn unlock(mut self) {
        if let Some(client) = self.client.take() {
            let unlocked = match client
                .query_one(SQL_ADVISORY_LOCK_UNLOCK, &[&RETENTION_ADVISORY_LOCK_KEY])
                .await
            {
                Ok(row) => row.try_get::<_, bool>(0).unwrap_or(false),
                Err(err) => {
                    tracing::warn!(
                        event = "store_retention_unlock_failed",
                        error = %err,
                        "Failed to release PostgreSQL retention advisory lock; detaching session from pool"
                    );
                    false
                }
            };
            if unlocked {
                drop(client);
            } else {
                // C61b: Never return a potentially still-locked session to a Fast-recycled pool.
                let _ = deadpool_postgres::Object::take(client);
            }
        }
    }
}

impl Drop for PostgresRetentionLockGuard {
    fn drop(&mut self) {
        if let Some(client) = self.client.take() {
            // Detach from pool so the session closes and PostgreSQL drops the advisory lock.
            let _ = deadpool_postgres::Object::take(client);
        }
    }
}

impl PostgresStore {
    fn build_pool(parsed: &ParsedPostgresDsn) -> Result<Pool, StorageError> {
        let mgr_config = ManagerConfig {
            recycling_method: RecyclingMethod::Fast,
        };
        let tls_config =
            build_rustls_client_config(parsed.ssl_mode, parsed.ssl_root_cert.as_deref())?;
        let manager = match tls_config {
            Some(tls) => Manager::from_config(
                parsed.pg_config.clone(),
                MakeRustlsConnect::new(tls),
                mgr_config,
            ),
            None => Manager::from_config(parsed.pg_config.clone(), NoTls, mgr_config),
        };
        Pool::builder(manager)
            .max_size(POSTGRES_MAX_POOL_SIZE)
            .timeouts(Timeouts {
                wait: Some(POSTGRES_POOL_WAIT_TIMEOUT),
                create: Some(POSTGRES_POOL_CREATE_TIMEOUT),
                recycle: Some(POSTGRES_POOL_RECYCLE_TIMEOUT),
            })
            .runtime(Runtime::Tokio1)
            .build()
            .map_err(|err| {
                StorageError::Database(format!("Failed to build PostgreSQL pool: {err}"))
            })
    }

    async fn get_client(&self) -> Result<deadpool_postgres::Object, StorageError> {
        self.pool
            .get()
            .await
            .map_err(|err| map_pool_err(&self.redacted_target, err))
    }

    /// Open PostgreSQL read-write, run serialized schema setup/0.9-0.10 column upgrades under
    /// `pg_advisory_xact_lock`, and seed `telemetry_seq`.
    pub async fn open_rw(dsn: &str) -> Result<Self, StorageError> {
        let parsed = parse_postgres_dsn(dsn)?;
        let redacted_target = parsed.redacted_target();
        let pool = Self::build_pool(&parsed)?;
        let mut client = pool
            .get()
            .await
            .map_err(|err| map_pool_err(&redacted_target, err))?;
        // F15: Fast read-only schema check before running DDL so CLI `scope create` and
        // `retention run` (and restarts on already-initialized databases) skip `CREATE INDEX`
        // SHARE locks and never stall or deadlock live ingest.
        if !is_postgres_schema_fully_ready(&client).await? {
            init_postgres_schema(&mut client).await?;
        }
        tracing::info!(
            event = "postgres_telemetry_store_initialized",
            target = %redacted_target,
            "PostgreSQL telemetry store initialized"
        );
        Ok(Self {
            pool,
            read_only: false,
            redacted_target,
        })
    }

    /// Open PostgreSQL read-only WITHOUT running DDL setup or migrations (C11).
    pub async fn open_readonly(dsn: &str) -> Result<Self, StorageError> {
        let parsed = parse_postgres_dsn(dsn)?;
        let redacted_target = parsed.redacted_target();
        let pool = Self::build_pool(&parsed)?;
        let client = pool
            .get()
            .await
            .map_err(|err| map_pool_err(&redacted_target, err))?;
        verify_readonly_schema(&client).await?;
        Ok(Self {
            pool,
            read_only: true,
            redacted_target,
        })
    }

    pub fn redacted_target(&self) -> &str {
        &self.redacted_target
    }

    fn require_writable(&self) -> Result<(), StorageError> {
        if self.read_only {
            return Err(StorageError::InvalidArgument(
                "Telemetry store was opened read-only and refuses writes.".into(),
            ));
        }
        Ok(())
    }

    /// Persist curated activity events using `prepare_cached`, a single batch `ANY($1)` duplicate
    /// check, and a single `telemetry_seq` batch increment right before inserts (C45, C48).
    pub async fn upsert_activity_events(
        &self,
        events: Vec<Checked<TaskActivityEvent>>,
    ) -> Result<usize, StorageError> {
        self.require_writable()?;
        if events.is_empty() {
            return Ok(0);
        }
        let mut seen = HashSet::with_capacity(events.len());
        let unique_events: Vec<TaskActivityEvent> = events
            .into_iter()
            .map(Checked::into_inner)
            .filter(|e| seen.insert(e.activity_event_id.clone()))
            .collect();
        let candidate_ids: Vec<String> = unique_events
            .iter()
            .map(|e| e.activity_event_id.clone())
            .collect();

        let mut client = self.get_client().await?;
        let exists_stmt = client
            .prepare_cached(SQL_EXISTS_EVENTS)
            .await
            .map_err(map_pg_err)?;
        let seq_stmt = client
            .prepare_cached(SQL_RESERVE_SEQ_BATCH)
            .await
            .map_err(map_pg_err)?;
        let insert_stmt = client
            .prepare_cached(SQL_INSERT_EVENT)
            .await
            .map_err(map_pg_err)?;

        let tx = begin_write_tx(&mut client).await?;
        let existing_ids = fetch_existing_ids_pg(&tx, &exists_stmt, &candidate_ids).await?;
        let new_events: Vec<TaskActivityEvent> = unique_events
            .into_iter()
            .filter(|e| !existing_ids.contains(&e.activity_event_id))
            .collect();
        if new_events.is_empty() {
            tx.commit().await.map_err(map_pg_err)?;
            return Ok(0);
        }

        let start_seq = reserve_ingest_seq_batch_pg(&tx, &seq_stmt, new_events.len()).await?;
        let mut inserted = 0usize;
        let empty_full = "";
        for (idx, event) in new_events.into_iter().enumerate() {
            let seq = start_seq + idx as i64;
            let sequence_i32 = to_pg_i32("activity_events.sequence", event.sequence)?;
            let user_visible_i32: i32 = if event.user_visible { 1 } else { 0 };
            let details_json = serde_json::to_string(&event.details)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let activity_type = event.activity_type.as_str();
            let stage = event.stage.as_str();
            let changed = tx
                .execute(
                    &insert_stmt,
                    &[
                        &event.activity_event_id,
                        &event.created_at,
                        &sequence_i32,
                        &event.team_id,
                        &event.manager_agent_id,
                        &event.manager_name,
                        &event.top_level_task_id,
                        &event.task_id,
                        &event.parent_task_id,
                        &event.objective_id,
                        &event.objective_title,
                        &event.correlation_id,
                        &event.conversation_id,
                        &event.session_key,
                        &event.agent_id,
                        &event.agent_name,
                        &event.named_agent_type,
                        &activity_type,
                        &stage,
                        &event.summary,
                        &event.detail,
                        &user_visible_i32,
                        &event.trace_id,
                        &event.span_id,
                        &details_json,
                        &empty_full,
                        &seq,
                    ],
                )
                .await
                .map_err(map_pg_err)?;
            if changed > 0 {
                inserted += 1;
            }
        }
        tx.commit().await.map_err(map_pg_err)?;
        Ok(inserted)
    }

    pub async fn list_recent_events(
        &self,
        filter: RecentEventsFilter,
    ) -> Result<Vec<TaskActivityEvent>, StorageError> {
        let client = self.get_client().await?;
        let limit = filter.limit.clamp(1, 10_000) as i64;
        let mut sql = format!("SELECT {SELECT_EVENT_COLUMNS} FROM activity_events WHERE 1=1");
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;

        if let Some(team_id) = filter.team_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(team_id));
            idx += 1;
        }
        if let Some(uv) = filter.user_visible {
            sql.push_str(&format!(" AND user_visible = ${idx}"));
            params.push(Box::new(if uv { 1i32 } else { 0i32 }));
            idx += 1;
        }
        if let Some(root_id) = filter.top_level_task_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND top_level_task_id = ${idx}"));
            params.push(Box::new(root_id));
            idx += 1;
        }
        if let Some(task_id) = filter.task_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND task_id = ${idx}"));
            params.push(Box::new(task_id));
            idx += 1;
        }
        let task_ids: Vec<String> = filter
            .task_ids
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !task_ids.is_empty() {
            sql.push_str(&format!(
                " AND (task_id = ANY(${idx}) OR top_level_task_id = ANY(${idx}))"
            ));
            params.push(Box::new(task_ids));
            idx += 1;
        }
        if let Some(conv_id) = filter.conversation_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND conversation_id = ${idx}"));
            params.push(Box::new(conv_id));
            idx += 1;
        }
        if let Some(obj_id) = filter.objective_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND objective_id = ${idx}"));
            params.push(Box::new(obj_id));
            idx += 1;
        }
        if let Some(agent_id) = filter.agent_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND agent_id = ${idx}"));
            params.push(Box::new(agent_id));
            idx += 1;
        }
        if let Some(since) = filter.since.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND created_at >= ${idx}"));
            params.push(Box::new(since));
            idx += 1;
        }
        if let Some(until) = filter.until.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND created_at <= ${idx}"));
            params.push(Box::new(until));
            idx += 1;
        }
        if let Some(max_seq) = filter.through_sequence {
            sql.push_str(&format!(" AND COALESCE(ingest_seq, 0) <= ${idx}"));
            params.push(Box::new(max_seq));
            idx += 1;
        }
        let excluded: Vec<String> = filter
            .exclude_activity_types
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !excluded.is_empty() {
            let mut placeholders = Vec::with_capacity(excluded.len());
            for item in excluded {
                placeholders.push(format!("${idx}"));
                params.push(Box::new(item));
                idx += 1;
            }
            sql.push_str(&format!(
                " AND activity_type NOT IN ({})",
                placeholders.join(", ")
            ));
        }

        sql.push_str(&format!(
            " ORDER BY created_at DESC, sequence DESC LIMIT ${idx}"
        ));
        params.push(Box::new(limit));

        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let rows = client.query(&sql, &refs).await.map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            out.push(reconstruct_activity_event(raw_row_from_pg(row)?)?);
        }
        Ok(out)
    }

    pub async fn list_lead_progress_events(
        &self,
        query: LeadProgressQuery,
    ) -> Result<Vec<TaskActivityEvent>, StorageError> {
        let root_id = query.top_level_task_id.trim().to_string();
        let step_types: Vec<String> = query
            .lead_step_types
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if root_id.is_empty() || step_types.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.get_client().await?;
        let limit = query.limit.clamp(1, 200) as i64;
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = vec![Box::new(root_id)];
        let mut idx = 2usize;

        let mut sql = format!(
            "SELECT {SELECT_EVENT_COLUMNS} FROM activity_events WHERE top_level_task_id = $1"
        );
        if let Some(team_id) = query.team_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(team_id));
            idx += 1;
        }
        if let Some(conv_id) = query.conversation_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(
                " AND (conversation_id IS NULL OR conversation_id = '' OR conversation_id = ${idx})"
            ));
            params.push(Box::new(conv_id));
            idx += 1;
        }
        let mut placeholders = Vec::with_capacity(step_types.len());
        for st in step_types {
            placeholders.push(format!("${idx}"));
            params.push(Box::new(st));
            idx += 1;
        }
        sql.push_str(&format!(
            " AND activity_type IN ({}) \
              AND ((task_id = $1 AND (activity_type = 'thinking' OR user_visible = 1)) \
               OR (activity_type = 'delegated' AND parent_task_id = $1 AND user_visible = 1)) \
              ORDER BY created_at DESC, sequence DESC LIMIT ${idx}",
            placeholders.join(", ")
        ));
        params.push(Box::new(limit));

        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let rows = client.query(&sql, &refs).await.map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            out.push(reconstruct_activity_event(raw_row_from_pg(row)?)?);
        }
        Ok(out)
    }

    pub async fn summarize_root_delegations(
        &self,
        top_level_task_id: String,
        team_id: Option<String>,
        conversation_id: Option<String>,
    ) -> Result<RootDelegationSummary, StorageError> {
        let root_id = top_level_task_id.trim().to_string();
        if root_id.is_empty() {
            return Ok(RootDelegationSummary {
                conversation_id: None,
                stage: None,
                delegated_total: 0,
                delegated_responded: 0,
            });
        }
        let client = self.get_client().await?;
        let mut where_sql = String::from("top_level_task_id = $1");
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = vec![Box::new(root_id.clone())];
        let mut idx = 2usize;
        if let Some(t) = team_id.filter(|s| !s.is_empty()) {
            where_sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(t));
            idx += 1;
        }
        if let Some(ref c) = conversation_id
            && !c.is_empty()
        {
            where_sql.push_str(&format!(
                " AND (conversation_id IS NULL OR conversation_id = '' OR conversation_id = ${idx})"
            ));
            params.push(Box::new(c.clone()));
        }

        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let root_sql = format!(
            "SELECT conversation_id, stage FROM activity_events \
             WHERE {where_sql} AND task_id = $1 \
             ORDER BY created_at DESC, sequence DESC LIMIT 1"
        );
        let root_row: Option<(Option<String>, Option<String>)> = match client
            .query_opt(&root_sql, &refs)
            .await
            .map_err(map_pg_err)?
        {
            Some(r) => Some((
                r.try_get::<_, Option<String>>(0).map_err(map_pg_err)?,
                r.try_get::<_, Option<String>>(1).map_err(map_pg_err)?,
            )),
            None => None,
        };

        let child_sql = format!(
            "SELECT task_id, parent_task_id, activity_type, stage, details_json, conversation_id \
             FROM activity_events WHERE {where_sql} \
             AND ((parent_task_id = $1 AND activity_type = 'delegated') \
             OR (task_id != $1 AND (activity_type IN ('completed', 'failed', 'cancelled') \
             OR stage IN ('completed', 'failed', 'cancelled'))))"
        );
        let rows = client.query(&child_sql, &refs).await.map_err(map_pg_err)?;
        let mut children = Vec::with_capacity(rows.len());
        for row in &rows {
            children.push(DelegationChildRow {
                task_id: row.try_get(0).map_err(map_pg_err)?,
                parent_task_id: row.try_get(1).map_err(map_pg_err)?,
                activity_type: row.try_get(2).map_err(map_pg_err)?,
                stage: row.try_get(3).map_err(map_pg_err)?,
                details_json: row.try_get(4).map_err(map_pg_err)?,
                conversation_id: row.try_get(5).map_err(map_pg_err)?,
            });
        }
        Ok(aggregate_root_delegations(
            &root_id,
            conversation_id,
            root_row,
            children,
        ))
    }

    pub async fn find_latest_top_level_task_id(
        &self,
        conversation_id: String,
        team_id: Option<String>,
        created_after: Option<String>,
    ) -> Result<Option<String>, StorageError> {
        let conv_id = conversation_id.trim().to_string();
        if conv_id.is_empty() {
            return Ok(None);
        }
        let client = self.get_client().await?;
        let mut sql = String::from(
            "SELECT top_level_task_id FROM activity_events \
             WHERE conversation_id = $1 AND top_level_task_id IS NOT NULL AND top_level_task_id <> ''",
        );
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = vec![Box::new(conv_id)];
        let mut idx = 2usize;
        if let Some(t) = team_id {
            sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(t));
            idx += 1;
        }
        if let Some(after) = created_after {
            sql.push_str(&format!(" AND created_at >= ${idx}"));
            params.push(Box::new(after));
        }
        sql.push_str(" ORDER BY created_at DESC, sequence DESC LIMIT 1");
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let row = client.query_opt(&sql, &refs).await.map_err(map_pg_err)?;
        match row {
            Some(r) => {
                let raw: Option<String> = r.try_get(0).map_err(map_pg_err)?;
                Ok(raw.and_then(|s| {
                    let t = s.trim().to_string();
                    if t.is_empty() { None } else { Some(t) }
                }))
            }
            None => Ok(None),
        }
    }

    pub async fn get_health(&self) -> Result<ActivityCollectorHealth, StorageError> {
        let client = self.get_client().await?;
        let stmt = client
            .prepare_cached(
                "SELECT COUNT(*)::BIGINT, COUNT(DISTINCT COALESCE(team_id, ''))::BIGINT, MAX(created_at) \
                 FROM activity_events",
            )
            .await
            .map_err(map_pg_err)?;
        let row = client.query_one(&stmt, &[]).await.map_err(map_pg_err)?;
        Ok(ActivityCollectorHealth {
            total_events: row.try_get(0).map_err(map_pg_err)?,
            distinct_teams: row.try_get(1).map_err(map_pg_err)?,
            latest_created_at: row.try_get(2).map_err(map_pg_err)?,
        })
    }

    pub async fn upsert_turns(
        &self,
        turns: Vec<Checked<TelemetryTurnRecord>>,
    ) -> Result<usize, StorageError> {
        self.require_writable()?;
        if turns.is_empty() {
            return Ok(0);
        }
        let mut seen = HashSet::with_capacity(turns.len());
        let unique_turns: Vec<TelemetryTurnRecord> = turns
            .into_iter()
            .map(Checked::into_inner)
            .filter(|t| seen.insert(t.turn_id.clone()))
            .collect();
        let candidate_ids: Vec<String> = unique_turns.iter().map(|t| t.turn_id.clone()).collect();

        let mut client = self.get_client().await?;
        let exists_stmt = client
            .prepare_cached(SQL_EXISTS_TURNS)
            .await
            .map_err(map_pg_err)?;
        let seq_stmt = client
            .prepare_cached(SQL_RESERVE_SEQ_BATCH)
            .await
            .map_err(map_pg_err)?;
        let insert_stmt = client
            .prepare_cached(SQL_INSERT_TURN)
            .await
            .map_err(map_pg_err)?;

        let tx = begin_write_tx(&mut client).await?;
        let existing_ids = fetch_existing_ids_pg(&tx, &exists_stmt, &candidate_ids).await?;
        let new_turns: Vec<TelemetryTurnRecord> = unique_turns
            .into_iter()
            .filter(|t| !existing_ids.contains(&t.turn_id))
            .collect();
        if new_turns.is_empty() {
            tx.commit().await.map_err(map_pg_err)?;
            return Ok(0);
        }

        let start_seq = reserve_ingest_seq_batch_pg(&tx, &seq_stmt, new_turns.len()).await?;
        let mut inserted = 0usize;
        for (idx, turn) in new_turns.into_iter().enumerate() {
            let seq = start_seq + idx as i64;
            let metadata_json = serde_json::to_string(&turn.metadata)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let visibility = turn.visibility_scope.as_str();
            let usage_status = turn.usage_status.as_str();
            let failover_i32: i32 = if turn.failover_occurred { 1 } else { 0 };
            let changed = tx
                .execute(
                    &insert_stmt,
                    &[
                        &turn.turn_id,
                        &seq,
                        &turn.created_at,
                        &turn.team_id,
                        &turn.owner_canonical_user_id,
                        &visibility,
                        &turn.conversation_id,
                        &turn.top_level_task_id,
                        &turn.task_id,
                        &turn.parent_task_id,
                        &turn.objective_id,
                        &turn.schedule_id,
                        &turn.agent_id,
                        &turn.agent_name,
                        &turn.named_agent_type,
                        &turn.provider,
                        &turn.model_id,
                        &usage_status,
                        &turn.input_tokens,
                        &turn.output_tokens,
                        &turn.total_tokens,
                        &turn.cache_read_tokens,
                        &turn.cache_write_tokens,
                        &turn.reasoning_tokens,
                        &turn.latency_ms,
                        &turn.first_token_ms,
                        &turn.cycle_count,
                        &turn.tool_call_count,
                        &failover_i32,
                        &turn.failover_from_model,
                        &turn.failover_to_model,
                        &turn.failover_reason,
                        &turn.outcome,
                        &turn.error_kind,
                        &turn.trace_id,
                        &turn.span_id,
                        &metadata_json,
                    ],
                )
                .await
                .map_err(map_pg_err)?;
            if changed > 0 {
                inserted += 1;
            }
        }
        tx.commit().await.map_err(map_pg_err)?;
        Ok(inserted)
    }

    pub async fn upsert_actions(
        &self,
        actions: Vec<Checked<TelemetryActionEvent>>,
    ) -> Result<usize, StorageError> {
        self.require_writable()?;
        if actions.is_empty() {
            return Ok(0);
        }
        let mut seen = HashSet::with_capacity(actions.len());
        let unique_actions: Vec<TelemetryActionEvent> = actions
            .into_iter()
            .map(Checked::into_inner)
            .filter(|a| seen.insert(a.action_event_id.clone()))
            .collect();
        let candidate_ids: Vec<String> = unique_actions
            .iter()
            .map(|a| a.action_event_id.clone())
            .collect();

        let mut client = self.get_client().await?;
        let exists_stmt = client
            .prepare_cached(SQL_EXISTS_ACTIONS)
            .await
            .map_err(map_pg_err)?;
        let seq_stmt = client
            .prepare_cached(SQL_RESERVE_SEQ_BATCH)
            .await
            .map_err(map_pg_err)?;
        let insert_stmt = client
            .prepare_cached(SQL_INSERT_ACTION)
            .await
            .map_err(map_pg_err)?;

        let tx = begin_write_tx(&mut client).await?;
        let existing_ids = fetch_existing_ids_pg(&tx, &exists_stmt, &candidate_ids).await?;
        let new_actions: Vec<TelemetryActionEvent> = unique_actions
            .into_iter()
            .filter(|a| !existing_ids.contains(&a.action_event_id))
            .collect();
        if new_actions.is_empty() {
            tx.commit().await.map_err(map_pg_err)?;
            return Ok(0);
        }

        let start_seq = reserve_ingest_seq_batch_pg(&tx, &seq_stmt, new_actions.len()).await?;
        let mut inserted = 0usize;
        for (idx, action) in new_actions.into_iter().enumerate() {
            let seq = start_seq + idx as i64;
            let metadata_json = serde_json::to_string(&action.metadata)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let visibility = action.visibility_scope.as_str();
            let phase = action.phase.as_str();
            let attempt_i32 = to_pg_i32(
                "telemetry_actions.attempt_number",
                i64::from(action.attempt_number),
            )?;
            let redaction_i32: i32 = if action.redaction_applied { 1 } else { 0 };
            let changed = tx
                .execute(
                    &insert_stmt,
                    &[
                        &action.action_event_id,
                        &action.action_id,
                        &action.raw_tool_use_id,
                        &action.input_fingerprint,
                        &seq,
                        &action.created_at,
                        &action.team_id,
                        &action.owner_canonical_user_id,
                        &visibility,
                        &action.conversation_id,
                        &action.top_level_task_id,
                        &action.task_id,
                        &action.parent_task_id,
                        &action.objective_id,
                        &action.agent_id,
                        &action.agent_name,
                        &action.named_agent_type,
                        &action.tool_name,
                        &action.catalog_tool_id,
                        &action.operation_name,
                        &phase,
                        &action.status,
                        &action.duration_ms,
                        &action.error_kind,
                        &action.denial_reason,
                        &attempt_i32,
                        &action.redacted_input_preview,
                        &action.redacted_output_preview,
                        &action.debug_input_preview,
                        &action.debug_output_preview,
                        &action.input_bytes,
                        &action.output_bytes,
                        &redaction_i32,
                        &action.trace_id,
                        &action.span_id,
                        &metadata_json,
                    ],
                )
                .await
                .map_err(map_pg_err)?;
            if changed > 0 {
                inserted += 1;
            }
        }
        tx.commit().await.map_err(map_pg_err)?;
        Ok(inserted)
    }

    /// Persist metadata-only OTLP spans using the shared `decide_span_stamp` and
    /// `plan_retroactive_update` state machine (C40/C47), sorted per-`trace_id` advisory locks
    /// under `READ COMMITTED` (C48), cached statements, batch `ANY($1)` duplicate filtering, and a
    /// single `telemetry_seq` reservation right before inserts (C45).
    pub async fn upsert_spans(
        &self,
        spans: Vec<Checked<TelemetrySpan>>,
    ) -> Result<usize, StorageError> {
        self.require_writable()?;
        if spans.is_empty() {
            return Ok(0);
        }
        let mut seen = HashSet::with_capacity(spans.len());
        let unique_spans: Vec<TelemetrySpan> = spans
            .into_iter()
            .map(Checked::into_inner)
            .filter(|s| seen.insert(s.span_row_id.clone()))
            .collect();
        let candidate_ids: Vec<String> =
            unique_spans.iter().map(|s| s.span_row_id.clone()).collect();
        let sorted_traces: BTreeSet<String> =
            unique_spans.iter().map(|s| s.trace_id.clone()).collect();

        let mut client = self.get_client().await?;
        let lock_stmt = client
            .prepare_cached(SQL_TRACE_LOCK)
            .await
            .map_err(map_pg_err)?;
        let exists_stmt = client
            .prepare_cached(SQL_EXISTS_SPANS)
            .await
            .map_err(map_pg_err)?;
        let scopes_stmt = client
            .prepare_cached(SQL_TRACE_STAMP_SCOPES)
            .await
            .map_err(map_pg_err)?;
        let teams_stmt = client
            .prepare_cached(SQL_TRACE_STAMP_TEAMS)
            .await
            .map_err(map_pg_err)?;
        let earliest_waiting_stmt = client
            .prepare_cached(SQL_TRACE_EARLIEST_WAITING_TEAM)
            .await
            .map_err(map_pg_err)?;
        let retro_stmt = client
            .prepare_cached(SQL_TRACE_RETRO_UPDATE)
            .await
            .map_err(map_pg_err)?;
        let backfill_stmt = client
            .prepare_cached(SQL_TRACE_BACKFILL_TEAM)
            .await
            .map_err(map_pg_err)?;
        let seq_stmt = client
            .prepare_cached(SQL_RESERVE_SEQ_BATCH)
            .await
            .map_err(map_pg_err)?;
        let insert_stmt = client
            .prepare_cached(SQL_INSERT_SPAN)
            .await
            .map_err(map_pg_err)?;

        let tx = begin_write_tx(&mut client).await?;

        // 1. Acquire sorted per-trace advisory locks before any read (C40/C48).
        for trace_id in &sorted_traces {
            let lock_key = format!("ua_telemetry:trace_stamp:{trace_id}");
            tx.execute(&lock_stmt, &[&lock_key])
                .await
                .map_err(map_pg_err)?;
        }

        // 2. Filter already-stored span_row_ids in one round trip (C45).
        let existing_ids = fetch_existing_ids_pg(&tx, &exists_stmt, &candidate_ids).await?;
        let new_spans: Vec<TelemetrySpan> = unique_spans
            .into_iter()
            .filter(|s| !existing_ids.contains(&s.span_row_id))
            .collect();
        if new_spans.is_empty() {
            tx.commit().await.map_err(map_pg_err)?;
            return Ok(0);
        }

        // 3. Pre-load trace stamp state for every distinct trace BEFORE locking telemetry_seq (C45).
        let mut trace_cache: HashMap<String, TraceStampLookup> = HashMap::new();
        for span in &new_spans {
            if !trace_cache.contains_key(&span.trace_id) {
                let looked_up =
                    lookup_trace_stamp_pg(&tx, &scopes_stmt, &teams_stmt, &span.trace_id).await?;
                trace_cache.insert(span.trace_id.clone(), looked_up);
            }
        }

        // 4. Reserve all ingest_seq values in one statement right before inserts (C45).
        let start_seq = reserve_ingest_seq_batch_pg(&tx, &seq_stmt, new_spans.len()).await?;

        let mut inserted = 0usize;
        for (idx, mut span) in new_spans.into_iter().enumerate() {
            let seq = start_seq + idx as i64;
            let existing_stamp = trace_cache
                .get(&span.trace_id)
                .cloned()
                .unwrap_or(TraceStampLookup::None);
            let decision = decide_span_stamp(&existing_stamp, &mut span);
            if let Some(reason) = decision.conflict_reason {
                tracing::warn!(
                    event = "telemetry_span_trace_stamp_conflict",
                    trace_id = %span.trace_id,
                    "{reason}"
                );
            }

            let attrs_json = serde_json::to_string(&span.attributes)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let events_json = serde_json::to_string(&span.events)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let resource_json = serde_json::to_string(&span.resource)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let visibility = span.visibility_scope.as_str();

            let changed = tx
                .execute(
                    &insert_stmt,
                    &[
                        &span.span_row_id,
                        &seq,
                        &span.trace_id,
                        &span.span_id,
                        &span.parent_span_id,
                        &span.service_name,
                        &span.scope_name,
                        &span.name,
                        &span.kind,
                        &span.start_time_unix_nano,
                        &span.end_time_unix_nano,
                        &span.duration_ms,
                        &span.status_code,
                        &span.status_message,
                        &span.created_at,
                        &span.team_id,
                        &span.owner_canonical_user_id,
                        &visibility,
                        &span.top_level_task_id,
                        &span.task_id,
                        &span.agent_id,
                        &attrs_json,
                        &events_json,
                        &resource_json,
                    ],
                )
                .await
                .map_err(map_pg_err)?;

            if changed > 0 {
                inserted += 1;
                let mut final_cache_state = decision.next_cache_state;
                let mut backfill_team = decision.backfill_team_id;

                if decision.propagate_retroactively {
                    let earliest_waiting = if span.team_id.is_none() {
                        tx.query_opt(&earliest_waiting_stmt, &[&span.trace_id])
                            .await
                            .map_err(map_pg_err)?
                            .and_then(|r| r.try_get::<_, Option<String>>(0).ok().flatten())
                    } else {
                        None
                    };
                    let plan = plan_retroactive_update(&span, earliest_waiting);
                    tx.execute(
                        &retro_stmt,
                        &[
                            &visibility,
                            &span.owner_canonical_user_id,
                            &plan.effective_team,
                            &span.trace_id,
                        ],
                    )
                    .await
                    .map_err(map_pg_err)?;
                    if let Some(team) = plan.backfill_wrapper_team {
                        backfill_team = Some(team);
                    }
                    if let Some(next_state) = plan.next_cache_state {
                        final_cache_state = next_state;
                    }
                }

                if let Some(team) = backfill_team {
                    tx.execute(&backfill_stmt, &[&team, &span.trace_id])
                        .await
                        .map_err(map_pg_err)?;
                }

                trace_cache.insert(span.trace_id.clone(), final_cache_state);
            }
        }
        tx.commit().await.map_err(map_pg_err)?;
        Ok(inserted)
    }

    pub async fn list_turns(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetryTurnRecord>, StorageError> {
        let client = self.get_client().await?;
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
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;
        apply_pg_visibility_filter(&mut sql, &mut params, &mut idx, &filter.visibility);
        if let Some(v) = filter.team_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.since.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND created_at >= ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.until.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND created_at <= ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(seq) = filter.through_sequence {
            sql.push_str(&format!(" AND COALESCE(ingest_seq, 0) <= ${idx}"));
            params.push(Box::new(seq));
            idx += 1;
        }
        if let Some(v) = filter.task_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND task_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.top_level_task_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND top_level_task_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.conversation_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND conversation_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.agent_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND agent_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.named_agent_type.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND named_agent_type = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.provider.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND provider = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.model_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND model_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.trace_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND trace_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        sql.push_str(&format!(
            " ORDER BY created_at DESC, ingest_seq DESC LIMIT ${idx}"
        ));
        params.push(Box::new(filter.limit.clamp(1, 10_000) as i64));

        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let rows = client.query(&sql, &refs).await.map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let vis_raw: String = row.try_get(5).map_err(map_pg_err)?;
            let usage_raw: String = row.try_get(17).map_err(map_pg_err)?;
            let failover_int: i32 = row.try_get(28).map_err(map_pg_err)?;
            let meta_raw: String = row.try_get(36).map_err(map_pg_err)?;
            let metadata = serde_json::from_str::<Value>(&meta_raw)
                .unwrap_or_else(|_| Value::Object(Map::new()));
            out.push(TelemetryTurnRecord {
                turn_id: row.try_get(0).map_err(map_pg_err)?,
                ingest_seq: Some(row.try_get(1).map_err(map_pg_err)?),
                created_at: row.try_get(2).map_err(map_pg_err)?,
                team_id: row.try_get(3).map_err(map_pg_err)?,
                owner_canonical_user_id: row.try_get(4).map_err(map_pg_err)?,
                visibility_scope: VisibilityScope::from_db_str(&vis_raw),
                conversation_id: row.try_get(6).map_err(map_pg_err)?,
                top_level_task_id: row.try_get(7).map_err(map_pg_err)?,
                task_id: row.try_get(8).map_err(map_pg_err)?,
                parent_task_id: row.try_get(9).map_err(map_pg_err)?,
                objective_id: row.try_get(10).map_err(map_pg_err)?,
                schedule_id: row.try_get(11).map_err(map_pg_err)?,
                agent_id: row.try_get(12).map_err(map_pg_err)?,
                agent_name: row.try_get(13).map_err(map_pg_err)?,
                named_agent_type: row.try_get(14).map_err(map_pg_err)?,
                provider: row.try_get(15).map_err(map_pg_err)?,
                model_id: row.try_get(16).map_err(map_pg_err)?,
                usage_status: UsageStatus::from_db_str(&usage_raw),
                input_tokens: row.try_get(18).map_err(map_pg_err)?,
                output_tokens: row.try_get(19).map_err(map_pg_err)?,
                total_tokens: row.try_get(20).map_err(map_pg_err)?,
                cache_read_tokens: row.try_get(21).map_err(map_pg_err)?,
                cache_write_tokens: row.try_get(22).map_err(map_pg_err)?,
                reasoning_tokens: row.try_get(23).map_err(map_pg_err)?,
                latency_ms: row.try_get(24).map_err(map_pg_err)?,
                first_token_ms: row.try_get(25).map_err(map_pg_err)?,
                cycle_count: row.try_get(26).map_err(map_pg_err)?,
                tool_call_count: row.try_get(27).map_err(map_pg_err)?,
                failover_occurred: failover_int != 0,
                failover_from_model: row.try_get(29).map_err(map_pg_err)?,
                failover_to_model: row.try_get(30).map_err(map_pg_err)?,
                failover_reason: row.try_get(31).map_err(map_pg_err)?,
                outcome: row.try_get(32).map_err(map_pg_err)?,
                error_kind: row.try_get(33).map_err(map_pg_err)?,
                trace_id: row.try_get(34).map_err(map_pg_err)?,
                span_id: row.try_get(35).map_err(map_pg_err)?,
                metadata,
            });
        }
        Ok(out)
    }

    pub async fn list_actions(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetryActionEvent>, StorageError> {
        let client = self.get_client().await?;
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
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;
        apply_pg_visibility_filter(&mut sql, &mut params, &mut idx, &filter.visibility);
        if let Some(v) = filter.team_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.since.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND created_at >= ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.until.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND created_at <= ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(seq) = filter.through_sequence {
            sql.push_str(&format!(" AND COALESCE(ingest_seq, 0) <= ${idx}"));
            params.push(Box::new(seq));
            idx += 1;
        }
        if let Some(v) = filter.task_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND task_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.top_level_task_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND top_level_task_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.conversation_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND conversation_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.agent_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND agent_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.named_agent_type.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND named_agent_type = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.tool_name.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND tool_name = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.trace_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND trace_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        sql.push_str(&format!(
            " ORDER BY created_at DESC, ingest_seq DESC LIMIT ${idx}"
        ));
        params.push(Box::new(filter.limit.clamp(1, 10_000) as i64));

        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let rows = client.query(&sql, &refs).await.map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let vis_raw: String = row.try_get(8).map_err(map_pg_err)?;
            let phase_raw: String = row.try_get(20).map_err(map_pg_err)?;
            let attempt_raw: i32 = row.try_get(25).map_err(map_pg_err)?;
            let redaction_raw: i32 = row.try_get(32).map_err(map_pg_err)?;
            let meta_raw: String = row.try_get(35).map_err(map_pg_err)?;
            let metadata = serde_json::from_str::<Value>(&meta_raw)
                .unwrap_or_else(|_| Value::Object(Map::new()));
            out.push(TelemetryActionEvent {
                action_event_id: row.try_get(0).map_err(map_pg_err)?,
                action_id: row.try_get(1).map_err(map_pg_err)?,
                raw_tool_use_id: row.try_get(2).map_err(map_pg_err)?,
                input_fingerprint: row.try_get(3).map_err(map_pg_err)?,
                ingest_seq: Some(row.try_get(4).map_err(map_pg_err)?),
                created_at: row.try_get(5).map_err(map_pg_err)?,
                team_id: row.try_get(6).map_err(map_pg_err)?,
                owner_canonical_user_id: row.try_get(7).map_err(map_pg_err)?,
                visibility_scope: VisibilityScope::from_db_str(&vis_raw),
                conversation_id: row.try_get(9).map_err(map_pg_err)?,
                top_level_task_id: row.try_get(10).map_err(map_pg_err)?,
                task_id: row.try_get(11).map_err(map_pg_err)?,
                parent_task_id: row.try_get(12).map_err(map_pg_err)?,
                objective_id: row.try_get(13).map_err(map_pg_err)?,
                agent_id: row.try_get(14).map_err(map_pg_err)?,
                agent_name: row.try_get(15).map_err(map_pg_err)?,
                named_agent_type: row.try_get(16).map_err(map_pg_err)?,
                tool_name: row.try_get(17).map_err(map_pg_err)?,
                catalog_tool_id: row.try_get(18).map_err(map_pg_err)?,
                operation_name: row.try_get(19).map_err(map_pg_err)?,
                phase: ActionPhase::from_db_str(&phase_raw).unwrap_or(ActionPhase::Proposed),
                status: row.try_get(21).map_err(map_pg_err)?,
                duration_ms: row.try_get(22).map_err(map_pg_err)?,
                error_kind: row.try_get(23).map_err(map_pg_err)?,
                denial_reason: row.try_get(24).map_err(map_pg_err)?,
                attempt_number: attempt_raw.max(1) as u32,
                redacted_input_preview: row.try_get(26).map_err(map_pg_err)?,
                redacted_output_preview: row.try_get(27).map_err(map_pg_err)?,
                debug_input_preview: row.try_get(28).map_err(map_pg_err)?,
                debug_output_preview: row.try_get(29).map_err(map_pg_err)?,
                input_bytes: row.try_get(30).map_err(map_pg_err)?,
                output_bytes: row.try_get(31).map_err(map_pg_err)?,
                redaction_applied: redaction_raw != 0,
                trace_id: row.try_get(33).map_err(map_pg_err)?,
                span_id: row.try_get(34).map_err(map_pg_err)?,
                metadata,
            });
        }
        Ok(out)
    }

    pub async fn list_spans(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<Vec<TelemetrySpan>, StorageError> {
        let client = self.get_client().await?;
        let mut sql = String::from(
            "SELECT span_row_id, ingest_seq, trace_id, span_id, parent_span_id,
                    service_name, scope_name, name, kind, start_time_unix_nano,
                    end_time_unix_nano, duration_ms, status_code, status_message,
                    created_at, team_id, owner_canonical_user_id, visibility_scope,
                    top_level_task_id, task_id, agent_id, attributes_json, events_json,
                    resource_json
             FROM telemetry_spans WHERE 1=1",
        );
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;
        apply_pg_visibility_filter(&mut sql, &mut params, &mut idx, &filter.visibility);
        if let Some(v) = filter.team_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.since.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND created_at >= ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.until.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND created_at <= ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(seq) = filter.through_sequence {
            sql.push_str(&format!(" AND COALESCE(ingest_seq, 0) <= ${idx}"));
            params.push(Box::new(seq));
            idx += 1;
        }
        if let Some(v) = filter.task_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND task_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.top_level_task_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND top_level_task_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.agent_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND agent_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        if let Some(v) = filter.trace_id.filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND trace_id = ${idx}"));
            params.push(Box::new(v));
            idx += 1;
        }
        sql.push_str(&format!(
            " ORDER BY created_at DESC, start_time_unix_nano DESC LIMIT ${idx}"
        ));
        params.push(Box::new(filter.limit.clamp(1, 10_000) as i64));

        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let rows = client.query(&sql, &refs).await.map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let span_row_id: String = row.try_get(0).map_err(map_pg_err)?;
            let vis_raw: String = row.try_get(17).map_err(map_pg_err)?;
            let attrs_raw: String = row.try_get(21).map_err(map_pg_err)?;
            let events_raw: String = row.try_get(22).map_err(map_pg_err)?;
            let res_raw: String = row.try_get(23).map_err(map_pg_err)?;
            let (attributes, events, resource, _) =
                parse_span_json_fields(&span_row_id, &attrs_raw, &events_raw, &res_raw);
            out.push(TelemetrySpan {
                span_row_id,
                ingest_seq: Some(row.try_get(1).map_err(map_pg_err)?),
                trace_id: row.try_get(2).map_err(map_pg_err)?,
                span_id: row.try_get(3).map_err(map_pg_err)?,
                parent_span_id: row.try_get(4).map_err(map_pg_err)?,
                service_name: row.try_get(5).map_err(map_pg_err)?,
                scope_name: row.try_get(6).map_err(map_pg_err)?,
                name: row.try_get(7).map_err(map_pg_err)?,
                kind: row.try_get(8).map_err(map_pg_err)?,
                start_time_unix_nano: row.try_get(9).map_err(map_pg_err)?,
                end_time_unix_nano: row.try_get(10).map_err(map_pg_err)?,
                duration_ms: row.try_get(11).map_err(map_pg_err)?,
                status_code: row.try_get(12).map_err(map_pg_err)?,
                status_message: row.try_get(13).map_err(map_pg_err)?,
                created_at: row.try_get(14).map_err(map_pg_err)?,
                team_id: row.try_get(15).map_err(map_pg_err)?,
                owner_canonical_user_id: row.try_get(16).map_err(map_pg_err)?,
                visibility_scope: VisibilityScope::from_db_str(&vis_raw),
                top_level_task_id: row.try_get(18).map_err(map_pg_err)?,
                task_id: row.try_get(19).map_err(map_pg_err)?,
                agent_id: row.try_get(20).map_err(map_pg_err)?,
                attributes,
                events,
                resource,
            });
        }
        Ok(out)
    }

    pub async fn table_row_counts(&self) -> Result<TableRowCounts, StorageError> {
        let client = self.get_client().await?;
        let row = client
            .query_one(
                "SELECT \
                    (SELECT COUNT(*) FROM activity_events), \
                    (SELECT COUNT(*) FROM telemetry_turns), \
                    (SELECT COUNT(*) FROM telemetry_actions), \
                    (SELECT COUNT(*) FROM telemetry_spans), \
                    (SELECT COUNT(*) FROM telemetry_scopes), \
                    COALESCE((SELECT current_seq FROM telemetry_seq WHERE id = 1), 0)",
                &[],
            )
            .await
            .map_err(map_pg_err)?;
        Ok(TableRowCounts {
            activity_events: row.try_get(0).map_err(map_pg_err)?,
            telemetry_turns: row.try_get(1).map_err(map_pg_err)?,
            telemetry_actions: row.try_get(2).map_err(map_pg_err)?,
            telemetry_spans: row.try_get(3).map_err(map_pg_err)?,
            telemetry_scopes: row.try_get(4).map_err(map_pg_err)?,
            current_seq: row.try_get(5).map_err(map_pg_err)?,
            estimated: false,
        })
    }

    /// Fast `pg_class.reltuples` row estimates for HTTP `doctor` so large tables never time out (C99).
    pub async fn estimated_table_row_counts(&self) -> Result<TableRowCounts, StorageError> {
        let client = self.get_client().await?;
        let row = client
            .query_one(
                "SELECT \
                    GREATEST(COALESCE((SELECT reltuples::BIGINT FROM pg_class WHERE oid = to_regclass('activity_events')), 0), 0), \
                    GREATEST(COALESCE((SELECT reltuples::BIGINT FROM pg_class WHERE oid = to_regclass('telemetry_turns')), 0), 0), \
                    GREATEST(COALESCE((SELECT reltuples::BIGINT FROM pg_class WHERE oid = to_regclass('telemetry_actions')), 0), 0), \
                    GREATEST(COALESCE((SELECT reltuples::BIGINT FROM pg_class WHERE oid = to_regclass('telemetry_spans')), 0), 0), \
                    GREATEST(COALESCE((SELECT reltuples::BIGINT FROM pg_class WHERE oid = to_regclass('telemetry_scopes')), 0), 0), \
                    COALESCE((SELECT current_seq FROM telemetry_seq WHERE id = 1), 0)",
                &[],
            )
            .await
            .map_err(map_pg_err)?;
        Ok(TableRowCounts {
            activity_events: row.try_get(0).map_err(map_pg_err)?,
            telemetry_turns: row.try_get(1).map_err(map_pg_err)?,
            telemetry_actions: row.try_get(2).map_err(map_pg_err)?,
            telemetry_spans: row.try_get(3).map_err(map_pg_err)?,
            telemetry_scopes: row.try_get(4).map_err(map_pg_err)?,
            current_seq: row.try_get(5).map_err(map_pg_err)?,
            estimated: true,
        })
    }

    pub async fn oldest_row_timestamp_for_team(
        &self,
        table: RetentionTable,
        team_id: Option<String>,
        since: Option<String>,
    ) -> Result<Option<String>, StorageError> {
        let client = self.get_client().await?;
        let tbl = table.table_name();
        let team = team_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let since_clean = since
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut sql = format!("SELECT MIN(created_at) FROM {tbl} WHERE 1=1");
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;
        if let Some(tid) = team {
            sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(tid));
            idx += 1;
        }
        if let Some(s) = since_clean {
            sql.push_str(&format!(" AND created_at >= ${idx}"));
            params.push(Box::new(s));
        }
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let row = client.query_one(&sql, &refs).await.map_err(map_pg_err)?;
        row.try_get(0).map_err(map_pg_err)
    }

    pub async fn list_actions_grouped(
        &self,
        filter: TelemetryQueryFilter,
        max_actions: usize,
    ) -> Result<Vec<TelemetryActionEvent>, StorageError> {
        let client = self.get_client().await?;
        let cap = max_actions.clamp(1, 5_000) as i64;
        let mut id_sql = String::from("SELECT action_id FROM telemetry_actions WHERE 1=1");
        let mut id_params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;
        append_pg_action_filters(&mut id_sql, &mut id_params, &mut idx, &filter);
        id_sql.push_str(&format!(
            " GROUP BY action_id ORDER BY MAX(created_at) DESC, MAX(ingest_seq) DESC LIMIT ${idx}"
        ));
        id_params.push(Box::new(cap));

        let id_refs: Vec<&(dyn ToSql + Sync)> = id_params
            .iter()
            .map(|b| &**b as &(dyn ToSql + Sync))
            .collect();
        let id_rows = client.query(&id_sql, &id_refs).await.map_err(map_pg_err)?;
        let mut action_ids = Vec::with_capacity(id_rows.len());
        for r in &id_rows {
            action_ids.push(r.try_get::<_, String>(0).map_err(map_pg_err)?);
        }
        if action_ids.is_empty() {
            return Ok(Vec::new());
        }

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
             FROM telemetry_actions
             WHERE action_id = ANY($1)",
        );
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = vec![Box::new(action_ids)];
        let mut p_idx = 2usize;
        apply_pg_visibility_filter(&mut sql, &mut params, &mut p_idx, &filter.visibility);
        // C102: Enforce team_id on the second query too so colliding action_ids across
        // teams sharing a database never merge into another team's correlated action.
        if let Some(tid) = filter.team_id.as_deref().filter(|s| !s.is_empty()) {
            sql.push_str(&format!(" AND team_id = ${p_idx}"));
            params.push(Box::new(tid.to_string()));
            p_idx += 1;
        }
        if let Some(seq) = filter.through_sequence {
            sql.push_str(&format!(" AND COALESCE(ingest_seq, 0) <= ${p_idx}"));
            params.push(Box::new(seq));
        }
        sql.push_str(" ORDER BY created_at ASC, ingest_seq ASC");

        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let rows = client.query(&sql, &refs).await.map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            out.push(row_to_pg_action(row)?);
        }
        Ok(out)
    }

    pub async fn aggregate_turn_usage_sql(
        &self,
        filter: TelemetryQueryFilter,
        group_by: UsageGroupBy,
    ) -> Result<SqlUsageAggregation, StorageError> {
        let client = self.get_client().await?;
        let group_expr = pg_usage_group_expr(group_by);
        let mut where_clause = String::from(" WHERE 1=1");
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;
        append_pg_turn_filters(&mut where_clause, &mut params, &mut idx, &filter);
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();

        let group_sql = format!(
            "SELECT {group_expr} AS gkey,
                    MIN(provider) AS provider,
                    MIN(model_id) AS model_id,
                    COUNT(*)::BIGINT AS turn_count,
                    COALESCE(SUM(CASE WHEN usage_status = 'observed' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN usage_status = 'partial' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN usage_status = 'missing' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(COALESCE(input_tokens, 0)), 0)::BIGINT,
                    COALESCE(SUM(COALESCE(output_tokens, 0)), 0)::BIGINT,
                    COALESCE(SUM(COALESCE(total_tokens, COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0))), 0)::BIGINT,
                    COALESCE(SUM(COALESCE(cache_read_tokens, 0)), 0)::BIGINT,
                    COALESCE(SUM(COALESCE(cache_write_tokens, 0)), 0)::BIGINT,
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
                    END), 0)::BIGINT,
                    COALESCE(SUM(COALESCE(reasoning_tokens, 0)), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN failover_occurred != 0 THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN outcome = 'failed' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN outcome = 'paused' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN outcome = 'cancelled' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(COALESCE(tool_call_count, 0)), 0)::BIGINT,
                    COALESCE(SUM(COALESCE(cycle_count, 0)), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN cycle_count IS NOT NULL THEN 1 ELSE 0 END), 0)::BIGINT,
                    MAX(latency_ms)
             FROM telemetry_turns{where_clause}
             GROUP BY gkey"
        );
        let group_rows = client.query(&group_sql, &refs).await.map_err(map_pg_err)?;
        let mut groups = Vec::with_capacity(group_rows.len());
        for row in &group_rows {
            groups.push(SqlUsageGroupRow {
                group_key: row.try_get(0).map_err(map_pg_err)?,
                provider: row.try_get(1).map_err(map_pg_err)?,
                model_id: row.try_get(2).map_err(map_pg_err)?,
                turn_count: row.try_get::<_, i64>(3).map_err(map_pg_err)?.max(0) as u64,
                observed_turns: row.try_get::<_, i64>(4).map_err(map_pg_err)?.max(0) as u64,
                partial_turns: row.try_get::<_, i64>(5).map_err(map_pg_err)?.max(0) as u64,
                missing_turns: row.try_get::<_, i64>(6).map_err(map_pg_err)?.max(0) as u64,
                input_tokens: row.try_get(7).map_err(map_pg_err)?,
                output_tokens: row.try_get(8).map_err(map_pg_err)?,
                total_tokens: row.try_get(9).map_err(map_pg_err)?,
                cache_read_tokens: row.try_get(10).map_err(map_pg_err)?,
                cache_write_tokens: row.try_get(11).map_err(map_pg_err)?,
                cache_effective_input_tokens: row.try_get(12).map_err(map_pg_err)?,
                reasoning_tokens: row.try_get(13).map_err(map_pg_err)?,
                failover_count: row.try_get::<_, i64>(14).map_err(map_pg_err)?.max(0) as u64,
                failed_turns: row.try_get::<_, i64>(15).map_err(map_pg_err)?.max(0) as u64,
                paused_turns: row.try_get::<_, i64>(16).map_err(map_pg_err)?.max(0) as u64,
                cancelled_turns: row.try_get::<_, i64>(17).map_err(map_pg_err)?.max(0) as u64,
                total_tool_calls: row.try_get(18).map_err(map_pg_err)?,
                cycle_sum: row.try_get(19).map_err(map_pg_err)?,
                cycle_samples: row.try_get::<_, i64>(20).map_err(map_pg_err)?.max(0) as u64,
                latency_max_ms: row.try_get(21).map_err(map_pg_err)?,
            });
        }

        let distinct_sql = format!(
            "SELECT COUNT(DISTINCT COALESCE(NULLIF(top_level_task_id, ''), NULLIF(task_id, '')))::BIGINT,
                    COUNT(DISTINCT NULLIF(agent_id, ''))::BIGINT,
                    COUNT(DISTINCT NULLIF(trace_id, ''))::BIGINT
             FROM telemetry_turns{where_clause}"
        );
        let d_row = client
            .query_one(&distinct_sql, &refs)
            .await
            .map_err(map_pg_err)?;
        let distinct_tasks = d_row.try_get::<_, i64>(0).map_err(map_pg_err)?.max(0) as u64;
        let distinct_agents = d_row.try_get::<_, i64>(1).map_err(map_pg_err)?.max(0) as u64;
        let distinct_traces = d_row.try_get::<_, i64>(2).map_err(map_pg_err)?.max(0) as u64;

        let fo_sql = format!(
            "SELECT COALESCE(NULLIF(failover_from_model, ''), 'unknown') AS f_from,
                    COALESCE(NULLIF(failover_to_model, ''), NULLIF(model_id, ''), 'unknown') AS f_to,
                    COUNT(*)::BIGINT
             FROM telemetry_turns{where_clause} AND failover_occurred != 0
             GROUP BY f_from, f_to
             ORDER BY COUNT(*) DESC, f_from ASC, f_to ASC"
        );
        let fo_rows = client.query(&fo_sql, &refs).await.map_err(map_pg_err)?;
        let mut failover_pairs = Vec::with_capacity(fo_rows.len());
        for row in &fo_rows {
            failover_pairs.push(SqlFailoverPair {
                from_model: row.try_get(0).map_err(map_pg_err)?,
                to_model: row.try_get(1).map_err(map_pg_err)?,
                count: row.try_get::<_, i64>(2).map_err(map_pg_err)?.max(0) as u64,
            });
        }

        Ok(SqlUsageAggregation {
            groups,
            failover_pairs,
            distinct_tasks,
            distinct_agents,
            distinct_traces,
        })
    }

    pub async fn aggregate_action_outcomes_sql(
        &self,
        filter: TelemetryQueryFilter,
        include_breakdowns: bool,
    ) -> Result<SqlActionAggregation, StorageError> {
        let client = self.get_client().await?;
        let mut where_clause = String::from(" WHERE 1=1");
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;
        append_pg_action_filters(&mut where_clause, &mut params, &mut idx, &filter);
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();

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
                    COUNT(*)::BIGINT,
                    COALESCE(SUM(CASE WHEN final_status = 'completed' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN final_status = 'failed' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN final_status = 'denied' THEN 1 ELSE 0 END), 0)::BIGINT,
                    COALESCE(SUM(CASE WHEN final_status = 'unresolved' THEN 1 ELSE 0 END), 0)::BIGINT
             FROM action_final
             GROUP BY tool_name
             ORDER BY COUNT(*) DESC, tool_name ASC"
        );
        let tool_rows = client.query(&tool_sql, &refs).await.map_err(map_pg_err)?;
        let mut tools = Vec::with_capacity(tool_rows.len());
        let mut total_actions = 0u64;
        let mut completed_actions = 0u64;
        let mut failed_actions = 0u64;
        let mut denied_actions = 0u64;
        let mut unresolved_actions = 0u64;
        for row in &tool_rows {
            let t = SqlToolOutcomeRow {
                tool_name: row.try_get(0).map_err(map_pg_err)?,
                catalog_tool_id: row.try_get(1).map_err(map_pg_err)?,
                calls: row.try_get::<_, i64>(2).map_err(map_pg_err)?.max(0) as u64,
                completed: row.try_get::<_, i64>(3).map_err(map_pg_err)?.max(0) as u64,
                failed: row.try_get::<_, i64>(4).map_err(map_pg_err)?.max(0) as u64,
                denied: row.try_get::<_, i64>(5).map_err(map_pg_err)?.max(0) as u64,
                unresolved: row.try_get::<_, i64>(6).map_err(map_pg_err)?.max(0) as u64,
            };
            total_actions += t.calls;
            completed_actions += t.completed;
            failed_actions += t.failed;
            denied_actions += t.denied;
            unresolved_actions += t.unresolved;
            tools.push(t);
        }

        // C104: Lightweight distinct-task/distinct-agent query (no redundant 4-CTE scan).
        let distinct_sql = format!(
            "SELECT COUNT(DISTINCT COALESCE(NULLIF(top_level_task_id, ''), NULLIF(task_id, '')))::BIGINT,
                    COUNT(DISTINCT NULLIF(agent_id, ''))::BIGINT
             FROM telemetry_actions{where_clause}"
        );
        let d_row = client
            .query_one(&distinct_sql, &refs)
            .await
            .map_err(map_pg_err)?;

        let (error_kinds, denial_ops) = if include_breakdowns {
            let err_sql = format!(
                "{cte}
                 SELECT tool_name, COALESCE(NULLIF(error_kind, ''), 'unknown_error') AS ek, COUNT(*)::BIGINT
                 FROM action_final
                 WHERE final_status = 'failed'
                 GROUP BY tool_name, ek
                 ORDER BY tool_name ASC, ek ASC"
            );
            let err_rows = client.query(&err_sql, &refs).await.map_err(map_pg_err)?;
            let mut error_kinds = Vec::with_capacity(err_rows.len());
            for row in &err_rows {
                error_kinds.push(SqlToolErrorKindRow {
                    tool_name: row.try_get(0).map_err(map_pg_err)?,
                    error_kind: row.try_get(1).map_err(map_pg_err)?,
                    count: row.try_get::<_, i64>(2).map_err(map_pg_err)?.max(0) as u64,
                });
            }

            let den_sql = format!(
                "{cte}
                 SELECT tool_name, COALESCE(NULLIF(operation_name, ''), 'unknown') AS op, COUNT(*)::BIGINT
                 FROM action_final
                 WHERE final_status = 'denied' AND operation_name IS NOT NULL AND operation_name != ''
                 GROUP BY tool_name, op
                 ORDER BY tool_name ASC, op ASC"
            );
            let den_rows = client.query(&den_sql, &refs).await.map_err(map_pg_err)?;
            let mut denial_ops = Vec::with_capacity(den_rows.len());
            for row in &den_rows {
                denial_ops.push(SqlToolDenialOpRow {
                    tool_name: row.try_get(0).map_err(map_pg_err)?,
                    operation_name: row.try_get(1).map_err(map_pg_err)?,
                    count: row.try_get::<_, i64>(2).map_err(map_pg_err)?.max(0) as u64,
                });
            }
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
            distinct_tasks: d_row.try_get::<_, i64>(0).map_err(map_pg_err)?.max(0) as u64,
            distinct_agents: d_row.try_get::<_, i64>(1).map_err(map_pg_err)?.max(0) as u64,
            tools,
            error_kinds,
            denial_ops,
        })
    }

    pub async fn aggregate_span_counts_sql(
        &self,
        filter: TelemetryQueryFilter,
    ) -> Result<SqlSpanCounts, StorageError> {
        let client = self.get_client().await?;
        let mut where_clause = String::from(" WHERE 1=1");
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;
        append_pg_span_filters(&mut where_clause, &mut params, &mut idx, &filter);
        let refs: Vec<&(dyn ToSql + Sync)> =
            params.iter().map(|b| &**b as &(dyn ToSql + Sync)).collect();
        let sql = format!(
            "SELECT COUNT(*)::BIGINT, COUNT(DISTINCT NULLIF(trace_id, ''))::BIGINT, COUNT(DISTINCT NULLIF(agent_id, ''))::BIGINT
             FROM telemetry_spans{where_clause}"
        );
        let row = client.query_one(&sql, &refs).await.map_err(map_pg_err)?;
        Ok(SqlSpanCounts {
            spans: row.try_get::<_, i64>(0).map_err(map_pg_err)?.max(0) as u64,
            distinct_traces: row.try_get::<_, i64>(1).map_err(map_pg_err)?.max(0) as u64,
            distinct_agents: row.try_get::<_, i64>(2).map_err(map_pg_err)?.max(0) as u64,
        })
    }

    pub async fn list_spans_for_trace(
        &self,
        trace_id: String,
    ) -> Result<Vec<TelemetrySpan>, StorageError> {
        let tid = trace_id.trim().to_string();
        if tid.is_empty() {
            return Ok(Vec::new());
        }
        let client = self.get_client().await?;
        let stmt = client
            .prepare_cached(
                "SELECT span_row_id, ingest_seq, trace_id, span_id, parent_span_id,
                        service_name, scope_name, name, kind, start_time_unix_nano,
                        end_time_unix_nano, duration_ms, status_code, status_message,
                        created_at, team_id, owner_canonical_user_id, visibility_scope,
                        top_level_task_id, task_id, agent_id, attributes_json, events_json,
                        resource_json
                 FROM telemetry_spans
                 WHERE trace_id = $1
                 ORDER BY start_time_unix_nano ASC, span_id ASC",
            )
            .await
            .map_err(map_pg_err)?;
        let rows = client.query(&stmt, &[&tid]).await.map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let span_row_id: String = row.try_get(0).map_err(map_pg_err)?;
            let vis_raw: String = row.try_get(17).map_err(map_pg_err)?;
            let attrs_raw: String = row.try_get(21).map_err(map_pg_err)?;
            let events_raw: String = row.try_get(22).map_err(map_pg_err)?;
            let res_raw: String = row.try_get(23).map_err(map_pg_err)?;
            let (attributes, events, resource, _) =
                parse_span_json_fields(&span_row_id, &attrs_raw, &events_raw, &res_raw);
            out.push(TelemetrySpan {
                span_row_id,
                ingest_seq: Some(row.try_get(1).map_err(map_pg_err)?),
                trace_id: row.try_get(2).map_err(map_pg_err)?,
                span_id: row.try_get(3).map_err(map_pg_err)?,
                parent_span_id: row.try_get(4).map_err(map_pg_err)?,
                service_name: row.try_get(5).map_err(map_pg_err)?,
                scope_name: row.try_get(6).map_err(map_pg_err)?,
                name: row.try_get(7).map_err(map_pg_err)?,
                kind: row.try_get(8).map_err(map_pg_err)?,
                start_time_unix_nano: row.try_get(9).map_err(map_pg_err)?,
                end_time_unix_nano: row.try_get(10).map_err(map_pg_err)?,
                duration_ms: row.try_get(11).map_err(map_pg_err)?,
                status_code: row.try_get(12).map_err(map_pg_err)?,
                status_message: row.try_get(13).map_err(map_pg_err)?,
                created_at: row.try_get(14).map_err(map_pg_err)?,
                team_id: row.try_get(15).map_err(map_pg_err)?,
                owner_canonical_user_id: row.try_get(16).map_err(map_pg_err)?,
                visibility_scope: VisibilityScope::from_db_str(&vis_raw),
                top_level_task_id: row.try_get(18).map_err(map_pg_err)?,
                task_id: row.try_get(19).map_err(map_pg_err)?,
                agent_id: row.try_get(20).map_err(map_pg_err)?,
                attributes,
                events,
                resource,
            });
        }
        Ok(out)
    }

    pub async fn current_max_seq(&self) -> Result<i64, StorageError> {
        let client = self.get_client().await?;
        let stmt = client
            .prepare_cached("SELECT COALESCE(MAX(current_seq), 0)::BIGINT FROM telemetry_seq")
            .await
            .map_err(map_pg_err)?;
        let row = client.query_one(&stmt, &[]).await.map_err(map_pg_err)?;
        row.try_get(0).map_err(map_pg_err)
    }

    pub async fn create_scope(
        &self,
        scope: TelemetryScope,
    ) -> Result<TelemetryScope, StorageError> {
        self.require_writable()?;
        if scope.scope_id.trim().is_empty() || scope.name.trim().is_empty() {
            return Err(StorageError::InvalidArgument(
                "scope_id and name must not be empty.".into(),
            ));
        }
        let client = self.get_client().await?;
        let stmt = client
            .prepare_cached(
                "INSERT INTO telemetry_scopes (
                    scope_id, name, description, created_at, created_by, team_id,
                    through_sequence, filters_json
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            )
            .await
            .map_err(map_pg_err)?;
        let filters_json = serde_json::to_string(&scope.filters)
            .map_err(|err| StorageError::Serialization(err.to_string()))?;
        client
            .execute(
                &stmt,
                &[
                    &scope.scope_id,
                    &scope.name,
                    &scope.description,
                    &scope.created_at,
                    &scope.created_by,
                    &scope.team_id,
                    &scope.through_sequence,
                    &filters_json,
                ],
            )
            .await
            .map_err(map_pg_err)?;
        Ok(scope)
    }

    pub async fn list_scopes(
        &self,
        team_id: Option<String>,
    ) -> Result<Vec<TelemetryScope>, StorageError> {
        let client = self.get_client().await?;
        let rows = match team_id {
            Some(team) => {
                let stmt = client
                    .prepare_cached(
                        "SELECT scope_id, name, description, created_at, created_by, team_id,
                                through_sequence, filters_json
                         FROM telemetry_scopes
                         WHERE team_id = $1
                         ORDER BY created_at DESC",
                    )
                    .await
                    .map_err(map_pg_err)?;
                client.query(&stmt, &[&team]).await.map_err(map_pg_err)?
            }
            None => {
                let stmt = client
                    .prepare_cached(
                        "SELECT scope_id, name, description, created_at, created_by, team_id,
                                through_sequence, filters_json
                         FROM telemetry_scopes
                         ORDER BY created_at DESC",
                    )
                    .await
                    .map_err(map_pg_err)?;
                client.query(&stmt, &[]).await.map_err(map_pg_err)?
            }
        };
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let filters_raw: String = row.try_get(7).map_err(map_pg_err)?;
            let filters: Value =
                serde_json::from_str(&filters_raw).unwrap_or_else(|_| Value::Object(Map::new()));
            out.push(TelemetryScope {
                scope_id: row.try_get(0).map_err(map_pg_err)?,
                name: row.try_get(1).map_err(map_pg_err)?,
                description: row.try_get(2).map_err(map_pg_err)?,
                created_at: row.try_get(3).map_err(map_pg_err)?,
                created_by: row.try_get(4).map_err(map_pg_err)?,
                team_id: row.try_get(5).map_err(map_pg_err)?,
                through_sequence: row.try_get(6).map_err(map_pg_err)?,
                filters,
            });
        }
        Ok(out)
    }

    pub async fn get_scope(
        &self,
        scope_id: String,
    ) -> Result<Option<TelemetryScope>, StorageError> {
        let client = self.get_client().await?;
        let stmt = client
            .prepare_cached(
                "SELECT scope_id, name, description, created_at, created_by, team_id,
                        through_sequence, filters_json
                 FROM telemetry_scopes
                 WHERE scope_id = $1",
            )
            .await
            .map_err(map_pg_err)?;
        let row = client
            .query_opt(&stmt, &[&scope_id])
            .await
            .map_err(map_pg_err)?;
        match row {
            Some(r) => {
                let filters_raw: String = r.try_get(7).map_err(map_pg_err)?;
                let filters: Value = serde_json::from_str(&filters_raw)
                    .unwrap_or_else(|_| Value::Object(Map::new()));
                Ok(Some(TelemetryScope {
                    scope_id: r.try_get(0).map_err(map_pg_err)?,
                    name: r.try_get(1).map_err(map_pg_err)?,
                    description: r.try_get(2).map_err(map_pg_err)?,
                    created_at: r.try_get(3).map_err(map_pg_err)?,
                    created_by: r.try_get(4).map_err(map_pg_err)?,
                    team_id: r.try_get(5).map_err(map_pg_err)?,
                    through_sequence: r.try_get(6).map_err(map_pg_err)?,
                    filters,
                }))
            }
            None => Ok(None),
        }
    }

    pub async fn online_backup(&self, _dest: &Path) -> Result<(), StorageError> {
        Err(StorageError::UnsupportedBackend(
            "Online SQLite backup is only supported for SQLite storage; use pg_dump or native PostgreSQL backups for PostgreSQL."
                .into(),
        ))
    }

    /// Try to acquire a non-blocking session-level advisory lock for single-flight retention
    /// scoped to the current PostgreSQL schema (C61c).
    /// Returns `Ok(None)` if another collector instance is already running retention.
    pub async fn try_acquire_retention_lock(
        &self,
    ) -> Result<Option<PostgresRetentionLockGuard>, StorageError> {
        self.require_writable()?;
        let client = self.get_client().await?;
        let row = client
            .query_one(SQL_ADVISORY_LOCK_TRY, &[&RETENTION_ADVISORY_LOCK_KEY])
            .await
            .map_err(map_pg_err)?;
        let acquired: bool = row.try_get(0).map_err(map_pg_err)?;
        if acquired {
            Ok(Some(PostgresRetentionLockGuard {
                client: Some(client),
            }))
        } else {
            Ok(None)
        }
    }

    pub async fn count_expired_rows(
        &self,
        table: RetentionTable,
        cutoff_iso: String,
    ) -> Result<usize, StorageError> {
        let tbl = table.table_name();
        let client = self.get_client().await?;
        let stmt = client
            .prepare_cached(&format!(
                "SELECT COUNT(*)::BIGINT FROM {tbl} WHERE created_at < $1"
            ))
            .await
            .map_err(map_pg_err)?;
        let row = client
            .query_one(&stmt, &[&cutoff_iso])
            .await
            .map_err(map_pg_err)?;
        let count: i64 = row.try_get(0).map_err(map_pg_err)?;
        Ok(count.max(0) as usize)
    }

    pub async fn oldest_row_timestamp(
        &self,
        table: RetentionTable,
    ) -> Result<Option<String>, StorageError> {
        let tbl = table.table_name();
        let client = self.get_client().await?;
        let stmt = client
            .prepare_cached(&format!("SELECT MIN(created_at) FROM {tbl}"))
            .await
            .map_err(map_pg_err)?;
        let row = client.query_one(&stmt, &[]).await.map_err(map_pg_err)?;
        let raw: Option<String> = row.try_get(0).map_err(map_pg_err)?;
        Ok(raw.and_then(|s| {
            let t = s.trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        }))
    }

    pub async fn fetch_expired_pks(
        &self,
        table: RetentionTable,
        cutoff_iso: String,
        limit: usize,
    ) -> Result<Vec<String>, StorageError> {
        let sql = table.fetch_expired_sql(SqlDialect::Postgres);
        let lim = limit.max(1) as i64;
        let client = self.get_client().await?;
        let stmt = client.prepare_cached(&sql).await.map_err(map_pg_err)?;
        let rows = client
            .query(&stmt, &[&cutoff_iso, &lim])
            .await
            .map_err(map_pg_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            out.push(r.try_get::<_, String>(0).map_err(map_pg_err)?);
        }
        Ok(out)
    }

    pub async fn delete_rows_by_pks(
        &self,
        table: RetentionTable,
        pks: Vec<String>,
    ) -> Result<usize, StorageError> {
        self.require_writable()?;
        if pks.is_empty() {
            return Ok(0);
        }
        let tbl = table.table_name();
        let pk = table.pk_column();
        let mut client = self.get_client().await?;
        let delete_stmt = client
            .prepare_cached(&format!("DELETE FROM {tbl} WHERE {pk} = ANY($1)"))
            .await
            .map_err(map_pg_err)?;
        let tx = begin_write_tx(&mut client).await?;
        // C61a: Keep the pool's 30s statement_timeout intact and cap lock waits at 5s so a
        // conflicting table/row lock never stalls the retention pass indefinitely.
        tx.batch_execute("SET LOCAL lock_timeout = '5s';")
            .await
            .map_err(map_pg_err)?;
        let changed = tx.execute(&delete_stmt, &[&pks]).await.map_err(|err| {
            if err
                .as_db_error()
                .is_some_and(|db| db.code().code() == "55P03")
            {
                StorageError::LockTimeout(format!(
                    "PostgreSQL lock timeout while deleting expired rows from {tbl}: {err}"
                ))
            } else {
                map_pg_err(err)
            }
        })?;
        tx.commit().await.map_err(map_pg_err)?;
        Ok(changed as usize)
    }
}

async fn fetch_existing_ids_pg(
    tx: &Transaction<'_>,
    stmt: &Statement,
    candidate_ids: &[String],
) -> Result<HashSet<String>, StorageError> {
    let rows = tx
        .query(stmt, &[&candidate_ids])
        .await
        .map_err(map_pg_err)?;
    let mut existing = HashSet::with_capacity(rows.len());
    for row in rows {
        let id: String = row.try_get(0).map_err(map_pg_err)?;
        existing.insert(id);
    }
    Ok(existing)
}

async fn reserve_ingest_seq_batch_pg(
    tx: &Transaction<'_>,
    stmt: &Statement,
    count: usize,
) -> Result<i64, StorageError> {
    let count_i64 = count as i64;
    let row = tx
        .query_one(stmt, &[&count_i64])
        .await
        .map_err(map_pg_err)?;
    let end_seq: i64 = row.try_get(0).map_err(map_pg_err)?;
    Ok(end_seq - count_i64 + 1)
}

async fn lookup_trace_stamp_pg(
    tx: &Transaction<'_>,
    scopes_stmt: &Statement,
    teams_stmt: &Statement,
    trace_id: &str,
) -> Result<TraceStampLookup, StorageError> {
    let scope_rows = tx
        .query(scopes_stmt, &[&trace_id])
        .await
        .map_err(map_pg_err)?;
    let (visibility, owner) = match scope_rows.len() {
        0 => return Ok(TraceStampLookup::None),
        1 => {
            let vis_raw: String = scope_rows[0].try_get(0).map_err(map_pg_err)?;
            let owner: Option<String> = scope_rows[0].try_get(1).map_err(map_pg_err)?;
            (VisibilityScope::from_db_str(&vis_raw), owner)
        }
        _ => return Ok(TraceStampLookup::Conflict),
    };

    let team_rows = tx
        .query(teams_stmt, &[&trace_id])
        .await
        .map_err(map_pg_err)?;
    match team_rows.len() {
        0 => Ok(TraceStampLookup::Unanimous(TraceStamp {
            visibility,
            owner,
            team_id: None,
        })),
        1 => {
            let team: String = team_rows[0].try_get(0).map_err(map_pg_err)?;
            Ok(TraceStampLookup::Unanimous(TraceStamp {
                visibility,
                owner,
                team_id: Some(team),
            }))
        }
        _ => Ok(TraceStampLookup::Conflict),
    }
}

async fn postgres_column_names(
    tx: &Transaction<'_>,
    table_name: &str,
) -> Result<HashSet<String>, StorageError> {
    let rows = tx
        .query(
            "SELECT attname FROM pg_attribute
             WHERE attrelid = to_regclass($1) AND attnum > 0 AND NOT attisdropped",
            &[&table_name],
        )
        .await
        .map_err(map_pg_err)?;
    let mut cols = HashSet::with_capacity(rows.len());
    for row in rows {
        let name: String = row.try_get(0).map_err(map_pg_err)?;
        cols.insert(name);
    }
    Ok(cols)
}

async fn ensure_activity_event_columns_pg(tx: &Transaction<'_>) -> Result<(), StorageError> {
    let existing_cols = postgres_column_names(tx, "activity_events").await?;
    for (col_name, col_type) in ACTIVITY_EVENT_COLUMNS {
        if !existing_cols.contains(*col_name) {
            tx.execute(
                &format!(
                    "ALTER TABLE activity_events ADD COLUMN IF NOT EXISTS {col_name} {col_type}"
                ),
                &[],
            )
            .await
            .map_err(map_pg_err)?;
            tracing::info!(
                event = "storage_column_added",
                backend = "Postgres",
                table = "activity_events",
                column = *col_name,
                "Added missing column to activity_events during PostgreSQL schema upgrade"
            );
        }
    }
    Ok(())
}

fn map_schema_lock_err(context: &str, err: tokio_postgres::Error) -> StorageError {
    if err
        .as_db_error()
        .is_some_and(|db| db.code().code() == "55P03")
    {
        StorageError::Unavailable(format!(
            "Timed out waiting for PostgreSQL lock during {context}; another session or upgrade is holding the lock. Retry once it finishes."
        ))
    } else {
        map_pg_err(err)
    }
}

async fn init_postgres_schema(client: &mut deadpool_postgres::Object) -> Result<(), StorageError> {
    init_postgres_schema_with_lock_timeout(client, "60s").await
}

async fn init_postgres_schema_with_lock_timeout(
    client: &mut deadpool_postgres::Object,
    lock_timeout: &str,
) -> Result<(), StorageError> {
    let started = Instant::now();
    let tx = begin_write_tx(client).await?;

    // C52/C56: Disable statement_timeout so large index builds never abort midway, while KEEPING
    // lock_timeout set for the entire setup transaction so an existing long transaction on
    // activity_events never stalls startup or queues live writers indefinitely.
    tx.batch_execute(&format!(
        "SET LOCAL statement_timeout = 0; SET LOCAL lock_timeout = '{lock_timeout}';"
    ))
    .await
    .map_err(map_pg_err)?;

    tx.execute(SQL_SCHEMA_SETUP_XACT_LOCK, &[&SCHEMA_SETUP_LOCK_KEY])
        .await
        .map_err(|err| map_schema_lock_err("schema setup advisory lock", err))?;

    // C42: On an existing 0.9/0.10 PostgreSQL database, activity_events already exists WITHOUT
    // `ingest_seq`. Add missing columns BEFORE running the canonical DDL batch so
    // `CREATE INDEX IF NOT EXISTS idx_activity_events_ingest_seq` never fails with 42703.
    let activity_table_exists: bool = tx
        .query_one("SELECT to_regclass('activity_events') IS NOT NULL", &[])
        .await
        .map_err(map_pg_err)?
        .try_get(0)
        .map_err(map_pg_err)?;
    // C56: Use planner catalog estimate (instant, zero table scan) instead of COUNT(*).
    let estimated_activity_rows: i64 = if activity_table_exists {
        tx.query_opt(
            "SELECT GREATEST(COALESCE(reltuples, 0), 0)::BIGINT
             FROM pg_class WHERE oid = to_regclass('activity_events')",
            &[],
        )
        .await
        .map_err(map_pg_err)?
        .and_then(|r| r.try_get::<_, i64>(0).ok())
        .unwrap_or(0)
    } else {
        0
    };
    tracing::info!(
        event = "schema_upgrade_started",
        backend = "Postgres",
        activity_table_exists = activity_table_exists,
        estimated_activity_rows = estimated_activity_rows,
        "Starting PostgreSQL telemetry schema setup/upgrade"
    );

    if activity_table_exists {
        ensure_activity_event_columns_pg(&tx)
            .await
            .map_err(|err| match err {
                StorageError::Unavailable(_) => StorageError::Unavailable(
                    "Timed out waiting for table lock on activity_events while adding missing columns; another session holds a lock."
                        .into(),
                ),
                other => other,
            })?;
    }

    tx.batch_execute(&canonical_schema_sql(SqlDialect::Postgres))
        .await
        .map_err(|err| map_schema_lock_err("telemetry table/index setup", err))?;

    ensure_activity_event_columns_pg(&tx).await?;

    tx.execute(
        "INSERT INTO telemetry_seq (id, current_seq) VALUES (1, 0) ON CONFLICT (id) DO NOTHING",
        &[],
    )
    .await
    .map_err(|err| map_schema_lock_err("telemetry_seq initialization", err))?;

    tx.execute(
        "UPDATE telemetry_seq
         SET current_seq = GREATEST(
             current_seq,
             COALESCE((SELECT MAX(ingest_seq) FROM activity_events), 0),
             COALESCE((SELECT MAX(ingest_seq) FROM telemetry_turns), 0),
             COALESCE((SELECT MAX(ingest_seq) FROM telemetry_actions), 0),
             COALESCE((SELECT MAX(ingest_seq) FROM telemetry_spans), 0)
         )
         WHERE id = 1",
        &[],
    )
    .await
    .map_err(|err| map_schema_lock_err("telemetry_seq watermark seeding", err))?;

    tx.commit().await.map_err(map_pg_err)?;
    tracing::info!(
        event = "schema_upgrade_finished",
        backend = "Postgres",
        estimated_activity_rows = estimated_activity_rows,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "Finished PostgreSQL telemetry schema setup/upgrade"
    );
    Ok(())
}

/// Expected tables, per-table columns, and indexes parsed directly from
/// `canonical_schema_sql(SqlDialect::Postgres)` so `is_postgres_schema_fully_ready` can NEVER drift
/// from the canonical DDL across releases (F15, C128).
struct CanonicalPostgresExpectations {
    tables: Vec<(String, Vec<String>)>,
    indexes: Vec<String>,
}

fn parse_canonical_postgres_expectations() -> CanonicalPostgresExpectations {
    let sql = canonical_schema_sql(SqlDialect::Postgres);
    let mut tables: Vec<(String, Vec<String>)> = Vec::new();
    let mut indexes: Vec<String> = Vec::new();
    let mut current_table: Option<(String, Vec<String>)> = None;

    for raw_line in sql.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with("--") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("CREATE TABLE IF NOT EXISTS ") {
            let name = rest
                .split(|c: char| c.is_whitespace() || c == '(')
                .next()
                .unwrap_or("")
                .trim();
            if !name.is_empty() {
                current_table = Some((name.to_string(), Vec::new()));
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("CREATE INDEX IF NOT EXISTS ") {
            let name = rest.split_whitespace().next().unwrap_or("").trim();
            if !name.is_empty() {
                indexes.push(name.to_string());
            }
            continue;
        }
        if let Some((tbl_name, mut cols)) = current_table.take() {
            if line.starts_with(");") {
                tables.push((tbl_name, cols));
            } else {
                let upper = line.to_ascii_uppercase();
                if !upper.starts_with("PRIMARY ")
                    && !upper.starts_with("UNIQUE ")
                    && !upper.starts_with("CHECK ")
                    && !upper.starts_with("CONSTRAINT ")
                    && !upper.starts_with("FOREIGN ")
                    && let Some(col_name) = line.split_whitespace().next()
                {
                    let cleaned = col_name.trim_matches('"').trim_end_matches(',');
                    if !cleaned.is_empty() {
                        cols.push(cleaned.to_string());
                    }
                }
                current_table = Some((tbl_name, cols));
            }
        }
    }
    CanonicalPostgresExpectations { tables, indexes }
}

/// Fast read-only check confirming every table, column, and index declared in
/// `canonical_schema_sql(SqlDialect::Postgres)` plus the `telemetry_seq` seed row already exist
/// (F15, C128). Takes zero DDL or SHARE locks.
async fn is_postgres_schema_fully_ready(
    client: &deadpool_postgres::Object,
) -> Result<bool, StorageError> {
    let expected = parse_canonical_postgres_expectations();
    if expected.tables.is_empty() || expected.indexes.is_empty() {
        return Ok(false);
    }
    for (table, expected_cols) in &expected.tables {
        let exists: bool = client
            .query_one("SELECT to_regclass($1) IS NOT NULL", &[table])
            .await
            .map_err(map_pg_err)?
            .try_get(0)
            .map_err(map_pg_err)?;
        if !exists {
            return Ok(false);
        }
        let cols: Vec<String> = client
            .query(
                "SELECT attname FROM pg_attribute
                 WHERE attrelid = to_regclass($1)
                   AND attnum > 0
                   AND NOT attisdropped",
                &[table],
            )
            .await
            .map_err(map_pg_err)?
            .into_iter()
            .map(|row| row.get::<_, String>(0))
            .collect();
        let existing_cols: HashSet<&str> = cols.iter().map(String::as_str).collect();
        for col in expected_cols {
            if !existing_cols.contains(col.as_str()) {
                return Ok(false);
            }
        }
    }
    for idx in &expected.indexes {
        let exists: bool = client
            .query_one("SELECT to_regclass($1) IS NOT NULL", &[idx])
            .await
            .map_err(map_pg_err)?
            .try_get(0)
            .map_err(map_pg_err)?;
        if !exists {
            return Ok(false);
        }
    }
    let has_seq_row = client
        .query_opt("SELECT 1 FROM telemetry_seq WHERE id = 1", &[])
        .await
        .map_err(map_pg_err)?
        .is_some();
    Ok(has_seq_row)
}

async fn verify_readonly_schema(client: &deadpool_postgres::Object) -> Result<(), StorageError> {
    let mut missing_tables = Vec::new();
    for table in REQUIRED_TELEMETRY_TABLES {
        let row = client
            .query_one("SELECT to_regclass($1) IS NOT NULL", &[table])
            .await
            .map_err(map_pg_err)?;
        let exists: bool = row.try_get(0).map_err(map_pg_err)?;
        if !exists {
            missing_tables.push(*table);
        }
    }
    if !missing_tables.is_empty() {
        return Err(StorageError::SchemaTooOld(format!(
            "Read-only open found missing tables ({}). Start ua-telemetry serve once to complete upgrade.",
            missing_tables.join(", ")
        )));
    }
    let has_ingest_seq = client
        .query_opt(
            "SELECT 1 FROM pg_attribute
             WHERE attrelid = to_regclass('activity_events')
               AND attname = 'ingest_seq'
               AND attnum > 0
               AND NOT attisdropped",
            &[],
        )
        .await
        .map_err(map_pg_err)?
        .is_some();
    if !has_ingest_seq {
        return Err(StorageError::SchemaTooOld(
            "activity_events is missing column ingest_seq. Start ua-telemetry serve once to complete upgrade."
                .into(),
        ));
    }
    Ok(())
}

fn pg_usage_group_expr(group_by: UsageGroupBy) -> &'static str {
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
        UsageGroupBy::Day => "SUBSTRING(created_at FROM 1 FOR 10)",
    }
}

fn append_pg_turn_filters(
    sql: &mut String,
    params: &mut Vec<Box<dyn ToSql + Sync + Send>>,
    idx: &mut usize,
    filter: &TelemetryQueryFilter,
) {
    apply_pg_visibility_filter(sql, params, idx, &filter.visibility);
    if let Some(v) = filter.team_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND team_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.since.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND created_at >= ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.until.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND created_at <= ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(seq) = filter.through_sequence {
        sql.push_str(&format!(" AND COALESCE(ingest_seq, 0) <= ${}", *idx));
        params.push(Box::new(seq));
        *idx += 1;
    }
    if let Some(v) = filter.task_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND task_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter
        .top_level_task_id
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        sql.push_str(&format!(" AND top_level_task_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.conversation_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND conversation_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.agent_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND agent_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.named_agent_type.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND named_agent_type = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.provider.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND provider = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.model_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND model_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.trace_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND trace_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
}

fn append_pg_action_filters(
    sql: &mut String,
    params: &mut Vec<Box<dyn ToSql + Sync + Send>>,
    idx: &mut usize,
    filter: &TelemetryQueryFilter,
) {
    apply_pg_visibility_filter(sql, params, idx, &filter.visibility);
    if let Some(v) = filter.team_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND team_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.since.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND created_at >= ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.until.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND created_at <= ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(seq) = filter.through_sequence {
        sql.push_str(&format!(" AND COALESCE(ingest_seq, 0) <= ${}", *idx));
        params.push(Box::new(seq));
        *idx += 1;
    }
    if let Some(v) = filter.task_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND task_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter
        .top_level_task_id
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        sql.push_str(&format!(" AND top_level_task_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.conversation_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND conversation_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.agent_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND agent_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.named_agent_type.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND named_agent_type = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.tool_name.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND tool_name = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.action_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND action_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.trace_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND trace_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
}

fn append_pg_span_filters(
    sql: &mut String,
    params: &mut Vec<Box<dyn ToSql + Sync + Send>>,
    idx: &mut usize,
    filter: &TelemetryQueryFilter,
) {
    apply_pg_visibility_filter(sql, params, idx, &filter.visibility);
    if let Some(v) = filter.team_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND team_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.since.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND created_at >= ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.until.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND created_at <= ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(seq) = filter.through_sequence {
        sql.push_str(&format!(" AND COALESCE(ingest_seq, 0) <= ${}", *idx));
        params.push(Box::new(seq));
        *idx += 1;
    }
    if let Some(v) = filter.task_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND task_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter
        .top_level_task_id
        .as_deref()
        .filter(|s| !s.is_empty())
    {
        sql.push_str(&format!(" AND top_level_task_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.agent_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND agent_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
    if let Some(v) = filter.trace_id.as_deref().filter(|s| !s.is_empty()) {
        sql.push_str(&format!(" AND trace_id = ${}", *idx));
        params.push(Box::new(v.to_string()));
        *idx += 1;
    }
}

fn row_to_pg_action(row: &tokio_postgres::Row) -> Result<TelemetryActionEvent, StorageError> {
    let vis_raw: String = row.try_get(8).map_err(map_pg_err)?;
    let phase_raw: String = row.try_get(20).map_err(map_pg_err)?;
    let attempt_raw: i32 = row.try_get(25).map_err(map_pg_err)?;
    let redaction_raw: i32 = row.try_get(32).map_err(map_pg_err)?;
    let meta_raw: String = row.try_get(35).map_err(map_pg_err)?;
    let metadata =
        serde_json::from_str::<Value>(&meta_raw).unwrap_or_else(|_| Value::Object(Map::new()));
    Ok(TelemetryActionEvent {
        action_event_id: row.try_get(0).map_err(map_pg_err)?,
        action_id: row.try_get(1).map_err(map_pg_err)?,
        raw_tool_use_id: row.try_get(2).map_err(map_pg_err)?,
        input_fingerprint: row.try_get(3).map_err(map_pg_err)?,
        ingest_seq: Some(row.try_get(4).map_err(map_pg_err)?),
        created_at: row.try_get(5).map_err(map_pg_err)?,
        team_id: row.try_get(6).map_err(map_pg_err)?,
        owner_canonical_user_id: row.try_get(7).map_err(map_pg_err)?,
        visibility_scope: VisibilityScope::from_db_str(&vis_raw),
        conversation_id: row.try_get(9).map_err(map_pg_err)?,
        top_level_task_id: row.try_get(10).map_err(map_pg_err)?,
        task_id: row.try_get(11).map_err(map_pg_err)?,
        parent_task_id: row.try_get(12).map_err(map_pg_err)?,
        objective_id: row.try_get(13).map_err(map_pg_err)?,
        agent_id: row.try_get(14).map_err(map_pg_err)?,
        agent_name: row.try_get(15).map_err(map_pg_err)?,
        named_agent_type: row.try_get(16).map_err(map_pg_err)?,
        tool_name: row.try_get(17).map_err(map_pg_err)?,
        catalog_tool_id: row.try_get(18).map_err(map_pg_err)?,
        operation_name: row.try_get(19).map_err(map_pg_err)?,
        phase: ActionPhase::from_db_str(&phase_raw).unwrap_or(ActionPhase::Proposed),
        status: row.try_get(21).map_err(map_pg_err)?,
        duration_ms: row.try_get(22).map_err(map_pg_err)?,
        error_kind: row.try_get(23).map_err(map_pg_err)?,
        denial_reason: row.try_get(24).map_err(map_pg_err)?,
        attempt_number: attempt_raw.max(1) as u32,
        redacted_input_preview: row.try_get(26).map_err(map_pg_err)?,
        redacted_output_preview: row.try_get(27).map_err(map_pg_err)?,
        debug_input_preview: row.try_get(28).map_err(map_pg_err)?,
        debug_output_preview: row.try_get(29).map_err(map_pg_err)?,
        input_bytes: row.try_get(30).map_err(map_pg_err)?,
        output_bytes: row.try_get(31).map_err(map_pg_err)?,
        redaction_applied: redaction_raw != 0,
        trace_id: row.try_get(33).map_err(map_pg_err)?,
        span_id: row.try_get(34).map_err(map_pg_err)?,
        metadata,
    })
}

fn apply_pg_visibility_filter(
    sql: &mut String,
    params: &mut Vec<Box<dyn ToSql + Sync + Send>>,
    idx: &mut usize,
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
            sql.push_str(&format!(
                " AND ((visibility_scope = 'person' AND owner_canonical_user_id = ${}) \
                 OR visibility_scope IN ('team', 'system'))",
                *idx
            ));
            params.push(Box::new(owner_canonical_user_id.clone()));
            *idx += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::Instant;
    use tempfile::NamedTempFile;

    #[test]
    fn parses_uri_and_keyword_postgres_dsns_with_tls_and_search_path() {
        let uri = "postgresql://ua_user:s%40cr%3At@db.example.internal:5433/ua_telemetry?sslmode=verify-full&sslrootcert=/etc/ssl/ca.pem&options=-c%20search_path%3Dua_team_a&connect_timeout=10&application_name=ua-collector&channel_binding=prefer&target_session_attrs=read-write";
        let parsed = parse_postgres_dsn(uri).unwrap();
        assert_eq!(parsed.host_display, "db.example.internal");
        assert_eq!(parsed.port, 5433);
        assert_eq!(parsed.dbname_display, "ua_telemetry");
        assert_eq!(parsed.ssl_mode, PostgresSslMode::VerifyFull);
        assert_eq!(parsed.ssl_root_cert.as_deref(), Some("/etc/ssl/ca.pem"));
        assert_eq!(parsed.connect_timeout_secs, 10);
        // C46/C51: Default statement_timeout + idle_in_transaction_session_timeout + keepalives.
        assert_eq!(
            parsed.options.as_deref(),
            Some(
                "-c search_path=ua_team_a -c statement_timeout=30000 -c idle_in_transaction_session_timeout=60000"
            )
        );
        assert_eq!(
            parsed.pg_config.get_keepalives_idle(),
            POSTGRES_KEEPALIVES_IDLE
        );
        assert_eq!(
            parsed.pg_config.get_keepalives_interval(),
            Some(POSTGRES_KEEPALIVES_INTERVAL)
        );
        assert_eq!(
            parsed.pg_config.get_keepalives_retries(),
            Some(POSTGRES_KEEPALIVES_RETRIES)
        );
        let target = parsed.redacted_target();
        assert_eq!(
            target,
            "postgres://db.example.internal:5433/ua_telemetry?sslmode=verify-full"
        );
        assert!(!target.contains("ua_user"));
        assert!(!target.contains("s@cr:t"));

        // Custom statement_timeout and idle_in_transaction_session_timeout are preserved (C46/C51).
        let custom_timeout = "postgres://localhost/ua?options=-c%20statement_timeout%3D5000%20-c%20idle_in_transaction_session_timeout%3D12000";
        let parsed_custom = parse_postgres_dsn(custom_timeout).unwrap();
        assert_eq!(
            parsed_custom.options.as_deref(),
            Some("-c statement_timeout=5000 -c idle_in_transaction_session_timeout=12000")
        );

        // Keyword/value form with escaped single quotes in password and spaces in options.
        let kw = "host=127.0.0.1 port=5432 user=ua password='my\\'secret' dbname=ua_db sslmode=verify-ca options='-c search_path=custom_schema'";
        let parsed_kw = parse_postgres_dsn(kw).unwrap();
        assert_eq!(parsed_kw.host_display, "127.0.0.1");
        assert_eq!(parsed_kw.port, 5432);
        assert_eq!(parsed_kw.dbname_display, "ua_db");
        assert_eq!(parsed_kw.ssl_mode, PostgresSslMode::VerifyCa);
        assert_eq!(
            parsed_kw.options.as_deref(),
            Some(
                "-c search_path=custom_schema -c statement_timeout=30000 -c idle_in_transaction_session_timeout=60000"
            )
        );

        // IPv6 URI form.
        let v6 = "postgres://[::1]:5434/testdb?sslmode=disable";
        let parsed_v6 = parse_postgres_dsn(v6).unwrap();
        assert_eq!(parsed_v6.host_display, "::1");
        assert_eq!(parsed_v6.port, 5434);
        assert_eq!(parsed_v6.ssl_mode, PostgresSslMode::Disable);
    }

    #[test]
    fn sslrootcert_system_defaults_to_verify_full_and_refuses_weaker_modes() {
        // C44: libpq 16+ rules: sslrootcert=system implies verify-full when sslmode is omitted.
        let parsed =
            parse_postgres_dsn("postgresql://ua@db.example/ua?sslrootcert=system").unwrap();
        assert_eq!(parsed.ssl_mode, PostgresSslMode::VerifyFull);

        let parsed_ca = parse_postgres_dsn(
            "postgresql://ua@db.example/ua?sslrootcert=SYSTEM&sslmode=verify-ca",
        )
        .unwrap();
        assert_eq!(parsed_ca.ssl_mode, PostgresSslMode::VerifyCa);

        for weak in ["disable", "allow", "prefer", "require"] {
            let err = parse_postgres_dsn(&format!(
                "postgresql://ua@db.example/ua?sslrootcert=system&sslmode={weak}"
            ))
            .unwrap_err();
            assert!(
                matches!(err, StorageError::InvalidArgument(_)),
                "expected refusal for sslrootcert=system with sslmode={weak}, got {err}"
            );
        }
    }

    #[test]
    fn refuses_unknown_dsn_settings_without_leaking_password() {
        let secret = "super-secret-password-999";
        let uri = format!(
            "postgres://ua:{secret}@localhost:5432/ua?sslmode=require&sslcert=/tmp/client.pem"
        );
        let err = parse_postgres_dsn(&uri).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("sslcert"), "expected unknown key name: {msg}");
        assert!(
            !msg.contains(secret),
            "error message must never contain password: {msg}"
        );
        assert!(
            !msg.contains("/tmp/client.pem"),
            "error message must not echo unknown setting value: {msg}"
        );

        let kw = format!("host=localhost password='{secret}' gssencmode=require");
        let err_kw = parse_postgres_dsn(&kw).unwrap_err();
        let msg_kw = err_kw.to_string();
        assert!(msg_kw.contains("gssencmode"));
        assert!(
            !msg_kw
                .to_ascii_lowercase()
                .contains(&secret.to_ascii_lowercase())
        );

        // C68 / C76: Mistyped URLs, unquoted passwords with spaces/'=', unknown query params,
        // and bad sslmode values must NEVER leak secrets in error output (case-insensitive check).
        let mixed_secret = "S3cretPw99Zz";
        for bad in [
            format!("postgresql//ua:{mixed_secret}@db.example.internal:5432/ua?sslmode=require"),
            format!(
                "postgresql+psycopg://ua:{mixed_secret}@db.example.internal:5432/ua?sslmode=require"
            ),
            format!(
                "\"postgresql://ua:{mixed_secret}@db.example.internal:5432/ua?sslmode=require\""
            ),
            format!("postgresql//ua:{mixed_secret}@db:5432/ua='unterminated"),
            format!("host=db user=ua password=ab {mixed_secret}=cd dbname=ua"),
            format!("postgresql://ua@db/ua?{mixed_secret}=1"),
            format!("postgresql://ua@db/ua?sslmode={mixed_secret}"),
        ] {
            let err = parse_postgres_dsn(&bad).unwrap_err();
            let msg = err.to_string();
            assert!(
                !msg.to_ascii_lowercase()
                    .contains(&mixed_secret.to_ascii_lowercase()),
                "mistyped DSN error leaked secret: {msg}"
            );
        }

        // C76(c): A valid keyword-form DSN whose password contains '://' must still parse cleanly.
        let kw_with_scheme =
            format!("host=127.0.0.1 port=5432 user=ua password=ab://{mixed_secret} dbname=ua");
        let parsed_kw = parse_postgres_dsn(&kw_with_scheme).unwrap();
        assert_eq!(parsed_kw.host_display, "127.0.0.1");
        assert_eq!(parsed_kw.dbname_display, "ua");
    }

    const TEST_CA_PEM: &str = "\
-----BEGIN CERTIFICATE-----
MIIBeTCCAR+gAwIBAgIURpViiWTMicD2mFw8YbjRkgZ6HxAwCgYIKoZIzj0EAwIw
KjEoMCYGA1UEAwwfdWEtdGVzdC1yb290LWNhLmV4YW1wbGUuaW52YWxpZDAeFw0y
NjEyMTQxNzI5NDlaFw0zNjEyMTIxNzI5NDlaMCoxKDAmBgNVBAMMH3VhLXRlc3Qt
cm9vdC1jYS5leGFtcGxlLmludmFsaWQwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNC
AAQQohS/sHcNdNgm8A0seBg5wRZto+9ewgf4xJ1TRbD+AW1EsK/ZppSw4oq4erN/
uhV+DjzDfSd+DlOMNeE265CloyMwITAPBgNVHRMBAf8EBTADAQH/MA4GA1UdDwEB
/wQEAwIBhjAKBggqhkjOPQQDAgNIADBFAiEArv/nuAWW85KkOvUuH08hevxHNb6o
ih02w8H7nrERiNQCIBOqWe/yu9S/tVhIXNwuHyT/NWWnmqPrO2Cw/RwCi+UM
-----END CERTIFICATE-----
";

    const TEST_SERVER_PEM: &str = "\
-----BEGIN CERTIFICATE-----
MIIBejCCASGgAwIBAgIUWCKCcaFhPQjVUVZGaNWkQVWyYcwwCgYIKoZIzj0EAwIw
KjEoMCYGA1UEAwwfdWEtdGVzdC1yb290LWNhLmV4YW1wbGUuaW52YWxpZDAeFw0y
NjEyMTQxNzI5NDlaFw0zNjEyMTIxNzI5NDlaMBQxEjAQBgNVBAMMCWxvY2FsaG9z
dDBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABER+ZI+Dqb3roByxCa9mmSXyIaOj
YF05U00ZJZDs879IwofzPBZWOr+TtBnzqaSS5jrQXV14dFOVmcObPsm8A/OjOzA5
MAwGA1UdEwEB/wQCMAAwEwYDVR0lBAwwCgYIKwYBBQUHAwEwFAYDVR0RBA0wC4IJ
bG9jYWxob3N0MAoGCCqGSM49BAMCA0cAMEQCIBp37PyofFGfwZQpkzjdtAEFf1eN
boEYQ2JVL3c7kk/QAiBKFP0DuHDvbIr/KB2Yq8JcC+7TO+c2nih1kY6TOVBdmw==
-----END CERTIFICATE-----
";

    const TEST_SELF_SIGNED_CA_SERVER_PEM: &str = "\
-----BEGIN CERTIFICATE-----
MIIBUzCB+aADAgECAhQRzhV8Yxg1DT1Ms83qYySiLiHZQTAKBggqhkjOPQQDAjAU
MRIwEAYDVQQDDAlsb2NhbGhvc3QwHhcNMjYxMjE0MTcyOTQ5WhcNMzYxMjEyMTcy
OTQ5WjAUMRIwEAYDVQQDDAlsb2NhbGhvc3QwWTATBgcqhkjOPQIBBggqhkjOPQMB
BwNCAAQVIARIB3kYCe61la254H73kh3yn0lO7pn4DSjsnOP+KgiYcxfOVQ0sXIgS
hHhaJ5gBhyyKhqmM1niXPVii6i4boykwJzAPBgNVHRMBAf8EBTADAQH/MBQGA1Ud
EQQNMAuCCWxvY2FsaG9zdDAKBggqhkjOPQQDAgNJADBGAiEAtFc2kLLdNxbDLyV6
uIg4L9M8AycLcgDU6QqHTckXonkCIQC5ljMUs59Qn2qbb8Qf3ZdEYN9PjxNhqVja
CduMkG80nQ==
-----END CERTIFICATE-----
";

    fn parse_single_pem_der(pem: &str) -> CertificateDer<'static> {
        let mut reader = BufReader::new(pem.as_bytes());
        CertificateDer::pem_reader_iter(&mut reader)
            .next()
            .unwrap()
            .unwrap()
    }

    #[test]
    fn f3_c127_encrypted_no_verify_verifier_verifies_v3_and_v1_signatures_and_rejects_tampering() {
        use base64::Engine as _;

        // Deterministic ECDSA P-256 certificate + valid signatures over `ua-tls12-test-msg` and
        // `ua-tls13-test-msg`. We test BOTH the original v3 cert AND a v1 cert built from the
        // exact same SPKI so rustls-webpki's EndEntityCert rejects v1 while our SPKI fallback
        // still cryptographically verifies the signature (and rejects 1-bit tampering).
        const V3_CERT_B64: &str = "MIIBXDCCAQGgAwIBAgIUCtcuVFQ285lLdj5d8Wspf7kQa6QwCgYIKoZIzj0EAwIwHDEaMBgGA1UEAwwRdjEtdGVzdC5sb2NhbGhvc3QwHhcNMjYxMjE2MTQ1ODIxWhcNMzYxMjEzMTQ1ODIxWjAcMRowGAYDVQQDDBF2MS10ZXN0LmxvY2FsaG9zdDBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABMq+ruFxYnlqFVPVGeiRVa1T04WfpHujxrNoulHrIPcxgc8CD1cktY2JvZONjodPApDP8D7nDCSPj+Rtxg9kw3+jITAfMB0GA1UdDgQWBBQPPMe11Uxcwl2vv4IjDpHV2mQlFDAKBggqhkjOPQQDAgNJADBGAiEAoNfrzLh+siglKkn+XDmJSPYreWhe0YSxy5XbDqHuGbkCIQDKiNAh68E+Rbdw/j6E5j5unkuMX3vhNtnDAvRxyphajQ==";
        const SIG12_HEX: &str = "304502202f7daf30686f694869d551735289f3f8b2cd04fc4de2941534a2233311844518022100a3acd0b86d098c5f42232c235c0d130cc1628778208aca8eb146aaddfd55729c";
        const SIG13_HEX: &str = "3046022100b4fad93cd4639aab0f4e7a8423f1dbd12dd0a36b9422612ee9ddcbdeae71721c022100a2e2fd806e558ffda62fe7d36119040ae392f1300e4290bb0f9d5c6ab38c1052";

        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        let algorithms = provider.signature_verification_algorithms;
        let v3_der_bytes = base64::engine::general_purpose::STANDARD
            .decode(V3_CERT_B64)
            .unwrap();
        let v3_der = CertificateDer::from(v3_der_bytes.clone());

        // Construct a true X.509 v1 certificate with the same SPKI and prove webpki rejects it.
        let mut parsed = x509_cert::Certificate::from_der(&v3_der_bytes).unwrap();
        parsed.tbs_certificate.version = x509_cert::Version::V1;
        parsed.tbs_certificate.extensions = None;
        let v1_der = CertificateDer::from(parsed.to_der().unwrap());
        assert!(
            webpki::EndEntityCert::try_from(&v1_der).is_err(),
            "test fixture must be a true X.509 v1 cert rejected by webpki EndEntityCert"
        );

        let sig12 = hex::decode(SIG12_HEX).unwrap();
        let sig13 = hex::decode(SIG13_HEX).unwrap();
        let mut bad_sig12 = sig12.clone();
        bad_sig12[sig12.len() - 1] ^= 0x01;
        let mut bad_sig13 = sig13.clone();
        bad_sig13[sig13.len() - 1] ^= 0x01;

        for (label, cert_der) in [("v3", &v3_der), ("v1", &v1_der)] {
            assert!(
                verify_cert_handshake_signature(
                    b"ua-tls12-test-msg",
                    cert_der,
                    SignatureScheme::ECDSA_NISTP256_SHA256,
                    &sig12,
                    &algorithms,
                    false,
                )
                .is_ok(),
                "{label}: valid TLS 1.2 signature must be accepted"
            );
            assert!(
                verify_cert_handshake_signature(
                    b"ua-tls12-test-msg",
                    cert_der,
                    SignatureScheme::ECDSA_NISTP256_SHA256,
                    &bad_sig12,
                    &algorithms,
                    false,
                )
                .is_err(),
                "{label}: tampered TLS 1.2 signature must be rejected"
            );
            assert!(
                verify_cert_handshake_signature(
                    b"ua-tls13-test-msg",
                    cert_der,
                    SignatureScheme::ECDSA_NISTP256_SHA256,
                    &sig13,
                    &algorithms,
                    true,
                )
                .is_ok(),
                "{label}: valid TLS 1.3 signature must be accepted"
            );
            assert!(
                verify_cert_handshake_signature(
                    b"ua-tls13-test-msg",
                    cert_der,
                    SignatureScheme::ECDSA_NISTP256_SHA256,
                    &bad_sig13,
                    &algorithms,
                    true,
                )
                .is_err(),
                "{label}: tampered TLS 1.3 signature must be rejected"
            );
        }
    }

    #[test]
    fn c128_canonical_postgres_expectations_cover_all_required_tables_and_indexes() {
        let exp = parse_canonical_postgres_expectations();
        let table_names: HashSet<&str> = exp.tables.iter().map(|(t, _)| t.as_str()).collect();
        for required in REQUIRED_TELEMETRY_TABLES {
            assert!(
                table_names.contains(*required),
                "missing table {required} from parsed canonical DDL"
            );
        }
        let act_cols: HashSet<&str> = exp
            .tables
            .iter()
            .find(|(t, _)| t == "activity_events")
            .map(|(_, cols)| cols.iter().map(String::as_str).collect())
            .unwrap();
        for (col_name, _) in ACTIVITY_EVENT_COLUMNS {
            assert!(
                act_cols.contains(*col_name),
                "missing activity_events column {col_name} from parsed canonical DDL"
            );
        }
        assert!(
            exp.indexes.len() >= 26,
            "expected at least 26 parsed canonical indexes, got {}",
            exp.indexes.len()
        );
    }

    #[test]
    fn builds_rustls_configs_and_verifies_ca_leaf_and_pinned_self_signed_certs() {
        assert!(
            build_rustls_client_config(PostgresSslMode::Disable, None)
                .unwrap()
                .is_none()
        );
        for mode in [
            PostgresSslMode::Allow,
            PostgresSslMode::Prefer,
            PostgresSslMode::Require,
        ] {
            assert!(
                build_rustls_client_config(mode, None).unwrap().is_some(),
                "expected rustls config for {mode:?}"
            );
        }

        let mut ca_pem = NamedTempFile::new().unwrap();
        write!(ca_pem, "{TEST_CA_PEM}").unwrap();
        let ca_path = ca_pem.path().to_str().unwrap();

        let mut ss_pem = NamedTempFile::new().unwrap();
        write!(ss_pem, "{TEST_SELF_SIGNED_CA_SERVER_PEM}").unwrap();
        let ss_path = ss_pem.path().to_str().unwrap();

        for mode in [
            PostgresSslMode::Require,
            PostgresSslMode::VerifyCa,
            PostgresSslMode::VerifyFull,
        ] {
            assert!(
                build_rustls_client_config(mode, Some(ca_path))
                    .unwrap()
                    .is_some(),
                "expected rustls config with custom sslrootcert for {mode:?}"
            );
        }

        // C49/C50: Directly verify PostgresCertVerifier against CA + leaf server cert (CA:FALSE,
        // SAN DNS:localhost) and legacy self-signed CA:TRUE cert (SAN DNS:localhost).
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let srv_der = parse_single_pem_der(TEST_SERVER_PEM);
        let ss_der = parse_single_pem_der(TEST_SELF_SIGNED_CA_SERVER_PEM);
        let now = UnixTime::since_unix_epoch(Duration::from_secs(1_800_000_000)); // 2027-01-15
        let localhost_name = ServerName::try_from("localhost").unwrap();
        let loopback_ip = ServerName::try_from("127.0.0.1").unwrap();

        let v_ca =
            build_postgres_cert_verifier(Some(ca_path), false, Arc::clone(&provider)).unwrap();
        let v_full =
            build_postgres_cert_verifier(Some(ca_path), true, Arc::clone(&provider)).unwrap();
        assert!(
            v_ca.verify_server_cert(&srv_der, &[], &loopback_ip, &[], now)
                .is_ok(),
            "verify-ca must accept valid CA-signed leaf cert even on IP mismatch"
        );
        assert!(
            v_full
                .verify_server_cert(&srv_der, &[], &localhost_name, &[], now)
                .is_ok(),
            "verify-full must accept valid CA-signed leaf cert matching DNS:localhost"
        );
        assert!(
            v_full
                .verify_server_cert(&srv_der, &[], &loopback_ip, &[], now)
                .is_err(),
            "verify-full must reject leaf cert when IP 127.0.0.1 is not in SAN"
        );
        // Unpinned self-signed CA:TRUE cert signed by different key must be refused!
        assert!(
            v_ca.verify_server_cert(&ss_der, &[], &localhost_name, &[], now)
                .is_err(),
            "verify-ca must reject unrelated self-signed CA:TRUE cert"
        );
        assert!(
            v_full
                .verify_server_cert(&ss_der, &[], &localhost_name, &[], now)
                .is_err(),
            "verify-full must reject unrelated self-signed CA:TRUE cert"
        );

        // C50a: Explicitly pinned self-signed CA:TRUE cert in sslrootcert succeeds on verify-ca
        // and verify-full (matching name) while still rejecting hostname mismatch on verify-full.
        let v_ss_ca =
            build_postgres_cert_verifier(Some(ss_path), false, Arc::clone(&provider)).unwrap();
        let v_ss_full =
            build_postgres_cert_verifier(Some(ss_path), true, Arc::clone(&provider)).unwrap();
        assert!(
            v_ss_ca
                .verify_server_cert(&ss_der, &[], &loopback_ip, &[], now)
                .is_ok(),
            "verify-ca must accept pinned self-signed CA:TRUE cert"
        );
        assert!(
            v_ss_full
                .verify_server_cert(&ss_der, &[], &localhost_name, &[], now)
                .is_ok(),
            "verify-full must accept pinned self-signed CA:TRUE cert matching DNS:localhost"
        );
        assert!(
            v_ss_full
                .verify_server_cert(&ss_der, &[], &loopback_ip, &[], now)
                .is_err(),
            "verify-full must still check server name on pinned self-signed CA:TRUE cert"
        );

        // C54: CN-only self-signed CA:TRUE cert (no SAN, matching PostgreSQL manual recipe)
        // succeeds under verify-full for matching CN and rejects mismatching IP/host; wildcard CN
        // matches one leftmost label and rejects multi-label/bare domain.
        const TEST_CN_ONLY_LOCALHOST_PEM: &str = "\
-----BEGIN CERTIFICATE-----
MIIBPDCB46ADAgECAhRRaiwqYnIDDC0gti6jQDmdwrP3+DAKBggqhkjOPQQDAjAU
MRIwEAYDVQQDDAlsb2NhbGhvc3QwHhcNMjYxMjE0MTc0MDEwWhcNMzYxMjEyMTc0
MDEwWjAUMRIwEAYDVQQDDAlsb2NhbGhvc3QwWTATBgcqhkjOPQIBBggqhkjOPQMB
BwNCAAQoEBFOYDA1o4qLb9H4WRr6nVjqDr547pBvVYPnghaglTaaPokw7w9+QzSN
MN5dYfi7bHgCPNHD1OkyFsmK9HfxoxMwETAPBgNVHRMBAf8EBTADAQH/MAoGCCqG
SM49BAMCA0gAMEUCIQCbuszgy9QzP0rgXLgq8269ePVumy3JIW94GTPFFMnJXQIg
L3P3Qe0rskmsBp1qxrx4FzVjRR8r6ukJwnk5x87DDyc=
-----END CERTIFICATE-----
";
        const TEST_CN_ONLY_WILDCARD_PEM: &str = "\
-----BEGIN CERTIFICATE-----
MIIBTzCB9aADAgECAhQnAOXcboqZnJHQs6TtXgIA53yy3DAKBggqhkjOPQQDAjAd
MRswGQYDVQQDDBIqLmV4YW1wbGUuaW50ZXJuYWwwHhcNMjYxMjE0MTc0MDEwWhcN
MzYxMjEyMTc0MDEwWjAdMRswGQYDVQQDDBIqLmV4YW1wbGUuaW50ZXJuYWwwWTAT
BgcqhkjOPQIBBggqhkjOPQMBBwNCAAQeRr7EQlPr9O0OPuawMKAvAjrB0BBI7htI
ba7ziVP4YepqDbHylXj6/Xfd65m3mAGFXqEJMDTTZj57fl0U6gCLoxMwETAPBgNV
HRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0kAMEYCIQCI1paTF/xTAF8ZsvsFTOg8
1MR0DI6PZ/mf2hQQTG/w6AIhAJ6Siz6ZNOZwYUKZZ+mJOPS/M05KECTvzi2FrQRL
6fY4
-----END CERTIFICATE-----
";
        let mut cn_pem = NamedTempFile::new().unwrap();
        write!(cn_pem, "{TEST_CN_ONLY_LOCALHOST_PEM}").unwrap();
        let cn_der = parse_single_pem_der(TEST_CN_ONLY_LOCALHOST_PEM);
        let v_cn_full = build_postgres_cert_verifier(
            Some(cn_pem.path().to_str().unwrap()),
            true,
            Arc::clone(&provider),
        )
        .unwrap();
        assert!(
            v_cn_full
                .verify_server_cert(&cn_der, &[], &localhost_name, &[], now)
                .is_ok(),
            "verify-full must accept CN-only pinned cert matching CN=localhost"
        );
        assert!(
            v_cn_full
                .verify_server_cert(&cn_der, &[], &loopback_ip, &[], now)
                .is_err(),
            "verify-full must reject CN-only pinned cert when connecting to 127.0.0.1"
        );

        let mut wc_pem = NamedTempFile::new().unwrap();
        write!(wc_pem, "{TEST_CN_ONLY_WILDCARD_PEM}").unwrap();
        let wc_der = parse_single_pem_der(TEST_CN_ONLY_WILDCARD_PEM);
        let v_wc_full = build_postgres_cert_verifier(
            Some(wc_pem.path().to_str().unwrap()),
            true,
            Arc::clone(&provider),
        )
        .unwrap();
        let good_sub = ServerName::try_from("db.example.internal").unwrap();
        let deep_sub = ServerName::try_from("a.b.example.internal").unwrap();
        let bare = ServerName::try_from("example.internal").unwrap();
        assert!(
            v_wc_full
                .verify_server_cert(&wc_der, &[], &good_sub, &[], now)
                .is_ok()
        );
        assert!(
            v_wc_full
                .verify_server_cert(&wc_der, &[], &deep_sub, &[], now)
                .is_err()
        );
        assert!(
            v_wc_full
                .verify_server_cert(&wc_der, &[], &bare, &[], now)
                .is_err()
        );

        // C55: SQLSTATE transient vs permanent classification table.
        for transient in [
            "08000", "08006", "53300", "53100", "57P01", "57P02", "57P03", "55P03",
        ] {
            assert!(
                is_transient_pg_sqlstate(transient),
                "expected {transient} to be classified transient/Unavailable"
            );
        }
        for permanent in ["28000", "28P01", "3D000", "42501", "23505", "42703"] {
            assert!(
                !is_transient_pg_sqlstate(permanent),
                "expected {permanent} to be classified permanent/Database"
            );
        }

        // Missing or empty sslrootcert must fail closed cleanly.
        assert!(matches!(
            build_rustls_client_config(
                PostgresSslMode::VerifyFull,
                Some("/nonexistent/path/ca.pem")
            ),
            Err(StorageError::Io(_))
        ));
        let mut empty_pem = NamedTempFile::new().unwrap();
        writeln!(empty_pem, "not a certificate").unwrap();
        assert!(matches!(
            build_rustls_client_config(
                PostgresSslMode::VerifyCa,
                Some(empty_pem.path().to_str().unwrap())
            ),
            Err(StorageError::InvalidArgument(_))
        ));

        // C50: Pool timeout maps to Unavailable, while TLS error chain is detected cleanly.
        assert!(matches!(
            map_pool_err(
                "postgres://db:5432/ua",
                PoolError::Timeout(deadpool_postgres::TimeoutType::Wait)
            ),
            StorageError::Unavailable(_)
        ));
        let tls_io = std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            rustls::Error::InvalidCertificate(CertificateError::UnknownIssuer),
        );
        assert!(error_chain_contains_tls_error(&tls_io));
    }

    #[test]
    fn validates_pg_i32_bounds() {
        assert_eq!(to_pg_i32("sequence", 42).unwrap(), 42);
        assert!(matches!(
            to_pg_i32("sequence", i64::MAX),
            Err(StorageError::InvalidArgument(_))
        ));
    }

    fn require_live_postgres_dsn() -> String {
        let dsn = std::env::var("UA_TEST_POSTGRES_DSN").unwrap_or_default();
        assert!(
            !dsn.trim().is_empty(),
            "UA_TEST_POSTGRES_DSN must be exported when running ignored live PostgreSQL tests"
        );
        dsn
    }

    fn dsn_with_query_params(base_dsn: &str, extra: &str) -> String {
        if base_dsn.contains('?') {
            format!("{base_dsn}&{extra}")
        } else {
            format!("{base_dsn}?{extra}")
        }
    }

    fn dsn_with_search_path(base_dsn: &str, schema: &str) -> String {
        let (prefix, query) = match base_dsn.split_once('?') {
            Some((p, q)) => (p, q),
            None => (base_dsn, ""),
        };
        let mut params: Vec<String> = query
            .split('&')
            .filter(|part| !part.is_empty())
            .filter(|part| {
                let key = part.split_once('=').map(|(k, _)| k).unwrap_or(part);
                !key.eq_ignore_ascii_case("options")
            })
            .map(str::to_string)
            .collect();
        params.push(format!("options=-c%20search_path%3D{schema}"));
        format!("{prefix}?{}", params.join("&"))
    }

    #[test]
    fn dsn_with_search_path_replaces_existing_options_and_preserves_other_params() {
        let bare = "postgresql://postgres:pw@127.0.0.1:5432/ua_live_tests";
        let from_bare = dsn_with_search_path(bare, "ua_isolated");
        assert_eq!(
            from_bare,
            "postgresql://postgres:pw@127.0.0.1:5432/ua_live_tests?options=-c%20search_path%3Dua_isolated"
        );
        parse_postgres_dsn(&from_bare).expect("bare scoped DSN must parse");

        let with_ci_options = "postgresql://postgres:pw@127.0.0.1:5432/ua_live_tests?options=-c%20search_path%3Dua_telemetry_ci";
        let replaced = dsn_with_search_path(with_ci_options, "ua_f15_c128_abc");
        assert_eq!(
            replaced,
            "postgresql://postgres:pw@127.0.0.1:5432/ua_live_tests?options=-c%20search_path%3Dua_f15_c128_abc"
        );
        let parsed = parse_postgres_dsn(&replaced).expect("replaced scoped DSN must parse");
        let opts = parsed
            .pg_config
            .get_options()
            .expect("options must include search_path");
        assert!(
            opts.contains("-c search_path=ua_f15_c128_abc"),
            "got: {opts}"
        );
        assert!(
            !opts.contains("ua_telemetry_ci"),
            "old search_path leaked: {opts}"
        );

        let with_tls_and_options = "postgresql://postgres:pw@127.0.0.1:5432/ua_live_tests?sslmode=require&options=-c%20search_path%3Dua_telemetry_ci&connect_timeout=5";
        let preserved = dsn_with_search_path(with_tls_and_options, "ua_f15_c128_def");
        assert_eq!(
            preserved,
            "postgresql://postgres:pw@127.0.0.1:5432/ua_live_tests?sslmode=require&connect_timeout=5&options=-c%20search_path%3Dua_f15_c128_def"
        );
        let parsed_tls = parse_postgres_dsn(&preserved)
            .expect("TLS scoped DSN with replaced options must parse");
        let opts_tls = parsed_tls
            .pg_config
            .get_options()
            .expect("TLS options must include search_path");
        assert!(
            opts_tls.contains("-c search_path=ua_f15_c128_def"),
            "got: {opts_tls}"
        );
        assert!(
            !opts_tls.contains("ua_telemetry_ci"),
            "old search_path leaked: {opts_tls}"
        );
    }

    #[tokio::test]
    #[ignore = "needs UA_TEST_POSTGRES_DSN"]
    async fn live_postgres_contract_suite_and_span_stamping() {
        let dsn = require_live_postgres_dsn();
        let store =
            crate::storage::TelemetryStore::Postgres(PostgresStore::open_rw(&dsn).await.unwrap());
        crate::storage::tests::run_shared_store_contract_suite(&store).await;

        let ro = PostgresStore::open_readonly(&dsn).await.unwrap();
        assert!(ro.get_health().await.is_ok());
        assert!(matches!(
            ro.upsert_turns(vec![]).await,
            Err(StorageError::InvalidArgument(_))
        ));
        assert!(matches!(
            ro.online_backup(Path::new("/tmp/nope.db")).await,
            Err(StorageError::UnsupportedBackend(_))
        ));
    }

    #[tokio::test]
    #[ignore = "needs UA_TEST_POSTGRES_DSN"]
    async fn live_postgres_upgrades_0_10_schema_and_handles_concurrent_opens() {
        // C42: Create an isolated schema containing the exact 0.10 Python PostgreSQL
        // activity_events table + 5 indexes (WITHOUT ingest_seq) and a legacy row, then verify
        // concurrent PostgresStore::open_rw upgrades cleanly and reads the legacy row back.
        let base_dsn = require_live_postgres_dsn();
        let schema = format!(
            "ua_pg_upg_{}",
            &uuid::Uuid::new_v4().simple().to_string()[..12]
        );
        let parsed_base = parse_postgres_dsn(&base_dsn).unwrap();
        let setup_pool = PostgresStore::build_pool(&parsed_base).unwrap();
        {
            let client = setup_pool.get().await.unwrap();
            client
                .batch_execute(&format!("CREATE SCHEMA {schema};"))
                .await
                .unwrap();
        }

        let py_legacy_json = std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/telemetry_legacy_activity_event.json"),
        )
        .expect("python legacy fixture");

        let schema_dsn = dsn_with_search_path(&base_dsn, &schema);
        let parsed_schema = parse_postgres_dsn(&schema_dsn).unwrap();
        let schema_pool = PostgresStore::build_pool(&parsed_schema).unwrap();
        {
            let client = schema_pool.get().await.unwrap();
            client
                .batch_execute(
                    "CREATE TABLE activity_events (
                        activity_event_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        sequence INTEGER NOT NULL,
                        team_id TEXT,
                        manager_agent_id TEXT,
                        manager_name TEXT,
                        top_level_task_id TEXT,
                        task_id TEXT,
                        parent_task_id TEXT,
                        objective_id TEXT,
                        objective_title TEXT,
                        correlation_id TEXT,
                        conversation_id TEXT,
                        session_key TEXT,
                        agent_id TEXT,
                        agent_name TEXT,
                        named_agent_type TEXT,
                        activity_type TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        detail TEXT,
                        user_visible INTEGER NOT NULL,
                        trace_id TEXT,
                        span_id TEXT,
                        details_json TEXT NOT NULL,
                        full_event_json TEXT NOT NULL
                    );
                    CREATE INDEX idx_activity_events_created_at ON activity_events(created_at DESC);
                    CREATE INDEX idx_activity_events_team_id ON activity_events(team_id);
                    CREATE INDEX idx_activity_events_top_level_task_id ON activity_events(top_level_task_id);
                    CREATE INDEX idx_activity_events_objective_id ON activity_events(objective_id);
                    CREATE INDEX idx_activity_events_agent_id ON activity_events(agent_id);",
                )
                .await
                .unwrap();
            client
                .execute(
                    "INSERT INTO activity_events (
                        activity_event_id, created_at, sequence, team_id, activity_type, stage,
                        summary, user_visible, details_json, full_event_json
                    ) VALUES (
                        'evt-pg-legacy', '2026-04-01T10:00:00+00:00', 1, 'team_test',
                        'tool_phase', 'running', 'stale column', 1, '{}', $1
                    )",
                    &[&py_legacy_json.trim()],
                )
                .await
                .unwrap();
        }

        // Read-only open before upgrade refuses cleanly with SchemaTooOld.
        assert!(matches!(
            PostgresStore::open_readonly(&schema_dsn).await,
            Err(StorageError::SchemaTooOld(_))
        ));

        // 4 concurrent open_rw calls all succeed via pg_advisory_xact_lock + pre-batch column upgrade.
        let mut tasks = Vec::new();
        for _ in 0..4 {
            let d = schema_dsn.clone();
            tasks.push(tokio::spawn(
                async move { PostgresStore::open_rw(&d).await },
            ));
        }
        let mut store = None;
        for t in tasks {
            let opened = t.await.unwrap().expect("concurrent PG upgrade open failed");
            store = Some(opened);
        }
        let store = store.unwrap();
        let events = store
            .list_recent_events(RecentEventsFilter {
                limit: 10,
                ..Default::default()
            })
            .await
            .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].activity_event_id, "evt-legacy-py");
        assert_eq!(
            events[0].summary,
            "Legacy event written by Python model_dump_json"
        );

        let cleanup_client = setup_pool.get().await.unwrap();
        let _ = cleanup_client
            .batch_execute(&format!("DROP SCHEMA IF EXISTS {schema} CASCADE;"))
            .await;
    }

    #[tokio::test]
    #[ignore = "needs UA_TEST_POSTGRES_DSN"]
    async fn live_postgres_tls_require_and_verify_modes() {
        // C49: Require UA_TEST_POSTGRES_ROOT_CERT (no silent skips) and verify BOTH positive and
        // negative TLS outcomes against a real CA-signed server cert (SAN DNS:localhost only).
        let base_dsn = require_live_postgres_dsn();
        let root_cert = std::env::var("UA_TEST_POSTGRES_ROOT_CERT").unwrap_or_default();
        assert!(
            !root_cert.trim().is_empty(),
            "UA_TEST_POSTGRES_ROOT_CERT must be exported when running live_postgres_tls_require_and_verify_modes"
        );

        // 1. sslmode=require without sslrootcert succeeds on loopback.
        let req_dsn = dsn_with_query_params(&base_dsn, "sslmode=require");
        let store = PostgresStore::open_rw(&req_dsn)
            .await
            .expect("sslmode=require should succeed against TLS-enabled PostgreSQL");
        store.get_health().await.unwrap();

        // 2. sslmode=verify-ca against 127.0.0.1 succeeds (CA matches; hostname mismatch allowed).
        let ca_dsn = dsn_with_query_params(
            &base_dsn,
            &format!("sslmode=verify-ca&sslrootcert={root_cert}"),
        );
        PostgresStore::open_rw(&ca_dsn)
            .await
            .expect("sslmode=verify-ca with matching CA should succeed against 127.0.0.1");

        // 3. sslmode=verify-full with host=localhost&hostaddr=127.0.0.1 succeeds (C57b: pins IPv4
        // target while checking cert against DNS:localhost regardless of runner DNS ordering).
        let localhost_dsn = dsn_with_query_params(&base_dsn, "host=localhost&hostaddr=127.0.0.1");
        assert_eq!(
            parse_postgres_dsn(&localhost_dsn).unwrap().host_display,
            "localhost",
            "expected localhost_dsn to check certificate against localhost"
        );
        let full_localhost_dsn = dsn_with_query_params(
            &localhost_dsn,
            &format!("sslmode=verify-full&sslrootcert={root_cert}"),
        );
        PostgresStore::open_rw(&full_localhost_dsn)
            .await
            .expect("sslmode=verify-full with host=localhost should succeed");

        // 4. sslmode=verify-full against 127.0.0.1 FAILS (SAN has DNS:localhost only, no IP).
        let full_ip_dsn = dsn_with_query_params(
            &base_dsn,
            &format!("host=127.0.0.1&sslmode=verify-full&sslrootcert={root_cert}"),
        );
        let ip_err = PostgresStore::open_rw(&full_ip_dsn)
            .await
            .expect_err("sslmode=verify-full against 127.0.0.1 must fail when SAN lacks IP");
        assert!(
            matches!(ip_err, StorageError::Database(_)),
            "expected StorageError::Database for TLS hostname mismatch, got {ip_err:?}"
        );

        // 5 & 6. Wrong CA in sslrootcert FAILS for both verify-full and require+sslrootcert.
        let mut wrong_ca = NamedTempFile::new().unwrap();
        write!(wrong_ca, "{TEST_CA_PEM}").unwrap();
        let wrong_path = wrong_ca.path().to_str().unwrap();
        for mode in ["verify-full", "require"] {
            let bad_dsn = dsn_with_query_params(
                &localhost_dsn,
                &format!("sslmode={mode}&sslrootcert={wrong_path}"),
            );
            let bad_err = PostgresStore::open_rw(&bad_dsn)
                .await
                .expect_err("wrong CA in sslrootcert must be rejected");
            assert!(
                matches!(bad_err, StorageError::Database(_)),
                "expected StorageError::Database for wrong CA under sslmode={mode}, got {bad_err:?}"
            );
        }
    }

    #[tokio::test]
    #[ignore = "needs UA_TEST_POSTGRES_DSN"]
    async fn live_postgres_schema_setup_fails_within_lock_timeout_on_held_table_lock() {
        // C56: Holding an ACCESS EXCLUSIVE lock on activity_events causes schema setup to fail
        // cleanly with StorageError::Unavailable within lock_timeout instead of hanging forever.
        let dsn = require_live_postgres_dsn();
        let _store = PostgresStore::open_rw(&dsn).await.unwrap();
        let parsed = parse_postgres_dsn(&dsn).unwrap();
        let pool = PostgresStore::build_pool(&parsed).unwrap();

        let mut holder = pool.get().await.unwrap();
        let hold_tx = holder.transaction().await.unwrap();
        hold_tx
            .execute("LOCK TABLE activity_events IN ACCESS EXCLUSIVE MODE", &[])
            .await
            .unwrap();

        let mut contender = pool.get().await.unwrap();
        let started = Instant::now();
        let err = init_postgres_schema_with_lock_timeout(&mut contender, "500ms")
            .await
            .expect_err("schema setup must fail within lock_timeout when table lock is held");
        let elapsed = started.elapsed();
        assert!(
            matches!(err, StorageError::Unavailable(_)),
            "expected StorageError::Unavailable on 55P03 lock timeout, got {err:?}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "expected lock_timeout failure in <5s, took {elapsed:?}"
        );
        let _ = hold_tx.rollback().await;
    }

    #[tokio::test]
    #[ignore = "needs UA_TEST_POSTGRES_DSN"]
    async fn live_postgres_500_span_batch_performance() {
        // C45: Verify batched ANY($1) + prepare_cached + single telemetry_seq reservation keeps a
        // 500-span batch fast.
        let dsn = require_live_postgres_dsn();
        let store = PostgresStore::open_rw(&dsn).await.unwrap();
        let trace_id = format!("tr_perf_{}", uuid::Uuid::new_v4().simple());
        let mut batch = Vec::with_capacity(500);
        batch.push(
            TelemetrySpan {
                span_row_id: String::new(),
                ingest_seq: None,
                trace_id: trace_id.clone(),
                span_id: "root".into(),
                parent_span_id: None,
                service_name: Some("ua".into()),
                scope_name: None,
                name: "root".into(),
                kind: 1,
                start_time_unix_nano: 100,
                end_time_unix_nano: 200,
                duration_ms: 1,
                status_code: 0,
                status_message: None,
                created_at: "2026-04-22T12:00:00Z".into(),
                team_id: Some("team_perf".into()),
                owner_canonical_user_id: Some("alice".into()),
                visibility_scope: VisibilityScope::Person,
                top_level_task_id: None,
                task_id: None,
                agent_id: None,
                attributes: serde_json::json!({}),
                events: vec![],
                resource: serde_json::json!({}),
            }
            .into_checked()
            .unwrap(),
        );
        for i in 1..500 {
            batch.push(
                TelemetrySpan {
                    span_row_id: String::new(),
                    ingest_seq: None,
                    trace_id: trace_id.clone(),
                    span_id: format!("sp_{i}"),
                    parent_span_id: Some("root".into()),
                    service_name: Some("ua".into()),
                    scope_name: None,
                    name: "child".into(),
                    kind: 1,
                    start_time_unix_nano: 100 + i,
                    end_time_unix_nano: 150 + i,
                    duration_ms: 1,
                    status_code: 0,
                    status_message: None,
                    created_at: "2026-04-22T12:00:00Z".into(),
                    team_id: None,
                    owner_canonical_user_id: None,
                    visibility_scope: VisibilityScope::PrivateUnowned,
                    top_level_task_id: None,
                    task_id: None,
                    agent_id: None,
                    attributes: serde_json::json!({}),
                    events: vec![],
                    resource: serde_json::json!({}),
                }
                .into_checked()
                .unwrap(),
            );
        }
        let started = Instant::now();
        let inserted = store.upsert_spans(batch).await.unwrap();
        let elapsed = started.elapsed();
        assert_eq!(inserted, 500);
        assert!(
            elapsed < Duration::from_secs(5),
            "500-span PostgreSQL batch took {elapsed:?}, expected < 5s"
        );
    }

    #[tokio::test]
    #[ignore = "needs UA_TEST_POSTGRES_DSN"]
    async fn live_postgres_retention_session_lock_contention_and_drop_detach() {
        // C60/C61: Verify single-flight session advisory lock contention, Drop-based detach on
        // early drop (without unlock), pool health after detach, and explicit unlock().
        let dsn = require_live_postgres_dsn();
        let store = PostgresStore::open_rw(&dsn).await.unwrap();

        // 1. Acquire lock; a second acquire while held must return None.
        let guard = store
            .try_acquire_retention_lock()
            .await
            .unwrap()
            .expect("first retention lock acquire should succeed");
        assert!(
            store.try_acquire_retention_lock().await.unwrap().is_none(),
            "second retention lock acquire must return None while first guard is held"
        );

        // 2. Drop without calling unlock(): Object::take detaches the session so PostgreSQL
        //    releases the advisory lock once the closed TCP socket is processed.
        drop(guard);

        let deadline = Instant::now() + Duration::from_secs(5);
        let reacquired = loop {
            if let Some(g) = store.try_acquire_retention_lock().await.unwrap() {
                break g;
            }
            assert!(
                Instant::now() < deadline,
                "retention advisory lock was not released within 5s after dropping guard"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        };

        // Pool must still serve normal queries cleanly after detaching the dropped session.
        assert!(store.get_health().await.is_ok());

        // 3. Explicit unlock() releases the lock immediately for the next pass.
        reacquired.unlock().await;
        let final_guard = store
            .try_acquire_retention_lock()
            .await
            .unwrap()
            .expect("retention lock acquire after explicit unlock() should succeed");
        final_guard.unlock().await;
    }

    #[tokio::test]
    #[ignore = "needs UA_TEST_POSTGRES_DSN"]
    async fn live_postgres_c94_exact_sql_aggregations_and_estimated_counts() {
        // C94 & C99: Verify exact SQL aggregations for 6,000 turns and 2,000 four-phase actions
        // plus fast pg_class.reltuples estimated row counts on live PostgreSQL.
        let dsn = require_live_postgres_dsn();
        let pg_store = PostgresStore::open_rw(&dsn).await.unwrap();
        let store = crate::storage::TelemetryStore::Postgres(pg_store);
        let team = format!("team_c94_pg_{}", uuid::Uuid::new_v4().simple());
        let base = chrono::Utc::now() - chrono::Duration::days(2);

        // Seed 6,000 turns in chunks of 500 (exceeds 5,000 sample cap).
        for chunk_start in (0..6_000usize).step_by(500) {
            let mut batch = Vec::with_capacity(500);
            for i in chunk_start..(chunk_start + 500) {
                let ts =
                    crate::retention::format_utc_iso(base + chrono::Duration::seconds(i as i64));
                let (usage_status, inp, out, tot) = if i < 4_500 {
                    (
                        crate::models::UsageStatus::Observed,
                        Some(100),
                        Some(50),
                        Some(150),
                    )
                } else if i < 5_500 {
                    (
                        crate::models::UsageStatus::Partial,
                        Some(40),
                        None,
                        Some(40),
                    )
                } else {
                    (crate::models::UsageStatus::Missing, None, None, None)
                };
                batch.push(
                    crate::models::TelemetryTurnRecord {
                        turn_id: format!("pg_turn_{team}_{i}"),
                        ingest_seq: None,
                        created_at: ts,
                        team_id: Some(team.clone()),
                        owner_canonical_user_id: Some("alice".into()),
                        visibility_scope: VisibilityScope::Person,
                        conversation_id: None,
                        top_level_task_id: Some(format!("pg_root_{}", i % 20)),
                        task_id: Some(format!("pg_task_{}", i % 40)),
                        parent_task_id: None,
                        objective_id: None,
                        schedule_id: None,
                        agent_id: Some("worker_pg".into()),
                        agent_name: Some("WorkerPG".into()),
                        named_agent_type: Some("Researcher".into()),
                        provider: Some("anthropic".into()),
                        model_id: Some(if i % 2 == 0 {
                            "claude-sonnet".into()
                        } else {
                            "claude-haiku".into()
                        }),
                        usage_status,
                        input_tokens: inp,
                        output_tokens: out,
                        total_tokens: tot,
                        cache_read_tokens: None,
                        cache_write_tokens: None,
                        reasoning_tokens: None,
                        latency_ms: Some(100 + (i % 50) as i64),
                        first_token_ms: Some(30),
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
                        metadata: serde_json::json!({}),
                    }
                    .into_checked(512)
                    .unwrap(),
                );
            }
            store.upsert_turns(batch).await.unwrap();
        }

        // Seed 2,000 four-phase actions (8,000 rows: 1,500 completed, 300 failed, 200 denied).
        for chunk_start in (0..2_000usize).step_by(200) {
            let mut batch = Vec::with_capacity(800);
            for i in chunk_start..(chunk_start + 200) {
                let action_id = format!("pg_act_{team}_{i}");
                let (term_phase, err_kind, denial) = if i < 1_500 {
                    (ActionPhase::Completed, None, None)
                } else if i < 1_800 {
                    (ActionPhase::Failed, Some("TimeoutError".to_string()), None)
                } else {
                    (
                        ActionPhase::Denied,
                        Some("AccessDenied".to_string()),
                        Some("blocked".to_string()),
                    )
                };
                for (step, phase) in [
                    ActionPhase::Proposed,
                    ActionPhase::Allowed,
                    ActionPhase::Started,
                    term_phase,
                ]
                .into_iter()
                .enumerate()
                {
                    let ts = crate::retention::format_utc_iso(
                        base + chrono::Duration::seconds((i * 4 + step) as i64),
                    );
                    let is_term = step == 3;
                    batch.push(
                        crate::models::TelemetryActionEvent {
                            action_event_id: format!("ev_{action_id}_{step}"),
                            ingest_seq: None,
                            action_id: action_id.clone(),
                            attempt_number: 1,
                            created_at: ts,
                            team_id: Some(team.clone()),
                            agent_id: Some("worker_pg".into()),
                            agent_name: Some("WorkerPG".into()),
                            named_agent_type: Some("Researcher".into()),
                            task_id: Some(format!("pg_task_{}", i % 40)),
                            top_level_task_id: Some(format!("pg_root_{}", i % 20)),
                            parent_task_id: None,
                            objective_id: None,
                            conversation_id: None,
                            owner_canonical_user_id: Some("alice".into()),
                            visibility_scope: VisibilityScope::Person,
                            trace_id: None,
                            span_id: None,
                            tool_name: "web_search".into(),
                            catalog_tool_id: None,
                            operation_name: Some("search".into()),
                            phase,
                            status: Some(phase.as_str().into()),
                            duration_ms: is_term.then_some(50),
                            error_kind: if is_term { err_kind.clone() } else { None },
                            denial_reason: if is_term { denial.clone() } else { None },
                            raw_tool_use_id: None,
                            input_fingerprint: None,
                            redacted_input_preview: None,
                            redacted_output_preview: None,
                            debug_input_preview: None,
                            debug_output_preview: None,
                            input_bytes: None,
                            output_bytes: None,
                            redaction_applied: false,
                            metadata: serde_json::json!({}),
                        }
                        .into_checked(512, false, 4096)
                        .unwrap(),
                    );
                }
            }
            store.upsert_actions(batch).await.unwrap();
        }

        let req = crate::analytics::AnalyticsRequest {
            team_id: Some(team.clone()),
            ..Default::default()
        };
        let summary = crate::analytics::query_summary(
            &store,
            &crate::analytics::AudienceView::Admin {
                include_debug: false,
            },
            &req,
        )
        .await
        .unwrap();
        assert_eq!(summary.counts.turns, 6_000);
        assert_eq!(summary.usage_totals.observed_turns, 4_500);
        assert_eq!(summary.usage_totals.partial_turns, 1_000);
        assert_eq!(summary.usage_totals.missing_turns, 500);
        assert_eq!(summary.usage_totals.total_tokens, 4_500 * 150 + 1_000 * 40);
        assert_eq!(summary.counts.actions, 2_000);
        assert_eq!(summary.counts.completed_actions, 1_500);
        assert_eq!(summary.counts.failed_actions, 300);
        assert_eq!(summary.counts.denied_actions, 200);
        assert_eq!(summary.counts.unresolved_actions, 0);
        assert!(summary.scope.percentiles_sampled);

        // C99: HTTP-fast doctor uses pg_class.reltuples estimates on PostgreSQL.
        let doc = crate::doctor::run_doctor(
            &store,
            None,
            None,
            crate::doctor::DoctorOptions::http_fast(),
        )
        .await
        .unwrap();
        assert!(doc.ok);
        assert!(doc.counts.estimated);
    }

    #[tokio::test]
    #[ignore = "needs UA_TEST_POSTGRES_DSN"]
    async fn live_postgres_f15_c128_ready_open_rw_skips_ddl_locks_and_recreates_dropped_index() {
        let dsn = std::env::var("UA_TEST_POSTGRES_DSN").expect("UA_TEST_POSTGRES_DSN");
        let schema = format!(
            "ua_f15_c128_{}",
            &uuid::Uuid::new_v4().simple().to_string()[..10]
        );
        let scoped_dsn = dsn_with_search_path(&dsn, &schema);
        {
            let parsed = parse_postgres_dsn(&dsn).unwrap();
            let pool = PostgresStore::build_pool(&parsed).unwrap();
            let client = pool.get().await.unwrap();
            client
                .batch_execute(&format!("CREATE SCHEMA {schema};"))
                .await
                .unwrap();
        }

        // 1. First open_rw initializes schema completely.
        let store1 = PostgresStore::open_rw(&scoped_dsn).await.unwrap();
        drop(store1);

        // 2. While another session holds ROW EXCLUSIVE on activity_events (conflicting with
        //    CREATE INDEX SHARE locks), a second open_rw on the ready database MUST succeed
        //    immediately without waiting!
        let parsed_scoped = parse_postgres_dsn(&scoped_dsn).unwrap();
        let holder_pool = PostgresStore::build_pool(&parsed_scoped).unwrap();
        let holder = holder_pool.get().await.unwrap();
        holder
            .batch_execute("BEGIN; LOCK TABLE activity_events IN ROW EXCLUSIVE MODE;")
            .await
            .unwrap();
        let opened =
            tokio::time::timeout(Duration::from_secs(5), PostgresStore::open_rw(&scoped_dsn))
                .await
                .expect("ready open_rw must not block on ROW EXCLUSIVE table lock")
                .unwrap();
        drop(opened);
        holder.batch_execute("ROLLBACK;").await.unwrap();

        // 3. Dropping one index makes the next open_rw detect the gap and recreate it.
        holder
            .batch_execute("DROP INDEX idx_telemetry_turns_model_created;")
            .await
            .unwrap();
        let exists_before: bool = holder
            .query_one(
                "SELECT to_regclass('idx_telemetry_turns_model_created') IS NOT NULL",
                &[],
            )
            .await
            .unwrap()
            .get(0);
        assert!(!exists_before);

        let store_repaired = PostgresStore::open_rw(&scoped_dsn).await.unwrap();
        drop(store_repaired);

        let exists_after: bool = holder
            .query_one(
                "SELECT to_regclass('idx_telemetry_turns_model_created') IS NOT NULL",
                &[],
            )
            .await
            .unwrap()
            .get(0);
        assert!(
            exists_after,
            "open_rw must recreate dropped canonical index"
        );

        let _ = holder
            .batch_execute(&format!("DROP SCHEMA IF EXISTS {schema} CASCADE;"))
            .await;
    }
}

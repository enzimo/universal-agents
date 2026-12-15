//! PostgreSQL telemetry store backed by `tokio-postgres`, `deadpool-postgres`, and pure-Rust
//! `rustls` (`ring` provider, zero OpenSSL/system-libpq runtime dependency).
//!
//! Key invariants:
//! - Libpq URL (`postgres://`, `postgresql://`) and keyword/value DSNs are parsed with strict
//!   setting allowlisting; unknown settings are refused naming ONLY the key name (never values or
//!   passwords, C02/C08).
//! - All 6 libpq `sslmode` values (`disable`, `allow`, `prefer`, `require`, `verify-ca`,
//!   `verify-full`), `sslrootcert`, and `options` (`-c search_path=...`) are supported.
//! - Schema setup and additive 0.9/0.10 upgrades serialize under
//!   `pg_advisory_xact_lock(hashtextextended('schema_setup:ua_telemetry', 0))`, matching Python's
//!   `storage/schema_setup.py`, and inspect `pg_attribute` via `to_regclass` so non-`public`
//!   `search_path` schemas work seamlessly (`storage/table_columns.py`).
//! - `upsert_spans` shares the pure `decide_span_stamp` decision engine with SQLite (C40) and
//!   acquires per-`trace_id` `pg_advisory_xact_lock`s in sorted order to prevent concurrent-writer
//!   races and deadlocks.

use crate::models::{
    Checked, TaskActivityEvent, TelemetryActionEvent, TelemetryScope, TelemetrySpan,
    TelemetryTurnRecord, VisibilityScope,
};
use crate::storage::{
    ACTIVITY_EVENT_COLUMNS, ActivityCollectorHealth, DelegationChildRow, LeadProgressQuery,
    REQUIRED_TELEMETRY_TABLES, RawActivityRow, RecentEventsFilter, RootDelegationSummary,
    SqlDialect, StorageError, TraceStamp, TraceStampLookup, aggregate_root_delegations,
    canonical_schema_sql, decide_span_stamp, reconstruct_activity_event,
};
use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use percent_encoding::percent_decode_str;
use rustls::client::WebPkiServerVerifier;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{
    CertificateError, ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme,
};
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio_postgres::config::{ChannelBinding, SslMode as PgSslMode, TargetSessionAttrs};
use tokio_postgres::types::ToSql;
use tokio_postgres::{Config as PgConfig, NoTls, Row, Transaction};
use tokio_postgres_rustls::MakeRustlsConnect;

const POSTGRES_MAX_POOL_SIZE: usize = 16;
const SCHEMA_SETUP_LOCK_KEY: &str = "schema_setup:ua_telemetry";

const SELECT_EVENT_COLUMNS: &str = "activity_event_id, created_at, sequence, team_id, \
    manager_agent_id, manager_name, top_level_task_id, task_id, parent_task_id, \
    objective_id, objective_title, correlation_id, conversation_id, session_key, \
    agent_id, agent_name, named_agent_type, activity_type, stage, summary, detail, \
    user_visible, trace_id, span_id, details_json, full_event_json";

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
            other => Err(StorageError::InvalidArgument(format!(
                "Unsupported PostgreSQL sslmode '{other}'. Expected one of: disable, allow, prefer, require, verify-ca, verify-full."
            ))),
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
/// Refuses unknown settings with an error naming ONLY the setting key (never the value or
/// password).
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
    } else {
        parse_keyword_dsn_into_params(trimmed, &mut params)?;
    }

    let mut cfg = PgConfig::new();
    let mut host_display = String::from("localhost");
    let mut has_host = false;
    let mut port: u16 = 5432;
    let mut dbname_display = String::new();
    let mut ssl_mode = PostgresSslMode::Prefer;
    let mut ssl_root_cert: Option<String> = None;
    let mut options: Option<String> = None;
    let mut app_name_set = false;

    // Sort keys so validation errors are deterministic.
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
            }
            "sslrootcert" => {
                let cert = value.trim().to_string();
                if !cert.is_empty() {
                    ssl_root_cert = Some(cert);
                }
            }
            "options" => {
                if !value.is_empty() {
                    cfg.options(&value);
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
                    cfg.connect_timeout(Duration::from_secs(secs));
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
                other => {
                    return Err(StorageError::InvalidArgument(format!(
                        "Unsupported PostgreSQL channel_binding '{other}'. Expected disable, prefer, or require."
                    )));
                }
            },
            "target_session_attrs" => match value.trim().to_ascii_lowercase().as_str() {
                "any" => {
                    cfg.target_session_attrs(TargetSessionAttrs::Any);
                }
                "read-write" => {
                    cfg.target_session_attrs(TargetSessionAttrs::ReadWrite);
                }
                other => {
                    return Err(StorageError::InvalidArgument(format!(
                        "Unsupported PostgreSQL target_session_attrs '{other}'. Expected any or read-write."
                    )));
                }
            },
            unknown => {
                // C02/C08: Name ONLY the unknown key (capped/sanitized); never echo value or password.
                let safe_key: String = unknown
                    .chars()
                    .take(64)
                    .map(|c| if c.is_ascii_graphic() { c } else { '?' })
                    .collect();
                return Err(StorageError::InvalidArgument(format!(
                    "Unsupported PostgreSQL DSN setting '{safe_key}'. Supported settings: host, hostaddr, port, user, password, dbname, sslmode, sslrootcert, options, connect_timeout, application_name, channel_binding, target_session_attrs."
                )));
            }
        }
    }

    if !has_host {
        cfg.host("localhost");
    }
    if !app_name_set {
        cfg.application_name("ua-telemetry");
    }

    // Map libpq sslmode to tokio-postgres SslMode.
    // Note: tokio-postgres negotiates TLS with Prefer (for allow/prefer) or Require (for
    // require/verify-ca/verify-full); certificate verification strength is enforced by our
    // rustls ClientConfig below.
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
        options,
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
                        return Err(StorageError::InvalidArgument(format!(
                            "PostgreSQL DSN value for '{key}' ends with trailing backslash."
                        )));
                    }
                } else if c == '\'' {
                    closed = true;
                    break;
                } else {
                    value.push(c);
                }
            }
            if !closed {
                return Err(StorageError::InvalidArgument(format!(
                    "PostgreSQL DSN value for '{key}' has an unterminated single quote."
                )));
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

/// Certificate verifier for libpq `sslmode=verify-ca`: verifies the certificate chain, expiry,
/// and TLS handshake signatures against the trusted root store while permitting hostname mismatch.
#[derive(Debug)]
struct VerifyCaOnlyVerifier {
    inner: Arc<WebPkiServerVerifier>,
}

impl ServerCertVerifier for VerifyCaOnlyVerifier {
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
            )) => Ok(ServerCertVerified::assertion()),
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

/// Certificate verifier for libpq `sslmode=allow|prefer|require` without `sslrootcert`:
/// encrypts the transport without rejecting self-signed certificates (matching libpq).
#[derive(Debug)]
struct EncryptedNoVerifyCertVerifier {
    schemes: Vec<SignatureScheme>,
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
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.schemes.clone()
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

fn load_root_cert_store(ssl_root_cert: Option<&str>) -> Result<RootCertStore, StorageError> {
    let mut store = RootCertStore::empty();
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
        for cert_res in rustls_pemfile::certs(&mut reader) {
            let cert = cert_res.map_err(|err| {
                StorageError::InvalidArgument(format!(
                    "Invalid PEM certificate in sslrootcert '{}': {err}",
                    path.display()
                ))
            })?;
            store.add(cert).map_err(|err| {
                StorageError::InvalidArgument(format!(
                    "Unusable certificate in sslrootcert '{}': {err}",
                    path.display()
                ))
            })?;
            added += 1;
        }
        if added == 0 {
            return Err(StorageError::InvalidArgument(format!(
                "PostgreSQL sslrootcert '{}' contains no PEM certificates.",
                path.display()
            )));
        }
        return Ok(store);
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
    Ok(store)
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
            let roots = load_root_cert_store(ssl_root_cert)?;
            builder.with_root_certificates(roots).with_no_client_auth()
        }
        PostgresSslMode::VerifyCa => {
            let roots = Arc::new(load_root_cert_store(ssl_root_cert)?);
            let webpki = WebPkiServerVerifier::builder_with_provider(roots, Arc::clone(&provider))
                .build()
                .map_err(|err| {
                    StorageError::Database(format!("Failed to build CA verifier: {err}"))
                })?;
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(VerifyCaOnlyVerifier { inner: webpki }))
                .with_no_client_auth()
        }
        PostgresSslMode::Require if ssl_root_cert.is_some() => {
            let roots = Arc::new(load_root_cert_store(ssl_root_cert)?);
            let webpki = WebPkiServerVerifier::builder_with_provider(roots, Arc::clone(&provider))
                .build()
                .map_err(|err| {
                    StorageError::Database(format!("Failed to build CA verifier: {err}"))
                })?;
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(VerifyCaOnlyVerifier { inner: webpki }))
                .with_no_client_auth()
        }
        PostgresSslMode::Allow | PostgresSslMode::Prefer | PostgresSslMode::Require => {
            let schemes = provider
                .signature_verification_algorithms
                .supported_schemes();
            builder
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(EncryptedNoVerifyCertVerifier {
                    schemes,
                }))
                .with_no_client_auth()
        }
    };

    Ok(Some(config))
}

fn map_pg_err(err: tokio_postgres::Error) -> StorageError {
    if let Some(db) = err.as_db_error() {
        StorageError::Database(format!(
            "PostgreSQL error ({}): {}",
            db.code().code(),
            db.message()
        ))
    } else {
        StorageError::Database(format!("PostgreSQL client error: {err}"))
    }
}

fn map_pool_err(err: deadpool_postgres::PoolError) -> StorageError {
    StorageError::Database(format!("PostgreSQL pool error: {err}"))
}

fn to_pg_i32(field: &str, value: i64) -> Result<i32, StorageError> {
    i32::try_from(value).map_err(|_| {
        StorageError::InvalidArgument(format!(
            "{field} value {value} exceeds PostgreSQL INTEGER range."
        ))
    })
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
            .runtime(Runtime::Tokio1)
            .build()
            .map_err(|err| {
                StorageError::Database(format!("Failed to build PostgreSQL pool: {err}"))
            })
    }

    /// Open PostgreSQL read-write, run serialized schema setup/0.9-0.10 column upgrades under
    /// `pg_advisory_xact_lock`, and seed `telemetry_seq`.
    pub async fn open_rw(dsn: &str) -> Result<Self, StorageError> {
        let parsed = parse_postgres_dsn(dsn)?;
        let redacted_target = parsed.redacted_target();
        let pool = Self::build_pool(&parsed)?;
        let mut client = pool.get().await.map_err(map_pool_err)?;
        init_postgres_schema(&mut client).await?;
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
        let client = pool.get().await.map_err(map_pool_err)?;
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

    /// Persist curated activity events (leaving `full_event_json` empty for new rows while
    /// assigning monotonic `ingest_seq` only for newly inserted rows).
    pub async fn upsert_activity_events(
        &self,
        events: Vec<TaskActivityEvent>,
    ) -> Result<usize, StorageError> {
        self.require_writable()?;
        if events.is_empty() {
            return Ok(0);
        }
        let mut client = self.pool.get().await.map_err(map_pool_err)?;
        let tx = client.transaction().await.map_err(map_pg_err)?;
        let mut inserted = 0usize;

        for event in events {
            let exists = tx
                .query_opt(
                    "SELECT 1 FROM activity_events WHERE activity_event_id = $1 LIMIT 1",
                    &[&event.activity_event_id],
                )
                .await
                .map_err(map_pg_err)?
                .is_some();
            if exists {
                continue;
            }
            let seq = next_ingest_seq_pg(&tx).await?;
            let sequence_i32 = to_pg_i32("activity_events.sequence", event.sequence)?;
            let user_visible_i32: i32 = if event.user_visible { 1 } else { 0 };
            let details_json = serde_json::to_string(&event.details)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let activity_type = event.activity_type.as_str();
            let stage = event.stage.as_str();
            let empty_full = "";
            let changed = tx
                .execute(
                    "INSERT INTO activity_events (
                        activity_event_id, created_at, sequence, team_id, manager_agent_id,
                        manager_name, top_level_task_id, task_id, parent_task_id, objective_id,
                        objective_title, correlation_id, conversation_id, session_key, agent_id,
                        agent_name, named_agent_type, activity_type, stage, summary, detail,
                        user_visible, trace_id, span_id, details_json, full_event_json, ingest_seq
                    ) VALUES (
                        $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15,
                        $16, $17, $18, $19, $20, $21, $22, $23, $24, $25, $26, $27
                    ) ON CONFLICT (activity_event_id) DO NOTHING",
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
        let client = self.pool.get().await.map_err(map_pool_err)?;
        let limit = filter.limit.clamp(1, 500) as i64;
        let mut sql = format!("SELECT {SELECT_EVENT_COLUMNS} FROM activity_events WHERE 1=1");
        let mut params: Vec<Box<dyn ToSql + Sync + Send>> = Vec::new();
        let mut idx = 1usize;

        if let Some(team_id) = filter.team_id {
            sql.push_str(&format!(" AND team_id = ${idx}"));
            params.push(Box::new(team_id));
            idx += 1;
        }
        if let Some(uv) = filter.user_visible {
            sql.push_str(&format!(" AND user_visible = ${idx}"));
            params.push(Box::new(if uv { 1i32 } else { 0i32 }));
            idx += 1;
        }
        if let Some(root_id) = filter.top_level_task_id {
            sql.push_str(&format!(" AND top_level_task_id = ${idx}"));
            params.push(Box::new(root_id));
            idx += 1;
        }
        if let Some(obj_id) = filter.objective_id {
            sql.push_str(&format!(" AND objective_id = ${idx}"));
            params.push(Box::new(obj_id));
            idx += 1;
        }
        if let Some(agent_id) = filter.agent_id {
            sql.push_str(&format!(" AND agent_id = ${idx}"));
            params.push(Box::new(agent_id));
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
        let client = self.pool.get().await.map_err(map_pool_err)?;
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
        let client = self.pool.get().await.map_err(map_pool_err)?;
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
        let client = self.pool.get().await.map_err(map_pool_err)?;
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
        let client = self.pool.get().await.map_err(map_pool_err)?;
        let row = client
            .query_one(
                "SELECT COUNT(*)::BIGINT, COUNT(DISTINCT team_id)::BIGINT, MAX(created_at) \
                 FROM activity_events",
                &[],
            )
            .await
            .map_err(map_pg_err)?;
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
        let mut client = self.pool.get().await.map_err(map_pool_err)?;
        let tx = client.transaction().await.map_err(map_pg_err)?;
        let mut inserted = 0usize;

        for checked in turns {
            let turn = checked.into_inner();
            let exists = tx
                .query_opt(
                    "SELECT 1 FROM telemetry_turns WHERE turn_id = $1 LIMIT 1",
                    &[&turn.turn_id],
                )
                .await
                .map_err(map_pg_err)?
                .is_some();
            if exists {
                continue;
            }
            let seq = next_ingest_seq_pg(&tx).await?;
            let metadata_json = serde_json::to_string(&turn.metadata)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let visibility = turn.visibility_scope.as_str();
            let usage_status = turn.usage_status.as_str();
            let failover_i32: i32 = if turn.failover_occurred { 1 } else { 0 };
            let changed = tx
                .execute(
                    "INSERT INTO telemetry_turns (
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
                    ) ON CONFLICT (turn_id) DO NOTHING",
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
        let mut client = self.pool.get().await.map_err(map_pool_err)?;
        let tx = client.transaction().await.map_err(map_pg_err)?;
        let mut inserted = 0usize;

        for checked in actions {
            let action = checked.into_inner();
            let exists = tx
                .query_opt(
                    "SELECT 1 FROM telemetry_actions WHERE action_event_id = $1 LIMIT 1",
                    &[&action.action_event_id],
                )
                .await
                .map_err(map_pg_err)?
                .is_some();
            if exists {
                continue;
            }
            let seq = next_ingest_seq_pg(&tx).await?;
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
                    "INSERT INTO telemetry_actions (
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
                    ) ON CONFLICT (action_event_id) DO NOTHING",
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

    /// Persist metadata-only OTLP spans using the shared `decide_span_stamp` state machine (C40)
    /// and sorted per-`trace_id` transaction-level advisory locks so concurrent writers never race
    /// or deadlock.
    pub async fn upsert_spans(
        &self,
        spans: Vec<Checked<TelemetrySpan>>,
    ) -> Result<usize, StorageError> {
        self.require_writable()?;
        if spans.is_empty() {
            return Ok(0);
        }
        let mut client = self.pool.get().await.map_err(map_pool_err)?;
        let tx = client.transaction().await.map_err(map_pg_err)?;

        // C40: Acquire transaction-level advisory locks per trace_id in sorted order to avoid
        // deadlocks and serialize concurrent writers operating on the same trace.
        let sorted_traces: BTreeSet<String> =
            spans.iter().map(|s| s.inner().trace_id.clone()).collect();
        for trace_id in &sorted_traces {
            let lock_key = format!("ua_telemetry:trace_stamp:{trace_id}");
            tx.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                &[&lock_key],
            )
            .await
            .map_err(map_pg_err)?;
        }

        let mut inserted = 0usize;
        let mut trace_cache: HashMap<String, TraceStampLookup> = HashMap::new();

        for checked in spans {
            let mut span = checked.into_inner();
            let exists = tx
                .query_opt(
                    "SELECT 1 FROM telemetry_spans WHERE span_row_id = $1 LIMIT 1",
                    &[&span.span_row_id],
                )
                .await
                .map_err(map_pg_err)?
                .is_some();
            if exists {
                continue;
            }

            let existing_stamp = if let Some(cached) = trace_cache.get(&span.trace_id) {
                cached.clone()
            } else {
                let looked_up = lookup_trace_stamp_pg(&tx, &span.trace_id).await?;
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

            let seq = next_ingest_seq_pg(&tx).await?;
            let attrs_json = serde_json::to_string(&span.attributes)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let events_json = serde_json::to_string(&span.events)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let resource_json = serde_json::to_string(&span.resource)
                .map_err(|err| StorageError::Serialization(err.to_string()))?;
            let visibility = span.visibility_scope.as_str();

            let changed = tx
                .execute(
                    "INSERT INTO telemetry_spans (
                        span_row_id, ingest_seq, trace_id, span_id, parent_span_id,
                        service_name, scope_name, name, kind, start_time_unix_nano,
                        end_time_unix_nano, duration_ms, status_code, status_message,
                        created_at, team_id, owner_canonical_user_id, visibility_scope,
                        top_level_task_id, task_id, agent_id, attributes_json, events_json,
                        resource_json
                    ) VALUES (
                        $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14,
                        $15, $16, $17, $18, $19, $20, $21, $22, $23, $24
                    ) ON CONFLICT (span_row_id) DO NOTHING",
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
                    let effective_team = if span.team_id.is_some() {
                        span.team_id.clone()
                    } else {
                        tx.query_opt(
                            "SELECT team_id FROM telemetry_spans
                             WHERE trace_id = $1
                               AND visibility_scope = 'private_unowned'
                               AND team_id IS NOT NULL
                             ORDER BY ingest_seq ASC, span_id ASC
                             LIMIT 1",
                            &[&span.trace_id],
                        )
                        .await
                        .map_err(map_pg_err)?
                        .and_then(|r| r.try_get::<_, Option<String>>(0).ok().flatten())
                    };
                    tx.execute(
                        "UPDATE telemetry_spans
                         SET visibility_scope = $1,
                             owner_canonical_user_id = $2,
                             team_id = COALESCE(team_id, $3)
                         WHERE trace_id = $4
                           AND visibility_scope = 'private_unowned'
                           AND ($3::TEXT IS NULL OR team_id IS NULL OR team_id = $3)",
                        &[
                            &visibility,
                            &span.owner_canonical_user_id,
                            &effective_team,
                            &span.trace_id,
                        ],
                    )
                    .await
                    .map_err(map_pg_err)?;
                    if span.team_id.is_none() && effective_team.is_some() {
                        backfill_team = effective_team.clone();
                        final_cache_state = TraceStampLookup::Unanimous(TraceStamp {
                            visibility: span.visibility_scope,
                            owner: span.owner_canonical_user_id.clone(),
                            team_id: effective_team,
                        });
                    }
                }

                if let Some(team) = backfill_team {
                    tx.execute(
                        "UPDATE telemetry_spans
                         SET team_id = $1
                         WHERE trace_id = $2
                           AND visibility_scope != 'private_unowned'
                           AND team_id IS NULL",
                        &[&team, &span.trace_id],
                    )
                    .await
                    .map_err(map_pg_err)?;
                }

                trace_cache.insert(span.trace_id.clone(), final_cache_state);
            }
        }
        tx.commit().await.map_err(map_pg_err)?;
        Ok(inserted)
    }

    pub async fn current_max_seq(&self) -> Result<i64, StorageError> {
        let client = self.pool.get().await.map_err(map_pool_err)?;
        let row = client
            .query_one(
                "SELECT COALESCE(MAX(current_seq), 0)::BIGINT FROM telemetry_seq",
                &[],
            )
            .await
            .map_err(map_pg_err)?;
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
        let client = self.pool.get().await.map_err(map_pool_err)?;
        let filters_json = serde_json::to_string(&scope.filters)
            .map_err(|err| StorageError::Serialization(err.to_string()))?;
        client
            .execute(
                "INSERT INTO telemetry_scopes (
                    scope_id, name, description, created_at, created_by, team_id,
                    through_sequence, filters_json
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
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
        let client = self.pool.get().await.map_err(map_pool_err)?;
        let rows = match team_id {
            Some(team) => client
                .query(
                    "SELECT scope_id, name, description, created_at, created_by, team_id,
                                through_sequence, filters_json
                         FROM telemetry_scopes
                         WHERE team_id = $1
                         ORDER BY created_at DESC",
                    &[&team],
                )
                .await
                .map_err(map_pg_err)?,
            None => client
                .query(
                    "SELECT scope_id, name, description, created_at, created_by, team_id,
                                through_sequence, filters_json
                         FROM telemetry_scopes
                         ORDER BY created_at DESC",
                    &[],
                )
                .await
                .map_err(map_pg_err)?,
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
        let client = self.pool.get().await.map_err(map_pool_err)?;
        let row = client
            .query_opt(
                "SELECT scope_id, name, description, created_at, created_by, team_id,
                        through_sequence, filters_json
                 FROM telemetry_scopes
                 WHERE scope_id = $1",
                &[&scope_id],
            )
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
}

async fn next_ingest_seq_pg(tx: &Transaction<'_>) -> Result<i64, StorageError> {
    let row = tx
        .query_one(
            "UPDATE telemetry_seq SET current_seq = current_seq + 1 WHERE id = 1 RETURNING current_seq",
            &[],
        )
        .await
        .map_err(map_pg_err)?;
    row.try_get(0).map_err(map_pg_err)
}

async fn lookup_trace_stamp_pg(
    tx: &Transaction<'_>,
    trace_id: &str,
) -> Result<TraceStampLookup, StorageError> {
    let scope_rows = tx
        .query(
            "SELECT DISTINCT visibility_scope, owner_canonical_user_id
             FROM telemetry_spans
             WHERE trace_id = $1 AND visibility_scope != 'private_unowned'
             LIMIT 2",
            &[&trace_id],
        )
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
        .query(
            "SELECT DISTINCT team_id
             FROM telemetry_spans
             WHERE trace_id = $1 AND visibility_scope != 'private_unowned' AND team_id IS NOT NULL
             LIMIT 2",
            &[&trace_id],
        )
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

async fn init_postgres_schema(client: &mut deadpool_postgres::Object) -> Result<(), StorageError> {
    let tx = client.transaction().await.map_err(map_pg_err)?;
    tx.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        &[&SCHEMA_SETUP_LOCK_KEY],
    )
    .await
    .map_err(map_pg_err)?;

    tx.batch_execute(&canonical_schema_sql(SqlDialect::Postgres))
        .await
        .map_err(map_pg_err)?;

    let existing_cols = postgres_column_names(&tx, "activity_events").await?;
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

    tx.execute(
        "INSERT INTO telemetry_seq (id, current_seq) VALUES (1, 0) ON CONFLICT (id) DO NOTHING",
        &[],
    )
    .await
    .map_err(map_pg_err)?;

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
    .map_err(map_pg_err)?;

    tx.commit().await.map_err(map_pg_err)?;
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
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
        assert_eq!(parsed.options.as_deref(), Some("-c search_path=ua_team_a"));
        let target = parsed.redacted_target();
        assert_eq!(
            target,
            "postgres://db.example.internal:5433/ua_telemetry?sslmode=verify-full"
        );
        assert!(!target.contains("ua_user"));
        assert!(!target.contains("s@cr:t"));

        // Keyword/value form with escaped single quotes in password and spaces in options.
        let kw = "host=127.0.0.1 port=5432 user=ua password='my\\'secret' dbname=ua_db sslmode=verify-ca options='-c search_path=custom_schema'";
        let parsed_kw = parse_postgres_dsn(kw).unwrap();
        assert_eq!(parsed_kw.host_display, "127.0.0.1");
        assert_eq!(parsed_kw.port, 5432);
        assert_eq!(parsed_kw.dbname_display, "ua_db");
        assert_eq!(parsed_kw.ssl_mode, PostgresSslMode::VerifyCa);
        assert_eq!(
            parsed_kw.options.as_deref(),
            Some("-c search_path=custom_schema")
        );

        // IPv6 URI form.
        let v6 = "postgres://[::1]:5434/testdb?sslmode=disable";
        let parsed_v6 = parse_postgres_dsn(v6).unwrap();
        assert_eq!(parsed_v6.host_display, "::1");
        assert_eq!(parsed_v6.port, 5434);
        assert_eq!(parsed_v6.ssl_mode, PostgresSslMode::Disable);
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
        assert!(!msg_kw.contains(secret));
    }

    #[test]
    fn builds_rustls_configs_for_all_sslmodes_and_validates_sslrootcert() {
        const TEST_CA_PEM: &str = "\
-----BEGIN CERTIFICATE-----
MIIBYDCCAQWgAwIBAgIUReKnRNmywOidcAYq4WyoSkFVt4swCgYIKoZIzj0EAwIw
JTEjMCEGA1UEAwwadWEtdGVzdC1jYS5leGFtcGxlLmludmFsaWQwHhcNMjYxMjE0
MTY1ODI0WhcNMzYxMjEyMTY1ODI0WjAlMSMwIQYDVQQDDBp1YS10ZXN0LWNhLmV4
YW1wbGUuaW52YWxpZDBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABKBBzbhnC/JX
q1vZ28a9BuMK5KJ5vnOh8Cxh9Tef0+zB/ule/vQzFll3pnUvkO5hTjFp1l+IES+M
/q0H3reWkY2jEzARMA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZIzj0EAwIDSQAwRgIh
AJ78YGlyaqLKyBBvkcRV6ZQMY2YiP9kL2INM7oidnuqfAiEAiacGYSB+TSPapcTQ
86ynJunTasV0+18KNU0UQPcvlv8=
-----END CERTIFICATE-----
";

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

        // Valid custom PEM root certificate succeeds for require, verify-ca, and verify-full.
        let mut valid_pem = NamedTempFile::new().unwrap();
        write!(valid_pem, "{TEST_CA_PEM}").unwrap();
        let pem_path = valid_pem.path().to_str().unwrap();
        for mode in [
            PostgresSslMode::Require,
            PostgresSslMode::VerifyCa,
            PostgresSslMode::VerifyFull,
        ] {
            assert!(
                build_rustls_client_config(mode, Some(pem_path))
                    .unwrap()
                    .is_some(),
                "expected rustls config with custom sslrootcert for {mode:?}"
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
    }

    #[test]
    fn validates_pg_i32_bounds() {
        assert_eq!(to_pg_i32("sequence", 42).unwrap(), 42);
        assert!(matches!(
            to_pg_i32("sequence", i64::MAX),
            Err(StorageError::InvalidArgument(_))
        ));
    }

    /// Optional live PostgreSQL integration test: runs when `UA_TEST_POSTGRES_DSN` is exported
    /// (for example in CI Postgres jobs or local operator Postgres validation).
    #[tokio::test]
    async fn live_postgres_roundtrip_and_trace_stamping_when_configured() {
        let Ok(dsn) = std::env::var("UA_TEST_POSTGRES_DSN") else {
            return;
        };
        let store =
            crate::storage::TelemetryStore::Postgres(PostgresStore::open_rw(&dsn).await.unwrap());
        crate::storage::tests::run_shared_store_contract_suite(&store).await;
        let ro = PostgresStore::open_readonly(&dsn).await.unwrap();
        assert!(ro.get_health().await.is_ok());
        assert!(matches!(
            ro.online_backup(Path::new("/tmp/nope.db")).await,
            Err(StorageError::UnsupportedBackend(_))
        ));
    }
}

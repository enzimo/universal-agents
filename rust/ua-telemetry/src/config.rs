//! Runtime manifest parsing, canonical SHA-256 verification, and secret resolution.
//!
//! Secrets never enter the manifest JSON or CLI arguments. Every secret is referenced
//! by environment variable name (`env_var` / `file_env_var`) and resolved at runtime.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::{Path, PathBuf};

/// Environment variable pointing to the rendered runtime manifest file.
pub const UA_RUNTIME_MANIFEST_ENV: &str = "UA_RUNTIME_MANIFEST";

/// Default preview length cap in characters (metadata + redacted previews policy).
pub const DEFAULT_PREVIEW_MAX_CHARS: usize = 512;

/// Default admin opt-in debug preview length cap in characters.
pub const DEFAULT_DEBUG_PREVIEW_MAX_CHARS: usize = 4096;

/// Default activity retention period in days.
pub const DEFAULT_ACTIVITY_EVENTS_DAYS: u32 = 45;

/// Configuration or manifest validation failure. Never embeds raw secret values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    Io {
        path: String,
        message: String,
    },
    InvalidJson(String),
    InvalidManifest(String),
    HashMismatch {
        expected: String,
        actual: String,
    },
    MissingSecret {
        env_var: String,
        file_env_var: String,
    },
    SecretFileRead {
        env_var: String,
        path: String,
        message: String,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => {
                write!(f, "Could not read manifest file '{path}': {message}")
            }
            Self::InvalidJson(msg) => write!(f, "Manifest is not valid JSON: {msg}"),
            Self::InvalidManifest(msg) => write!(f, "Invalid activity collector manifest: {msg}"),
            Self::HashMismatch { expected, actual } => write!(
                f,
                "Manifest content_sha256 mismatch (expected {expected}, computed {actual}). Regenerate runtime manifests before starting ua-telemetry."
            ),
            Self::MissingSecret {
                env_var,
                file_env_var,
            } => write!(
                f,
                "{env_var} or {file_env_var} must be set to run the activity collector."
            ),
            Self::SecretFileRead {
                env_var,
                path,
                message,
            } => write!(
                f,
                "Could not read secret file from {env_var} ('{path}'): {message}"
            ),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Reference to a secret held in an environment variable or `*_FILE` companion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeSecretReferenceV1 {
    pub env_var: String,
    pub file_env_var: String,
}

impl RuntimeSecretReferenceV1 {
    pub fn for_env(env_var: impl Into<String>) -> Self {
        let name = env_var.into().trim().to_string();
        let file_env_var = format!("{name}_FILE");
        Self {
            env_var: name,
            file_env_var,
        }
    }
}

/// Supported storage backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StorageBackend {
    Sqlite,
    Postgres,
}

/// Storage section inside `ActivityCollectorRuntimeManifestV1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeStorageManifestV1 {
    pub backend: StorageBackend,
    #[serde(default)]
    pub sqlite_path: Option<String>,
    #[serde(default)]
    pub postgres_dsn: Option<RuntimeSecretReferenceV1>,
}

fn default_activity_events_days() -> u32 {
    DEFAULT_ACTIVITY_EVENTS_DAYS
}

fn default_preview_max_chars() -> usize {
    DEFAULT_PREVIEW_MAX_CHARS
}

fn default_debug_preview_max_chars() -> usize {
    DEFAULT_DEBUG_PREVIEW_MAX_CHARS
}

fn default_otlp_ingest_enabled() -> bool {
    true
}

/// Parsed `ActivityCollectorRuntimeManifestV1` JSON document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActivityCollectorRuntimeManifestV1 {
    pub schema_version: u32,
    pub service: String,
    pub source_config_schema_version: u32,
    pub source_config_sha256: String,
    pub content_sha256: String,
    pub team_id: String,
    pub bind_host: String,
    pub bind_port: u16,
    pub user_url_path: String,
    pub admin_url_path: String,
    #[serde(default)]
    pub otel_trace_base_url: Option<String>,
    pub batch_max_events: usize,
    pub storage: RuntimeStorageManifestV1,
    pub user_token: RuntimeSecretReferenceV1,
    pub admin_token: RuntimeSecretReferenceV1,
    pub ingest_token: RuntimeSecretReferenceV1,
    #[serde(default)]
    pub agent_query_token: Option<RuntimeSecretReferenceV1>,
    #[serde(default)]
    pub state_dir: Option<String>,
    #[serde(default)]
    pub retention_record_path: Option<String>,
    #[serde(default)]
    pub retention_grace_state_path: Option<String>,
    #[serde(default = "default_activity_events_days")]
    pub activity_events_days: u32,
    #[serde(default = "default_preview_max_chars")]
    pub preview_max_chars: usize,
    #[serde(default)]
    pub debug_preview_enabled: bool,
    #[serde(default = "default_debug_preview_max_chars")]
    pub debug_preview_max_chars: usize,
    #[serde(default = "default_otlp_ingest_enabled")]
    pub otlp_ingest_enabled: bool,
}

/// Resolved storage target (including resolved Postgres DSN, never logged).
#[derive(Clone, PartialEq, Eq)]
pub enum ResolvedStorageConfig {
    Sqlite { path: PathBuf },
    Postgres { dsn: String },
}

impl fmt::Debug for ResolvedStorageConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sqlite { path } => f.debug_struct("Sqlite").field("path", path).finish(),
            Self::Postgres { .. } => f
                .debug_struct("Postgres")
                .field("dsn", &"[REDACTED]")
                .finish(),
        }
    }
}

/// Fully validated runtime configuration with resolved in-memory secrets.
#[derive(Clone)]
pub struct CollectorRuntimeConfig {
    pub manifest: ActivityCollectorRuntimeManifestV1,
    pub storage: ResolvedStorageConfig,
    pub user_token: String,
    pub admin_token: String,
    pub ingest_token: String,
    /// Optional separate read-only agent query token (C04). When `None`, `/api/agent/telemetry/*`
    /// fails closed without blocking startup on upgraded instances.
    pub agent_query_token: Option<String>,
}

impl fmt::Debug for CollectorRuntimeConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CollectorRuntimeConfig")
            .field("team_id", &self.manifest.team_id)
            .field("bind_host", &self.manifest.bind_host)
            .field("bind_port", &self.manifest.bind_port)
            .field("storage", &self.storage)
            .field("has_agent_query_token", &self.agent_query_token.is_some())
            .finish()
    }
}

impl CollectorRuntimeConfig {
    /// Resolve `state/retention_run_activity_collector.json` path if configured.
    pub fn retention_record_path(&self) -> Option<PathBuf> {
        if let Some(explicit) = self
            .manifest
            .retention_record_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(PathBuf::from(explicit));
        }
        self.manifest
            .state_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|dir| PathBuf::from(dir).join("retention_run_activity_collector.json"))
    }

    /// Resolve `state/retention_run_manager.json` path (read-only grace anchor) if configured.
    pub fn retention_grace_state_path(&self) -> Option<PathBuf> {
        if let Some(explicit) = self
            .manifest
            .retention_grace_state_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(PathBuf::from(explicit));
        }
        self.manifest
            .state_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|dir| PathBuf::from(dir).join("retention_run_manager.json"))
    }
}

fn write_canonical_json(value: &Value, out: &mut String) -> Result<(), ConfigError> {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by_key(|(a, _)| *a);
            out.push('{');
            for (idx, (key, val)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let encoded_key = serde_json::to_string(key)
                    .map_err(|err| ConfigError::InvalidJson(err.to_string()))?;
                out.push_str(&encoded_key);
                out.push(':');
                write_canonical_json(val, out)?;
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out)?;
            }
            out.push(']');
        }
        other => {
            let encoded = serde_json::to_string(other)
                .map_err(|err| ConfigError::InvalidJson(err.to_string()))?;
            out.push_str(&encoded);
        }
    }
    Ok(())
}

/// Compute SHA-256 hex digest of a parsed JSON value in canonical Python-compatible form.
///
/// Matches Python's `json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`
/// explicitly by sorting every object's keys recursively (independent of Cargo feature unification
/// such as `serde_json/preserve_order` enabled by workspace peers), and hashing the parsed `Value`
/// directly without re-serializing typed structs (C09).
pub fn canonical_json_sha256(value: &Value) -> Result<String, ConfigError> {
    let mut serialized = String::new();
    write_canonical_json(value, &mut serialized)?;
    let digest = Sha256::digest(serialized.as_bytes());
    Ok(hex::encode(digest))
}

/// Parse raw manifest JSON, verify its `content_sha256` against the parsed JSON object minus
/// `content_sha256`, and validate structural invariants.
pub fn parse_and_verify_manifest(
    raw_json: &str,
) -> Result<ActivityCollectorRuntimeManifestV1, ConfigError> {
    let mut parsed: Value =
        serde_json::from_str(raw_json).map_err(|err| ConfigError::InvalidJson(err.to_string()))?;
    let object = parsed.as_object_mut().ok_or_else(|| {
        ConfigError::InvalidManifest("manifest root must be a JSON object".into())
    })?;
    let expected_hash = object
        .remove("content_sha256")
        .and_then(|val| val.as_str().map(str::to_string))
        .ok_or_else(|| {
            ConfigError::InvalidManifest("manifest is missing string field content_sha256".into())
        })?;
    if expected_hash.len() != 64
        || !expected_hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(ConfigError::InvalidManifest(
            "content_sha256 must be a 64-character lowercase hex digest".into(),
        ));
    }

    let computed = canonical_json_sha256(&parsed)?;
    if computed != expected_hash {
        return Err(ConfigError::HashMismatch {
            expected: expected_hash,
            actual: computed,
        });
    }

    let manifest: ActivityCollectorRuntimeManifestV1 = serde_json::from_str(raw_json)
        .map_err(|err| ConfigError::InvalidManifest(err.to_string()))?;
    validate_manifest(&manifest)?;
    Ok(manifest)
}

fn validate_manifest(manifest: &ActivityCollectorRuntimeManifestV1) -> Result<(), ConfigError> {
    if manifest.schema_version != 1 {
        return Err(ConfigError::InvalidManifest(format!(
            "unsupported schema_version {} (expected 1)",
            manifest.schema_version
        )));
    }
    if manifest.service != "activity_collector" {
        return Err(ConfigError::InvalidManifest(format!(
            "unexpected service '{}' (expected 'activity_collector')",
            manifest.service
        )));
    }
    if manifest.bind_port == 0 {
        return Err(ConfigError::InvalidManifest(
            "bind_port must be between 1 and 65535".into(),
        ));
    }
    if manifest.batch_max_events == 0 || manifest.batch_max_events > 1_000 {
        return Err(ConfigError::InvalidManifest(
            "batch_max_events must be between 1 and 1000".into(),
        ));
    }
    if manifest.preview_max_chars < 64 || manifest.preview_max_chars > 2_048 {
        return Err(ConfigError::InvalidManifest(
            "preview_max_chars must be between 64 and 2048".into(),
        ));
    }
    if manifest.debug_preview_max_chars < 512 || manifest.debug_preview_max_chars > 16_384 {
        return Err(ConfigError::InvalidManifest(
            "debug_preview_max_chars must be between 512 and 16384".into(),
        ));
    }
    match manifest.storage.backend {
        StorageBackend::Sqlite => {
            let has_path = manifest
                .storage
                .sqlite_path
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty());
            if !has_path || manifest.storage.postgres_dsn.is_some() {
                return Err(ConfigError::InvalidManifest(
                    "sqlite storage requires only sqlite_path".into(),
                ));
            }
        }
        StorageBackend::Postgres => {
            if manifest.storage.sqlite_path.is_some() || manifest.storage.postgres_dsn.is_none() {
                return Err(ConfigError::InvalidManifest(
                    "postgres storage requires only postgres_dsn".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Resolve an environment secret reference (`env_var` first, then `file_env_var`), matching
/// `env_secrets.get_env_with_file_fallback`.
pub fn resolve_secret_ref<F>(
    secret_ref: &RuntimeSecretReferenceV1,
    env_lookup: F,
) -> Result<Option<String>, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(direct) = env_lookup(&secret_ref.env_var) {
        let trimmed = direct.trim();
        if !trimmed.is_empty() {
            return Ok(Some(trimmed.to_string()));
        }
    }
    if let Some(path_str) = env_lookup(&secret_ref.file_env_var) {
        let trimmed_path = path_str.trim();
        if !trimmed_path.is_empty() {
            let content = std::fs::read_to_string(trimmed_path).map_err(|err| {
                ConfigError::SecretFileRead {
                    env_var: secret_ref.file_env_var.clone(),
                    path: trimmed_path.to_string(),
                    message: err.to_string(),
                }
            })?;
            let value = content.trim_end_matches(&['\r', '\n'][..]).trim();
            if !value.is_empty() {
                return Ok(Some(value.to_string()));
            }
        }
    }
    Ok(None)
}

fn require_secret_ref<F>(
    secret_ref: &RuntimeSecretReferenceV1,
    env_lookup: &F,
) -> Result<String, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    resolve_secret_ref(secret_ref, env_lookup)?.ok_or_else(|| ConfigError::MissingSecret {
        env_var: secret_ref.env_var.clone(),
        file_env_var: secret_ref.file_env_var.clone(),
    })
}

/// Load a verified manifest from disk and resolve all required runtime secrets from `env_lookup`.
pub fn load_runtime_config_with_env<F>(
    manifest_path: &Path,
    env_lookup: F,
) -> Result<CollectorRuntimeConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let raw = std::fs::read_to_string(manifest_path).map_err(|err| ConfigError::Io {
        path: manifest_path.display().to_string(),
        message: err.to_string(),
    })?;
    let manifest = parse_and_verify_manifest(&raw)?;
    resolve_runtime_config(manifest, env_lookup)
}

/// Load a verified manifest from disk using the current process environment.
pub fn load_runtime_config(manifest_path: &Path) -> Result<CollectorRuntimeConfig, ConfigError> {
    load_runtime_config_with_env(manifest_path, |key| std::env::var(key).ok())
}

/// Resolve tokens and storage credentials for an already-verified manifest.
pub fn resolve_runtime_config<F>(
    manifest: ActivityCollectorRuntimeManifestV1,
    env_lookup: F,
) -> Result<CollectorRuntimeConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    let user_token = require_secret_ref(&manifest.user_token, &env_lookup)?;
    let admin_token = require_secret_ref(&manifest.admin_token, &env_lookup)?;
    let ingest_token = require_secret_ref(&manifest.ingest_token, &env_lookup)?;
    let agent_query_token = match manifest.agent_query_token.as_ref() {
        Some(secret_ref) => resolve_secret_ref(secret_ref, &env_lookup)?,
        None => None,
    };
    let storage = match manifest.storage.backend {
        StorageBackend::Sqlite => {
            let path = manifest
                .storage
                .sqlite_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ConfigError::InvalidManifest("sqlite storage requires sqlite_path".into())
                })?;
            ResolvedStorageConfig::Sqlite {
                path: PathBuf::from(path),
            }
        }
        StorageBackend::Postgres => {
            let dsn_ref = manifest.storage.postgres_dsn.as_ref().ok_or_else(|| {
                ConfigError::InvalidManifest("postgres storage requires postgres_dsn".into())
            })?;
            let dsn = require_secret_ref(dsn_ref, &env_lookup)?;
            ResolvedStorageConfig::Postgres { dsn }
        }
    };
    Ok(CollectorRuntimeConfig {
        manifest,
        storage,
        user_token,
        admin_token,
        ingest_token,
        agent_query_token,
    })
}

/// Resolve only the storage backend from a verified manifest (for read-only operator CLI commands
/// that do not need HTTP server tokens).
pub fn resolve_storage_only<F>(
    manifest: &ActivityCollectorRuntimeManifestV1,
    env_lookup: F,
) -> Result<ResolvedStorageConfig, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match manifest.storage.backend {
        StorageBackend::Sqlite => {
            let path = manifest
                .storage
                .sqlite_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ConfigError::InvalidManifest("sqlite storage requires sqlite_path".into())
                })?;
            Ok(ResolvedStorageConfig::Sqlite {
                path: PathBuf::from(path),
            })
        }
        StorageBackend::Postgres => {
            let dsn_ref = manifest.storage.postgres_dsn.as_ref().ok_or_else(|| {
                ConfigError::InvalidManifest("postgres storage requires postgres_dsn".into())
            })?;
            let dsn = require_secret_ref(dsn_ref, &env_lookup)?;
            Ok(ResolvedStorageConfig::Postgres { dsn })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;
    use tempfile::tempdir;

    fn sample_manifest_json(extra: Option<(&str, Value)>) -> String {
        let mut obj = json!({
            "schema_version": 1,
            "service": "activity_collector",
            "source_config_schema_version": 12,
            "source_config_sha256": "a".repeat(64),
            "team_id": "team_café_日本語",
            "bind_host": "127.0.0.1",
            "bind_port": 18765,
            "user_url_path": "/user",
            "admin_url_path": "/admin",
            "otel_trace_base_url": null,
            "batch_max_events": 25,
            "storage": {
                "backend": "sqlite",
                "sqlite_path": "/tmp/activity.db",
                "postgres_dsn": null
            },
            "user_token": {
                "env_var": "ACTIVITY_COLLECTOR_USER_TOKEN",
                "file_env_var": "ACTIVITY_COLLECTOR_USER_TOKEN_FILE"
            },
            "admin_token": {
                "env_var": "ACTIVITY_COLLECTOR_ADMIN_TOKEN",
                "file_env_var": "ACTIVITY_COLLECTOR_ADMIN_TOKEN_FILE"
            },
            "ingest_token": {
                "env_var": "ACTIVITY_COLLECTOR_INGEST_TOKEN",
                "file_env_var": "ACTIVITY_COLLECTOR_INGEST_TOKEN_FILE"
            }
        });
        if let Some((k, v)) = extra {
            obj.as_object_mut().unwrap().insert(k.to_string(), v);
        }
        let hash = canonical_json_sha256(&obj).unwrap();
        obj.as_object_mut()
            .unwrap()
            .insert("content_sha256".to_string(), Value::String(hash));
        serde_json::to_string_pretty(&obj).unwrap()
    }

    #[test]
    fn canonical_sha256_matches_python_non_ascii_golden() {
        // Golden digest computed directly by Python runtime_hosting.manifests._sha256:
        // _sha256({"b": "café", "a": "日本語", "n": 1, "u": None})
        let val = json!({"b": "café", "a": "日本語", "n": 1, "u": null});
        assert_eq!(
            canonical_json_sha256(&val).unwrap(),
            "34d8138110d8330763e91f85221f7b1ce6db8ed11a2e95ce582e4b56c7427016"
        );
    }

    #[test]
    fn parse_and_verify_manifest_accepts_valid_and_rejects_tampered() {
        let raw = sample_manifest_json(None);
        let parsed = parse_and_verify_manifest(&raw).unwrap();
        assert_eq!(parsed.team_id, "team_café_日本語");
        assert_eq!(parsed.activity_events_days, DEFAULT_ACTIVITY_EVENTS_DAYS);
        assert_eq!(parsed.preview_max_chars, DEFAULT_PREVIEW_MAX_CHARS);
        assert!(!parsed.debug_preview_enabled);

        let tampered = raw.replace("18765", "18766");
        let err = parse_and_verify_manifest(&tampered).unwrap_err();
        assert!(matches!(err, ConfigError::HashMismatch { .. }));
    }

    #[test]
    fn resolves_env_and_file_fallback_and_never_prints_secrets() {
        let dir = tempdir().unwrap();
        let admin_file = dir.path().join("admin.secret");
        std::fs::write(&admin_file, "super-secret-admin-token\n").unwrap();

        let manifest_path = dir
            .path()
            .join("activity-collector.runtime-manifest.v1.json");
        let pg_manifest = {
            let mut obj: Value = serde_json::from_str(&sample_manifest_json(Some((
                "agent_query_token",
                json!({
                    "env_var": "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN",
                    "file_env_var": "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_FILE"
                }),
            ))))
            .unwrap();
            obj.as_object_mut().unwrap().remove("content_sha256");
            obj["storage"] = json!({
                "backend": "postgres",
                "sqlite_path": null,
                "postgres_dsn": {
                    "env_var": "ACTIVITY_COLLECTOR_POSTGRES_DSN",
                    "file_env_var": "ACTIVITY_COLLECTOR_POSTGRES_DSN_FILE"
                }
            });
            let hash = canonical_json_sha256(&obj).unwrap();
            obj["content_sha256"] = Value::String(hash);
            serde_json::to_string_pretty(&obj).unwrap()
        };
        std::fs::write(&manifest_path, pg_manifest).unwrap();

        let env: HashMap<String, String> = HashMap::from([
            (
                "ACTIVITY_COLLECTOR_USER_TOKEN".into(),
                "user-secret-123".into(),
            ),
            (
                "ACTIVITY_COLLECTOR_ADMIN_TOKEN_FILE".into(),
                admin_file.display().to_string(),
            ),
            (
                "ACTIVITY_COLLECTOR_INGEST_TOKEN".into(),
                "ingest-secret-456".into(),
            ),
            (
                "ACTIVITY_COLLECTOR_POSTGRES_DSN".into(),
                "postgresql://user:super_secret_pw@db.local:5432/collector".into(),
            ),
            (
                "POSTGRES_DSN".into(),
                "postgresql://user:other_pw@db.local:5432/manager".into(),
            ),
        ]);

        let cfg = load_runtime_config_with_env(&manifest_path, |k| env.get(k).cloned()).unwrap();
        assert_eq!(cfg.user_token, "user-secret-123");
        assert_eq!(cfg.admin_token, "super-secret-admin-token");
        assert_eq!(cfg.ingest_token, "ingest-secret-456");
        assert!(cfg.agent_query_token.is_none());
        match &cfg.storage {
            ResolvedStorageConfig::Postgres { dsn } => {
                assert!(dsn.ends_with("/collector"));
            }
            ResolvedStorageConfig::Sqlite { .. } => panic!("expected postgres storage"),
        }
        let debug_str = format!("{cfg:?}");
        assert!(!debug_str.contains("super_secret_pw"));
        assert!(!debug_str.contains("user-secret-123"));
        assert!(!debug_str.contains("super-secret-admin-token"));
    }

    #[test]
    fn missing_required_token_returns_plain_error() {
        let raw = sample_manifest_json(None);
        let manifest = parse_and_verify_manifest(&raw).unwrap();
        let err = resolve_runtime_config(manifest, |_| None).unwrap_err();
        assert_eq!(
            err.to_string(),
            "ACTIVITY_COLLECTOR_USER_TOKEN or ACTIVITY_COLLECTOR_USER_TOKEN_FILE must be set to run the activity collector."
        );
    }
}

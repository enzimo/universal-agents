//! Constant-time HTTP authentication and audience classification for `ua-telemetry`.
//!
//! Security invariants:
//! - Four strictly separated secret audiences: `Ingest`, `User`, `Admin`, and `AgentQuery`.
//!   A token from one audience never authenticates another.
//! - Tokens are compared by SHA-256 digest using `subtle::ConstantTimeEq`, so neither token bytes
//!   nor expected token lengths leak through comparison timing.
//! - URL query parameters are NEVER accepted as credential channels.
//! - `Ingest` and `AgentQuery` accept only `Authorization: Bearer <token>` or
//!   `X-Activity-Collector-Token: <token>` (never Basic auth or `X-Shared-Token`).
//! - `User` and `Admin` accept `Authorization: Bearer <token>`, `Authorization: Basic ...`
//!   (password field), or `X-Shared-Token: <token>`, and emit a `WWW-Authenticate: Basic`
//!   challenge on 401 so browser dashboards and `EventSource` stay header-authenticated.
//! - When `agent_query_token` is unset (`None`), `AgentQuery` fails closed (`403 Forbidden`)
//!   without blocking collector startup on upgraded instances (C04).

use crate::config::CollectorRuntimeConfig;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

pub const INGEST_TOKEN_HEADER: &str = "x-activity-collector-token";
pub const SHARED_TOKEN_HEADER: &str = "x-shared-token";

/// Distinct authorization audiences enforced by the HTTP middleware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthAudience {
    Ingest,
    User,
    Admin,
    AgentQuery,
}

impl AuthAudience {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ingest => "ingest",
            Self::User => "user",
            Self::Admin => "admin",
            Self::AgentQuery => "agent_query",
        }
    }
}

/// Auth rejection returned by the middleware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthRejection {
    Unauthorized(AuthAudience),
    AgentQueryDisabled,
}

impl IntoResponse for AuthRejection {
    fn into_response(self) -> Response {
        match self {
            Self::Unauthorized(audience) => {
                let mut resp = (
                    StatusCode::UNAUTHORIZED,
                    "Missing or invalid shared-secret token.",
                )
                    .into_response();
                if matches!(audience, AuthAudience::User | AuthAudience::Admin) {
                    let challenge = format!(
                        "Basic realm=\"Activity collector {}\", charset=\"UTF-8\"",
                        audience.as_str()
                    );
                    if let Ok(val) = HeaderValue::from_str(&challenge) {
                        resp.headers_mut().insert(header::WWW_AUTHENTICATE, val);
                    }
                }
                resp
            }
            Self::AgentQueryDisabled => (
                StatusCode::FORBIDDEN,
                "Agent telemetry queries are disabled because ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN is not configured.",
            )
                .into_response(),
        }
    }
}

/// Constant-time token verifier storing only SHA-256 digests of the four audience secrets.
#[derive(Clone)]
pub struct CollectorAuth {
    user_digest: [u8; 32],
    admin_digest: [u8; 32],
    ingest_digest: [u8; 32],
    agent_query_digest: Option<[u8; 32]>,
    user_url_path: String,
    admin_url_path: String,
}

impl std::fmt::Debug for CollectorAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CollectorAuth")
            .field("user_url_path", &self.user_url_path)
            .field("admin_url_path", &self.admin_url_path)
            .field("agent_query_enabled", &self.agent_query_digest.is_some())
            .finish()
    }
}

fn sha256_bytes(value: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(value.as_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn constant_time_matches(supplied: Option<&str>, expected_digest: &[u8; 32]) -> bool {
    let candidate = supplied.unwrap_or("");
    let candidate_digest = sha256_bytes(candidate);
    bool::from(candidate_digest.ct_eq(expected_digest)) && !candidate.is_empty()
}

/// Normalize a dashboard URL path so `"user"` and `"/user"` resolve identically.
pub fn normalize_url_path(raw: &str, default_path: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return default_path.to_string();
    }
    if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    }
}

impl CollectorAuth {
    pub fn from_runtime_config(cfg: &CollectorRuntimeConfig) -> Self {
        Self::new(
            &cfg.user_token,
            &cfg.admin_token,
            &cfg.ingest_token,
            cfg.agent_query_token.as_deref(),
            &cfg.manifest.user_url_path,
            &cfg.manifest.admin_url_path,
        )
    }

    pub fn new(
        user_token: &str,
        admin_token: &str,
        ingest_token: &str,
        agent_query_token: Option<&str>,
        user_url_path: &str,
        admin_url_path: &str,
    ) -> Self {
        let agent_query_digest = agent_query_token
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sha256_bytes);
        Self {
            user_digest: sha256_bytes(user_token),
            admin_digest: sha256_bytes(admin_token),
            ingest_digest: sha256_bytes(ingest_token),
            agent_query_digest,
            user_url_path: normalize_url_path(user_url_path, "/user"),
            admin_url_path: normalize_url_path(admin_url_path, "/admin"),
        }
    }

    pub fn user_url_path(&self) -> &str {
        &self.user_url_path
    }

    pub fn admin_url_path(&self) -> &str {
        &self.admin_url_path
    }

    /// Classify which authentication audience protects `path`.
    /// Returns `None` only for unauthenticated liveness probes (`/healthz`) and unmapped paths
    /// (which Axum resolves to 404).
    pub fn classify_audience(&self, path: &str) -> Option<AuthAudience> {
        if path == "/healthz" {
            return None;
        }
        if path.starts_with("/api/activity/")
            || path.starts_with("/api/telemetry/")
            || path == "/v1/traces"
        {
            return Some(AuthAudience::Ingest);
        }
        if path == "/api/agent/telemetry" || path.starts_with("/api/agent/telemetry/") {
            return Some(AuthAudience::AgentQuery);
        }
        if path == self.admin_url_path
            || path == "/api/admin"
            || path.starts_with("/api/admin/")
            || path == "/api/stream/admin"
            || path.starts_with("/api/stream/admin/")
        {
            return Some(AuthAudience::Admin);
        }
        if path == self.user_url_path
            || path == "/api/user"
            || path.starts_with("/api/user/")
            || path == "/api/stream/user"
            || path.starts_with("/api/stream/user/")
        {
            return Some(AuthAudience::User);
        }
        None
    }

    /// Verify HTTP request headers against the required audience.
    /// Query parameters are intentionally ignored.
    pub fn verify_headers(
        &self,
        audience: AuthAudience,
        headers: &HeaderMap,
    ) -> Result<(), AuthRejection> {
        match audience {
            AuthAudience::Ingest => {
                let supplied = extract_token(headers, false, Some(INGEST_TOKEN_HEADER), false);
                if constant_time_matches(supplied.as_deref(), &self.ingest_digest) {
                    Ok(())
                } else {
                    Err(AuthRejection::Unauthorized(AuthAudience::Ingest))
                }
            }
            AuthAudience::User => {
                let supplied = extract_token(headers, true, None, true);
                if constant_time_matches(supplied.as_deref(), &self.user_digest) {
                    Ok(())
                } else {
                    Err(AuthRejection::Unauthorized(AuthAudience::User))
                }
            }
            AuthAudience::Admin => {
                let supplied = extract_token(headers, true, None, true);
                if constant_time_matches(supplied.as_deref(), &self.admin_digest) {
                    Ok(())
                } else {
                    Err(AuthRejection::Unauthorized(AuthAudience::Admin))
                }
            }
            AuthAudience::AgentQuery => {
                let Some(ref expected) = self.agent_query_digest else {
                    return Err(AuthRejection::AgentQueryDisabled);
                };
                let supplied = extract_token(headers, false, Some(INGEST_TOKEN_HEADER), false);
                if constant_time_matches(supplied.as_deref(), expected) {
                    Ok(())
                } else {
                    Err(AuthRejection::Unauthorized(AuthAudience::AgentQuery))
                }
            }
        }
    }
}

/// Extract a token from HTTP headers following the exact Python `ActivityCollectorService` rules:
/// 1. `Authorization: Bearer <token>`
/// 2. (if `include_basic`) `Authorization: Basic <base64(user:password)>` -> password part
/// 3. (if `extra_header`) value of that dedicated header (e.g. `X-Activity-Collector-Token`)
/// 4. (if `include_shared_header`) `X-Shared-Token`
fn extract_token(
    headers: &HeaderMap,
    include_basic: bool,
    extra_header: Option<&str>,
    include_shared_header: bool,
) -> Option<String> {
    if let Some(auth_val) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if auth_val.len() >= 7 && auth_val[..7].eq_ignore_ascii_case("bearer ") {
            let token = auth_val[7..].trim();
            return if token.is_empty() {
                None
            } else {
                Some(token.to_string())
            };
        }
        if include_basic && auth_val.len() >= 6 && auth_val[..6].eq_ignore_ascii_case("basic ") {
            let encoded = auth_val[6..].trim();
            return decode_basic_password(encoded);
        }
    }
    if let Some(name) = extra_header
        && let Some(val) = headers.get(name).and_then(|v| v.to_str().ok())
        && !val.is_empty()
    {
        return Some(val.to_string());
    }
    if include_shared_header
        && let Some(val) = headers
            .get(SHARED_TOKEN_HEADER)
            .and_then(|v| v.to_str().ok())
        && !val.is_empty()
    {
        return Some(val.to_string());
    }
    None
}

fn decode_basic_password(encoded: &str) -> Option<String> {
    let raw = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .ok()?;
    let decoded = String::from_utf8(raw).ok()?;
    let (_user, password) = decoded.split_once(':')?;
    Some(password.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_auth(agent_token: Option<&str>) -> CollectorAuth {
        CollectorAuth::new(
            "user-secret",
            "admin-secret",
            "ingest-secret",
            agent_token,
            "/user",
            "/admin",
        )
    }

    fn hdr(name: &'static str, value: &str) -> HeaderMap {
        let mut map = HeaderMap::new();
        map.insert(name, HeaderValue::from_str(value).unwrap());
        map
    }

    #[test]
    fn classifies_all_audiences_and_custom_dashboard_paths() {
        let auth = CollectorAuth::new("u", "a", "i", Some("q"), "/custom-user", "custom-admin");
        assert_eq!(auth.classify_audience("/healthz"), None);
        assert_eq!(
            auth.classify_audience("/api/activity/events"),
            Some(AuthAudience::Ingest)
        );
        assert_eq!(
            auth.classify_audience("/api/activity/batch"),
            Some(AuthAudience::Ingest)
        );
        assert_eq!(
            auth.classify_audience("/api/telemetry/turns/batch"),
            Some(AuthAudience::Ingest)
        );
        assert_eq!(
            auth.classify_audience("/v1/traces"),
            Some(AuthAudience::Ingest)
        );
        assert_eq!(
            auth.classify_audience("/api/agent/telemetry/system/summary"),
            Some(AuthAudience::AgentQuery)
        );
        assert_eq!(
            auth.classify_audience("/custom-user"),
            Some(AuthAudience::User)
        );
        assert_eq!(
            auth.classify_audience("/api/user/team-summary"),
            Some(AuthAudience::User)
        );
        assert_eq!(
            auth.classify_audience("/api/stream/user"),
            Some(AuthAudience::User)
        );
        assert_eq!(
            auth.classify_audience("/custom-admin"),
            Some(AuthAudience::Admin)
        );
        assert_eq!(
            auth.classify_audience("/api/admin/health"),
            Some(AuthAudience::Admin)
        );
        assert_eq!(
            auth.classify_audience("/api/stream/admin"),
            Some(AuthAudience::Admin)
        );
        // Unrelated prefix-sharing paths must NOT match user/admin accidentally.
        assert_eq!(auth.classify_audience("/api/user_other"), None);
        assert_eq!(auth.classify_audience("/api/admin_other"), None);
    }

    #[test]
    fn enforces_strict_audience_and_header_isolation() {
        let auth = mk_auth(Some("agent-query-secret"));

        // Ingest accepts Bearer and X-Activity-Collector-Token, rejects Basic and X-Shared-Token.
        assert!(
            auth.verify_headers(
                AuthAudience::Ingest,
                &hdr("authorization", "Bearer ingest-secret")
            )
            .is_ok()
        );
        assert!(
            auth.verify_headers(
                AuthAudience::Ingest,
                &hdr(INGEST_TOKEN_HEADER, "ingest-secret")
            )
            .is_ok()
        );
        assert!(
            auth.verify_headers(
                AuthAudience::Ingest,
                &hdr(SHARED_TOKEN_HEADER, "ingest-secret")
            )
            .is_err()
        );
        let basic_ingest = format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode("any:ingest-secret")
        );
        assert!(
            auth.verify_headers(AuthAudience::Ingest, &hdr("authorization", &basic_ingest))
                .is_err()
        );

        // User & Admin accept Bearer, Basic password, and X-Shared-Token, and never cross-authorize.
        let basic_user = format!(
            "Basic {}",
            base64::engine::general_purpose::STANDARD.encode("viewer:user-secret")
        );
        assert!(
            auth.verify_headers(AuthAudience::User, &hdr("authorization", &basic_user))
                .is_ok()
        );
        assert!(
            auth.verify_headers(AuthAudience::User, &hdr(SHARED_TOKEN_HEADER, "user-secret"))
                .is_ok()
        );
        assert!(
            auth.verify_headers(
                AuthAudience::User,
                &hdr("authorization", "Bearer admin-secret")
            )
            .is_err()
        );
        assert!(
            auth.verify_headers(
                AuthAudience::Admin,
                &hdr("authorization", "Bearer user-secret")
            )
            .is_err()
        );
        assert!(
            auth.verify_headers(
                AuthAudience::Admin,
                &hdr("authorization", "Bearer admin-secret")
            )
            .is_ok()
        );

        // AgentQuery requires its own dedicated token; user/admin/ingest tokens are refused.
        assert!(
            auth.verify_headers(
                AuthAudience::AgentQuery,
                &hdr("authorization", "Bearer agent-query-secret")
            )
            .is_ok()
        );
        assert!(
            auth.verify_headers(
                AuthAudience::AgentQuery,
                &hdr(INGEST_TOKEN_HEADER, "agent-query-secret")
            )
            .is_ok()
        );
        for wrong in ["user-secret", "admin-secret", "ingest-secret"] {
            assert!(
                auth.verify_headers(
                    AuthAudience::AgentQuery,
                    &hdr("authorization", &format!("Bearer {wrong}"))
                )
                .is_err()
            );
        }
        // AgentQuery token must never unlock User, Admin, or Ingest.
        for other in [
            AuthAudience::User,
            AuthAudience::Admin,
            AuthAudience::Ingest,
        ] {
            assert!(
                auth.verify_headers(other, &hdr("authorization", "Bearer agent-query-secret"))
                    .is_err()
            );
        }

        // Disabled AgentQuery (None token) fails closed with AgentQueryDisabled (403).
        let no_agent = mk_auth(None);
        assert_eq!(
            no_agent.verify_headers(
                AuthAudience::AgentQuery,
                &hdr("authorization", "Bearer agent-query-secret")
            ),
            Err(AuthRejection::AgentQueryDisabled)
        );
    }

    #[test]
    fn debug_representation_never_leaks_secrets() {
        let auth = mk_auth(Some("super-secret-agent-token"));
        let debug = format!("{auth:?}");
        assert!(!debug.contains("user-secret"));
        assert!(!debug.contains("admin-secret"));
        assert!(!debug.contains("ingest-secret"));
        assert!(!debug.contains("super-secret-agent-token"));
    }
}

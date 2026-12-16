//! Defense-in-depth secret/PII redaction, preview bounding, and metadata-only OTLP filtering.
//!
//! Mirrors the fixed blocked patterns of `knowledge_base.sensitive_content.SensitiveContentRules`
//! and `secure_tool_broker.redaction.SECRET_VALUE_RE` on the Rust ingest boundary, and enforces
//! C01's strict metadata-only allowlist on OTLP trace spans.
//!
//! Scope note (C16): administrators' custom `agent.knowledge.sensitive_content.blocked_patterns`
//! are applied on the Python capture side only; this Rust layer provides the fixed,
//! defense-in-depth boundary for all senders (including non-Python OTLP clients).

use regex::Regex;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::sync::LazyLock;

/// Replacement placeholder for redacted secrets and identity numbers.
pub const REDACTED_MARKER: &str = "[REDACTED]";

/// Maximum byte size of persisted `attributes_json` and `events_json` on an OTLP span (C01).
pub const MAX_SPAN_ATTRIBUTES_JSON_BYTES: usize = 8 * 1024;
pub const MAX_SPAN_EVENTS_JSON_BYTES: usize = 8 * 1024;
pub const MAX_SPAN_RESOURCE_JSON_BYTES: usize = 4 * 1024;
pub const MAX_SPAN_EVENTS: usize = 128;
pub const MAX_OTLP_ARRAY_LEN: usize = 16;
const MAX_OTLP_EVENT_SIZE_SKIPS: usize = 8;
pub const MAX_SPAN_STATUS_MESSAGE_CHARS: usize = 256;

static PRIVATE_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|$)")
        .expect("valid private key regex")
});

/// Matches `secure_tool_broker.redaction.SECRET_VALUE_RE` (C16):
/// - prefixed tokens (`ghp_`, `github_pat_`, `glpat_`, `xox[baprs]_`, `stb_`, `acu_`, `aca_`)
/// - generic 3-part dotted tokens (`32+.16+.16+`, not only `eyJ` JWTs)
/// - `sk-`/`xai-` and `AIza` keys without a trailing Unicode `\b` (matching Python)
static SECRET_VALUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:ghp|github_pat|glpat|xox[baprs]|stb|acu|aca)_[A-Za-z0-9_=-]{12,}\b|\b[A-Za-z0-9_-]{32,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b|\b(?:sk|xai)-[A-Za-z0-9_-]{16,}|\bAIza[A-Za-z0-9_-]{30,}",
    )
    .expect("valid secret token regex")
});

/// Case-sensitive AWS access key ID rule matching `knowledge_base.sensitive_content._AWS_KEY_ID_RE`.
static AWS_KEY_ID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b").expect("valid aws key regex"));

static BEARER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/-]{20,}=*").expect("valid bearer regex")
});

static JWT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
        .expect("valid jwt regex")
});

static URL_CREDENTIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b([a-z][a-z0-9+.-]{1,20}://[^\s:/@]+:)([^\s/@]+)(@[^\s/@]+)")
        .expect("valid url credential regex")
});

static ASSIGNED_SECRET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\b((?:pass(?:word|wd|phrase|code)?|pwd|secret|client[_ -]?secret|api[_ -]?key|access[_ -]?key|secret[_ -]?key|private[_ -]?key|access[_ -]?token|auth[_ -]?token|refresh[_ -]?token|token|pin)\b["']?\s*(?:[:=]|=>)\s*["']?)([^\s"'`,;]{4,})"#,
    )
    .expect("valid assigned secret regex")
});

static PROSE_SECRET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\b((?:pass(?:word|wd|phrase|code)?|pwd|secret|client[_ -]?secret|api[_ -]?key|access[_ -]?key|secret[_ -]?key|private[_ -]?key|access[_ -]?token|auth[_ -]?token|refresh[_ -]?token|token|pin)\s+(?:is|was)\s+["']?)([^\s"'`,;]{4,})"#,
    )
    .expect("valid prose secret regex")
});

static PLACEHOLDER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^(?:<.*|\$.*|\{.*|%.*%|\*+|x{3,}|\.{3,}|\[redacted\]|(?:your|my|the|a|an|example|sample|dummy|placeholder|redacted|changeme|none|null|required|optional|set|unset|stored|hidden|secret|env|true|false)[\w-]*)$",
    )
    .expect("valid placeholder regex")
});

static SSN_SEPARATED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(\d{3})([- ])(\d{2})([- ])(\d{4})\b").expect("valid ssn regex")
});

static SSN_LABELLED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(\b(?:ssn|social security(?: number| no\.?)?)\b\W{0,5})(\d{9})\b")
        .expect("valid labelled ssn regex")
});

static CARD_CANDIDATE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b\d(?:[ -]?\d){12,18}\b").expect("valid card regex"));

static IBAN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
        .expect("valid iban regex")
});

fn looks_secret(value: &str) -> bool {
    if PLACEHOLDER_RE.is_match(value) {
        return false;
    }
    let has_digit = value.chars().any(|c| c.is_ascii_digit());
    let has_symbol = value.chars().any(|c| !c.is_ascii_alphanumeric());
    has_digit || has_symbol || value.len() >= 16
}

fn valid_ssn_parts(area: &str, group: &str, serial: &str) -> bool {
    if area == "000" || area == "666" || area.starts_with('9') {
        return false;
    }
    group != "00" && serial != "0000"
}

fn luhn_ok(digits: &str) -> bool {
    let mut total: u32 = 0;
    for (idx, ch) in digits.chars().rev().enumerate() {
        let Some(mut val) = ch.to_digit(10) else {
            return false;
        };
        if idx % 2 == 1 {
            val *= 2;
            if val > 9 {
                val -= 9;
            }
        }
        total += val;
    }
    total.is_multiple_of(10)
}

fn card_brand_ok(digits: &str) -> bool {
    let len = digits.len();
    if !(13..=19).contains(&len) {
        return false;
    }
    if digits.starts_with('4') {
        return matches!(len, 13 | 16 | 19);
    }
    let two: u32 = digits[..2].parse().unwrap_or(0);
    let three: u32 = digits[..3].parse().unwrap_or(0);
    let four: u32 = digits[..4].parse().unwrap_or(0);
    if (51..=55).contains(&two) || (2221..=2720).contains(&four) {
        return len == 16;
    }
    if two == 34 || two == 37 {
        return len == 15;
    }
    if digits.starts_with("6011") || digits.starts_with("65") || (644..=649).contains(&three) {
        return matches!(len, 16 | 19);
    }
    if (3528..=3589).contains(&four) {
        return (16..=19).contains(&len);
    }
    if matches!(two, 36 | 38 | 39) || (300..=305).contains(&three) {
        return (14..=19).contains(&len);
    }
    false
}

fn iban_ok(candidate: &str) -> bool {
    let compact: String = candidate.chars().filter(|c| *c != ' ').collect();
    if !(15..=34).contains(&compact.len()) {
        return false;
    }
    let rearranged = format!("{}{}", &compact[4..], &compact[..4]);
    let mut rem: u32 = 0;
    for ch in rearranged.chars() {
        if let Some(d) = ch.to_digit(10) {
            rem = (rem * 10 + d) % 97;
        } else if ch.is_ascii_uppercase() {
            let val = (ch as u32) - ('A' as u32) + 10;
            rem = (rem * 100 + val) % 97;
        } else {
            return false;
        }
    }
    rem == 1
}

fn apply_step(text: &mut String, changed: &mut bool, updated: String) {
    if updated != *text {
        *changed = true;
        *text = updated;
    }
}

/// Remove NUL (`U+0000`) characters that PostgreSQL TEXT columns reject (C70, C77(6)).
/// Borrows the input without allocating when no NUL is present.
pub fn strip_nul(text: &str) -> Cow<'_, str> {
    if text.contains('\0') {
        Cow::Owned(text.replace('\0', ""))
    } else {
        Cow::Borrowed(text)
    }
}

/// Redact secrets, credentials, payment cards, IBANs, and SSNs from text.
/// Returns `(redacted_text, changed)`.
pub fn redact_sensitive_text(input: &str) -> (String, bool) {
    if input.is_empty() {
        return (String::new(), false);
    }
    let mut text = strip_nul(input).into_owned();
    let mut changed = false;

    let updated = PRIVATE_KEY_RE
        .replace_all(&text, REDACTED_MARKER)
        .into_owned();
    apply_step(&mut text, &mut changed, updated);

    let updated = SECRET_VALUE_RE
        .replace_all(&text, REDACTED_MARKER)
        .into_owned();
    apply_step(&mut text, &mut changed, updated);

    let updated = AWS_KEY_ID_RE
        .replace_all(&text, REDACTED_MARKER)
        .into_owned();
    apply_step(&mut text, &mut changed, updated);

    let updated = BEARER_RE
        .replace_all(&text, format!("$1{REDACTED_MARKER}"))
        .into_owned();
    apply_step(&mut text, &mut changed, updated);

    let updated = JWT_RE.replace_all(&text, REDACTED_MARKER).into_owned();
    apply_step(&mut text, &mut changed, updated);

    let url_updated = URL_CREDENTIAL_RE
        .replace_all(&text, |caps: &regex::Captures<'_>| {
            let pw = &caps[2];
            if PLACEHOLDER_RE.is_match(pw) {
                caps[0].to_string()
            } else {
                format!("{}{REDACTED_MARKER}{}", &caps[1], &caps[3])
            }
        })
        .into_owned();
    apply_step(&mut text, &mut changed, url_updated);

    for re in [&*ASSIGNED_SECRET_RE, &*PROSE_SECRET_RE] {
        let updated = re
            .replace_all(&text, |caps: &regex::Captures<'_>| {
                let val = &caps[2];
                if looks_secret(val) {
                    format!("{}{REDACTED_MARKER}", &caps[1])
                } else {
                    caps[0].to_string()
                }
            })
            .into_owned();
        apply_step(&mut text, &mut changed, updated);
    }

    let ssn_sep = SSN_SEPARATED_RE
        .replace_all(&text, |caps: &regex::Captures<'_>| {
            if caps[2] == caps[4] && valid_ssn_parts(&caps[1], &caps[3], &caps[5]) {
                REDACTED_MARKER.to_string()
            } else {
                caps[0].to_string()
            }
        })
        .into_owned();
    apply_step(&mut text, &mut changed, ssn_sep);

    let ssn_lbl = SSN_LABELLED_RE
        .replace_all(&text, |caps: &regex::Captures<'_>| {
            let digits = &caps[2];
            if valid_ssn_parts(&digits[..3], &digits[3..5], &digits[5..9]) {
                format!("{}{REDACTED_MARKER}", &caps[1])
            } else {
                caps[0].to_string()
            }
        })
        .into_owned();
    apply_step(&mut text, &mut changed, ssn_lbl);

    let cards = CARD_CANDIDATE_RE
        .replace_all(&text, |caps: &regex::Captures<'_>| {
            let digits: String = caps[0].chars().filter(|c| c.is_ascii_digit()).collect();
            if card_brand_ok(&digits) && luhn_ok(&digits) {
                REDACTED_MARKER.to_string()
            } else {
                caps[0].to_string()
            }
        })
        .into_owned();
    apply_step(&mut text, &mut changed, cards);

    let ibans = IBAN_RE
        .replace_all(&text, |caps: &regex::Captures<'_>| {
            if iban_ok(&caps[0]) {
                REDACTED_MARKER.to_string()
            } else {
                caps[0].to_string()
            }
        })
        .into_owned();
    apply_step(&mut text, &mut changed, ibans);

    (text, changed)
}

/// Truncate text cleanly at a UTF-8 character boundary to at most `max_chars` characters,
/// stripping any embedded NUL characters (C70).
pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let clean = strip_nul(text);
    let count = clean.chars().count();
    if count <= max_chars {
        return clean.into_owned();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let prefix: String = clean.chars().take(max_chars - 1).collect();
    format!("{prefix}…")
}

/// Redact and cap a preview string on the server boundary. Returns `(sanitized, redaction_applied)`.
pub fn sanitize_preview(input: &str, max_chars: usize) -> (String, bool) {
    let (redacted, changed) = redact_sensitive_text(input);
    (truncate_chars(&redacted, max_chars), changed)
}

/// Priority UA ownership/lineage keys that are always extracted before applying the attribute
/// byte cap so a large earlier attribute can never evict ownership metadata (C15).
pub fn is_priority_ua_attribute_key(key: &str) -> bool {
    matches!(
        key,
        "ua.team_id"
            | "ua.owner_canonical_user_id"
            | "ua.visibility_scope"
            | "ua.top_level_task_id"
            | "ua.task_id"
            | "ua.parent_task_id"
            | "ua.objective_id"
            | "ua.agent_id"
            | "ua.agent_name"
            | "ua.named_agent_type"
            | "ua.action_id"
            | "ua.turn_id"
    )
}

/// Allowlisted OTLP span attribute keys kept in `telemetry_spans` (C01, C15: metadata-only by
/// construction).
///
/// Notes:
/// - Matches the exact non-content attribute names emitted by Strands (`strands/telemetry/tracer.py`),
///   including both new dotted cache-token keys (`gen_ai.usage.cache_read.input_tokens`,
///   `gen_ai.usage.cache_creation.input_tokens`) and legacy underscored keys
///   (`gen_ai.usage.cache_read_input_tokens`, `gen_ai.usage.cache_write_input_tokens`), plus
///   latency (`gen_ai.server.time_to_first_token`, `gen_ai.server.request.duration`), tool status
///   (`gen_ai.tool.status`), and cycle correlation (`event_loop.cycle_id`,
///   `event_loop.parent_cycle_id`).
/// - UA wrapper spans (`start_runtime_span` in CP6) standardize on `ua.*` prefixed attributes;
///   all prompt, message, reasoning, tool-argument, tool-result, and tool-definition attributes
///   are strictly excluded.
pub fn is_allowed_otlp_attribute_key(key: &str) -> bool {
    if is_priority_ua_attribute_key(key) {
        return true;
    }
    matches!(
        key,
        "service.name"
            | "service.version"
            | "service.namespace"
            | "deployment.environment"
            | "event_loop.cycle_id"
            | "event_loop.parent_cycle_id"
            | "strands.cancellation.type"
            | "gen_ai.system"
            | "gen_ai.provider.name"
            | "gen_ai.operation.name"
            | "gen_ai.request.model"
            | "gen_ai.response.model"
            | "gen_ai.response.id"
            | "gen_ai.response.finish_reasons"
            | "gen_ai.server.request.duration"
            | "gen_ai.server.time_to_first_token"
            | "gen_ai.event.start_time"
            | "gen_ai.event.end_time"
            | "gen_ai.tool.name"
            | "gen_ai.tool.call.id"
            | "gen_ai.tool.type"
            | "gen_ai.tool.status"
            | "gen_ai.agent.name"
            | "gen_ai.agent.id"
            | "gen_ai.usage.input_tokens"
            | "gen_ai.usage.output_tokens"
            | "gen_ai.usage.prompt_tokens"
            | "gen_ai.usage.completion_tokens"
            | "gen_ai.usage.total_tokens"
            | "gen_ai.usage.cache_read.input_tokens"
            | "gen_ai.usage.cache_creation.input_tokens"
            | "gen_ai.usage.cache_read_input_tokens"
            | "gen_ai.usage.cache_write_input_tokens"
            | "gen_ai.usage.reasoning_tokens"
            | "http.request.method"
            | "http.response.status_code"
            | "url.scheme"
            | "server.address"
            | "server.port"
            | "error.type"
            | "code.function"
            | "code.namespace"
            | "rpc.system"
            | "rpc.service"
            | "rpc.method"
    )
}

/// Allowlisted OTLP resource attribute keys kept in `telemetry_spans.resource_json`.
pub fn is_allowed_otlp_resource_key(key: &str) -> bool {
    matches!(
        key,
        "service.name"
            | "service.version"
            | "service.namespace"
            | "service.instance.id"
            | "deployment.environment"
            | "telemetry.sdk.name"
            | "telemetry.sdk.language"
            | "telemetry.sdk.version"
            | "ua.team_id"
            | "ua.agent_id"
            | "ua.named_agent_type"
    )
}

/// Filter a span attribute map to the strict C01/C15 allowlist in deterministic key order,
/// preserving priority `ua.*` ownership keys first, skipping oversized values instead of aborting
/// the loop, and enforcing `max_json_bytes`.
pub fn filter_otlp_attributes(
    raw: &Map<String, Value>,
    allow_fn: fn(&str) -> bool,
    max_json_bytes: usize,
) -> Value {
    let mut priority_keys: Vec<&String> = Vec::new();
    let mut other_keys: Vec<&String> = Vec::new();
    for k in raw.keys() {
        if !allow_fn(k) {
            continue;
        }
        if is_priority_ua_attribute_key(k) {
            priority_keys.push(k);
        } else {
            other_keys.push(k);
        }
    }
    priority_keys.sort();
    other_keys.sort();

    let mut kept = Map::new();
    for k in priority_keys.into_iter().chain(other_keys) {
        let Some(v) = raw.get(k) else {
            continue;
        };
        let cleaned = sanitize_otlp_scalar_value(v);
        kept.insert(k.clone(), cleaned);
        let over_budget =
            serde_json::to_string(&kept).map_or(usize::MAX, |s| s.len()) > max_json_bytes;
        if over_budget {
            kept.remove(k);
            // Skip oversized value and continue so smaller subsequent keys still fit (C15).
            continue;
        }
    }
    Value::Object(kept)
}

fn sanitize_otlp_scalar_value(v: &Value) -> Value {
    match v {
        Value::String(s) => {
            let (clean, _) = sanitize_preview(s, 256);
            Value::String(clean)
        }
        Value::Array(items) => Value::Array(
            items
                .iter()
                .take(MAX_OTLP_ARRAY_LEN)
                .map(sanitize_otlp_scalar_value)
                .collect(),
        ),
        Value::Object(_) => Value::String("[omitted]".to_string()),
        other => other.clone(),
    }
}

/// Allowlisted attribute keys on safe OTLP span events (single source of truth shared with `otlp.rs`, C83(1)).
pub fn is_allowed_otlp_event_attribute_key(key: &str) -> bool {
    matches!(
        key,
        "exception.type" | "error.type" | "ua.failover.from" | "ua.failover.to"
    )
}

/// Determine whether an OTLP span event is safe metadata (never a `gen_ai.*` message/prompt/choice
/// /tool event, C01).
pub fn is_allowed_otlp_event_name(event_name: &str) -> bool {
    let lower = event_name.trim().to_ascii_lowercase();
    if lower.is_empty() || lower.starts_with("gen_ai.") {
        return false;
    }
    matches!(lower.as_str(), "exception" | "ua.failover" | "ua.retry")
}

/// Validate OTLP event `time_unix_nano`: keep only non-negative integers or ASCII-digit strings
/// (OTLP JSON encoding), normalized as a JSON number; drop anything else (C35).
fn sanitize_otlp_event_time(val: &Value) -> Option<Value> {
    match val {
        Value::Number(n) => n.as_u64().map(|u| Value::Number(u.into())),
        Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
                trimmed.parse::<u64>().ok().map(|u| Value::Number(u.into()))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Filter OTLP span events to safe metadata-only records in O(kept) using a running byte count,
/// capped to `MAX_SPAN_EVENTS` and `MAX_SPAN_EVENTS_JSON_BYTES` (C01, C35, C37).
pub fn filter_otlp_events(raw_events: &[Value]) -> Vec<Value> {
    let mut kept: Vec<Value> = Vec::new();
    let mut running_bytes: usize = 2; // "[]"
    let mut skipped_for_size: usize = 0;

    for event in raw_events {
        if kept.len() >= MAX_SPAN_EVENTS || skipped_for_size >= MAX_OTLP_EVENT_SIZE_SKIPS {
            break;
        }
        let Some(obj) = event.as_object() else {
            continue;
        };
        let name = obj.get("name").and_then(Value::as_str).unwrap_or_default();
        if !is_allowed_otlp_event_name(name) {
            continue;
        }
        let mut clean_event = Map::new();
        clean_event.insert("name".to_string(), Value::String(truncate_chars(name, 128)));
        if let Some(ts) = obj.get("time_unix_nano").and_then(sanitize_otlp_event_time) {
            clean_event.insert("time_unix_nano".to_string(), ts);
        }
        if let Some(attrs) = obj.get("attributes").and_then(Value::as_object) {
            let mut safe_attrs = Map::new();
            let mut sorted_keys: Vec<&String> = attrs.keys().collect();
            sorted_keys.sort();
            for k in sorted_keys {
                if is_allowed_otlp_event_attribute_key(k)
                    && let Some(v) = attrs.get(k)
                {
                    safe_attrs.insert(k.clone(), sanitize_otlp_scalar_value(v));
                }
            }
            if !safe_attrs.is_empty() {
                clean_event.insert("attributes".to_string(), Value::Object(safe_attrs));
            }
        }
        let clean_val = Value::Object(clean_event);
        let event_bytes = serde_json::to_string(&clean_val).map_or(usize::MAX, |s| s.len());
        let sep = if kept.is_empty() { 0 } else { 1 };
        if running_bytes
            .saturating_add(sep)
            .saturating_add(event_bytes)
            > MAX_SPAN_EVENTS_JSON_BYTES
        {
            skipped_for_size += 1;
            continue;
        }
        running_bytes += sep + event_bytes;
        kept.push(clean_val);
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;

    fn repo_fixture(rel: &str) -> Value {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel);
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
        serde_json::from_str(&raw).expect("valid fixture json")
    }

    #[test]
    fn shared_redaction_fixture_matches_rust_and_python_expectations() {
        let fixture = repo_fixture("tests/fixtures/telemetry_redaction_cases.json");
        for case in fixture["must_redact"].as_array().unwrap() {
            let label = case["label"].as_str().unwrap();
            let text = case["text"].as_str().unwrap();
            let secret = case["secret"].as_str().unwrap();
            let (out, changed) = redact_sensitive_text(text);
            assert!(changed, "expected redaction for case {label}");
            assert!(
                !out.contains(secret),
                "secret still visible for case {label}: {out}"
            );
        }
        for case in fixture["must_keep"].as_array().unwrap() {
            let label = case["label"].as_str().unwrap();
            let text = case["text"].as_str().unwrap();
            let (out, changed) = redact_sensitive_text(text);
            assert!(!changed, "unexpected redaction for case {label}: {out}");
            assert_eq!(out, text, "text mutated for case {label}");
        }
    }

    #[test]
    fn sanitize_preview_truncates_utf8_safely() {
        let (out, _) = sanitize_preview("héllo 🌍 world", 8);
        assert_eq!(out.chars().count(), 8);
        assert!(out.ends_with('…'));
    }

    #[test]
    fn strands_recorded_keys_fixture_keeps_metadata_and_drops_content() {
        let fixture = repo_fixture("tests/fixtures/telemetry_otlp_strands_keys.json");
        let mut raw = Map::new();
        for k in fixture["kept"].as_array().unwrap() {
            raw.insert(k.as_str().unwrap().to_string(), json!("meta_val"));
        }
        for k in fixture["dropped"].as_array().unwrap() {
            raw.insert(k.as_str().unwrap().to_string(), json!("private_content"));
        }
        let filtered = filter_otlp_attributes(
            &raw,
            is_allowed_otlp_attribute_key,
            MAX_SPAN_ATTRIBUTES_JSON_BYTES,
        );
        let obj = filtered.as_object().unwrap();
        for k in fixture["kept"].as_array().unwrap() {
            let key = k.as_str().unwrap();
            assert!(
                obj.contains_key(key),
                "expected Strands metadata key {key} to be kept"
            );
        }
        for k in fixture["dropped"].as_array().unwrap() {
            let key = k.as_str().unwrap();
            assert!(
                !obj.contains_key(key),
                "expected Strands content key {key} to be dropped"
            );
        }
    }

    #[test]
    fn otlp_attribute_byte_cap_preserves_ua_keys_and_skips_oversized_entries() {
        let big_array: Vec<Value> = (0..16).map(|_| json!("x".repeat(250))).collect();
        let attrs = json!({
            "gen_ai.response.finish_reasons": big_array,
            "gen_ai.request.model": "claude-sonnet-4",
            "gen_ai.usage.input_tokens": 123,
            "ua.owner_canonical_user_id": "alice",
            "ua.visibility_scope": "person"
        });
        // Tight cap that cannot fit `big_array` (~4000 bytes) but easily fits ownership + scalars.
        let filtered = filter_otlp_attributes(
            attrs.as_object().unwrap(),
            is_allowed_otlp_attribute_key,
            256,
        );
        let obj = filtered.as_object().unwrap();
        assert_eq!(obj.get("ua.owner_canonical_user_id"), Some(&json!("alice")));
        assert_eq!(obj.get("ua.visibility_scope"), Some(&json!("person")));
        assert_eq!(
            obj.get("gen_ai.request.model"),
            Some(&json!("claude-sonnet-4"))
        );
        assert_eq!(obj.get("gen_ai.usage.input_tokens"), Some(&json!(123)));
        assert!(!obj.contains_key("gen_ai.response.finish_reasons"));
    }

    #[test]
    fn otlp_event_filter_drops_gen_ai_messages_and_keeps_safe_metadata() {
        let events = vec![
            json!({"name": "gen_ai.user.message", "attributes": {"content": "private prompt"}}),
            json!({"name": "gen_ai.choice", "attributes": {"message": "private reasoning"}}),
            json!({"name": "gen_ai.tool.message", "attributes": {"content": "tool output"}}),
            json!({"name": "exception", "time_unix_nano": "1700000000000000000", "attributes": {"exception.type": "TimeoutError", "exception.message": "leaked user input"}}),
            // C35: Non-numeric time_unix_nano payloads must be stripped.
            json!({"name": "exception", "time_unix_nano": "PRIVATE MESSAGE password=hunter2", "attributes": {"exception.type": "BadTsString"}}),
            json!({"name": "exception", "time_unix_nano": {"content": "PRIVATE TOOL RESULT"}, "attributes": {"exception.type": "BadTsObj"}}),
        ];
        let kept = filter_otlp_events(&events);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0]["name"], json!("exception"));
        assert_eq!(kept[0]["time_unix_nano"], json!(1700000000000000000u64));
        assert_eq!(
            kept[0]["attributes"]["exception.type"],
            json!("TimeoutError")
        );
        assert!(kept[0]["attributes"].get("exception.message").is_none());
        assert!(kept[1].get("time_unix_nano").is_none());
        assert!(kept[2].get("time_unix_nano").is_none());

        // C37: Capped at MAX_SPAN_EVENTS in O(kept).
        let many: Vec<Value> = (0..300)
            .map(|i| json!({"name": "exception", "time_unix_nano": i}))
            .collect();
        let capped = filter_otlp_events(&many);
        assert_eq!(capped.len(), MAX_SPAN_EVENTS);
        assert!(serde_json::to_string(&capped).unwrap().len() <= MAX_SPAN_EVENTS_JSON_BYTES);
    }
}

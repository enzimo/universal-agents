//! Defense-in-depth secret/PII redaction, preview bounding, and metadata-only OTLP filtering.
//!
//! Mirrors `knowledge_base.sensitive_content.SensitiveContentRules` and
//! `secure_tool_broker.redaction.SECRET_VALUE_RE` on the Rust ingest boundary, and enforces C01's
//! strict metadata-only allowlist on OTLP trace spans.

use regex::Regex;
use serde_json::{Map, Value};
use std::sync::LazyLock;

/// Replacement placeholder for redacted secrets and identity numbers.
pub const REDACTED_MARKER: &str = "[REDACTED]";

/// Maximum byte size of persisted `attributes_json` and `events_json` on an OTLP span (C01).
pub const MAX_SPAN_ATTRIBUTES_JSON_BYTES: usize = 8 * 1024;
pub const MAX_SPAN_EVENTS_JSON_BYTES: usize = 8 * 1024;
pub const MAX_SPAN_RESOURCE_JSON_BYTES: usize = 4 * 1024;
pub const MAX_SPAN_STATUS_MESSAGE_CHARS: usize = 256;

static PRIVATE_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----|$)")
        .expect("valid private key regex")
});

static SECRET_VALUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:ghp|gho|github_pat|glpat|xox[baprs]|stb|acu|aca)_[A-Za-z0-9_=-]{12,}\b|\b(?:sk|xai)-[A-Za-z0-9_-]{16,}\b|\bAIza[A-Za-z0-9_-]{30,}\b|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    )
    .expect("valid secret token regex")
});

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

/// Redact secrets, credentials, payment cards, IBANs, and SSNs from text.
/// Returns `(redacted_text, changed)`.
pub fn redact_sensitive_text(input: &str) -> (String, bool) {
    if input.is_empty() {
        return (String::new(), false);
    }
    let mut text = input.to_string();
    let mut changed = false;

    let updated = PRIVATE_KEY_RE
        .replace_all(&text, REDACTED_MARKER)
        .into_owned();
    apply_step(&mut text, &mut changed, updated);

    let updated = SECRET_VALUE_RE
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

/// Truncate text cleanly at a UTF-8 character boundary to at most `max_chars` characters.
pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let prefix: String = text.chars().take(max_chars - 1).collect();
    format!("{prefix}…")
}

/// Redact and cap a preview string on the server boundary. Returns `(sanitized, redaction_applied)`.
pub fn sanitize_preview(input: &str, max_chars: usize) -> (String, bool) {
    let (redacted, changed) = redact_sensitive_text(input);
    (truncate_chars(&redacted, max_chars), changed)
}

/// Allowlisted OTLP span attribute keys kept in `telemetry_spans` (C01: metadata-only by
/// construction). All prompt, message, reasoning, tool-argument, and tool-result attributes are
/// dropped before storage.
pub fn is_allowed_otlp_attribute_key(key: &str) -> bool {
    matches!(
        key,
        "service.name"
            | "service.version"
            | "service.namespace"
            | "deployment.environment"
            | "ua.team_id"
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
            | "gen_ai.system"
            | "gen_ai.provider.name"
            | "gen_ai.operation.name"
            | "gen_ai.request.model"
            | "gen_ai.response.model"
            | "gen_ai.response.id"
            | "gen_ai.response.finish_reasons"
            | "gen_ai.tool.name"
            | "gen_ai.tool.call.id"
            | "gen_ai.tool.type"
            | "gen_ai.agent.name"
            | "gen_ai.agent.id"
            | "gen_ai.usage.input_tokens"
            | "gen_ai.usage.output_tokens"
            | "gen_ai.usage.prompt_tokens"
            | "gen_ai.usage.completion_tokens"
            | "gen_ai.usage.total_tokens"
            | "gen_ai.usage.cache_read_input_tokens"
            | "gen_ai.usage.cache_creation_input_tokens"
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

/// Filter a span attribute map to the strict C01 allowlist, redact any remaining string values,
/// and enforce the JSON byte budget.
pub fn filter_otlp_attributes(
    raw: &Map<String, Value>,
    allow_fn: fn(&str) -> bool,
    max_json_bytes: usize,
) -> Value {
    let mut kept = Map::new();
    for (k, v) in raw {
        if !allow_fn(k) {
            continue;
        }
        let cleaned = sanitize_otlp_scalar_value(v);
        kept.insert(k.clone(), cleaned);
        if serde_json::to_string(&kept).map_or(usize::MAX, |s| s.len()) > max_json_bytes {
            kept.remove(k);
            break;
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
                .take(16)
                .map(sanitize_otlp_scalar_value)
                .collect(),
        ),
        Value::Object(_) => Value::String("[omitted]".to_string()),
        other => other.clone(),
    }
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

/// Filter OTLP span events to safe metadata-only records capped to `MAX_SPAN_EVENTS_JSON_BYTES`.
pub fn filter_otlp_events(raw_events: &[Value]) -> Vec<Value> {
    let mut kept: Vec<Value> = Vec::new();
    for event in raw_events {
        let Some(obj) = event.as_object() else {
            continue;
        };
        let name = obj.get("name").and_then(Value::as_str).unwrap_or_default();
        if !is_allowed_otlp_event_name(name) {
            continue;
        }
        let mut clean_event = Map::new();
        clean_event.insert("name".to_string(), Value::String(truncate_chars(name, 128)));
        if let Some(ts) = obj.get("time_unix_nano") {
            clean_event.insert("time_unix_nano".to_string(), ts.clone());
        }
        if let Some(attrs) = obj.get("attributes").and_then(Value::as_object) {
            let mut safe_attrs = Map::new();
            for (k, v) in attrs {
                if matches!(
                    k.as_str(),
                    "exception.type" | "error.type" | "ua.failover.from" | "ua.failover.to"
                ) {
                    safe_attrs.insert(k.clone(), sanitize_otlp_scalar_value(v));
                }
            }
            if !safe_attrs.is_empty() {
                clean_event.insert("attributes".to_string(), Value::Object(safe_attrs));
            }
        }
        kept.push(Value::Object(clean_event));
        if serde_json::to_string(&kept).map_or(usize::MAX, |s| s.len()) > MAX_SPAN_EVENTS_JSON_BYTES
        {
            kept.pop();
            break;
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn redacts_tokens_passwords_urls_cards_ibans_ssns_and_keeps_placeholders() {
        let input = "openai=sk-proj-1234567890abcdefghij \
                     aws=AKIAIOSFODNN7EXAMPLE \
                     gh=ghp_1234567890abcdef123456 \
                     bearer Bearer abcdefghijklmnopqrstuvwx123 \
                     url=postgres://admin:S3cr3tPass@db.internal:5432/ua \
                     password=hunter2 \
                     ssn=123-45-6789 \
                     iban=DE89370400440532013000 \
                     placeholder password=<password>";
        let (out, changed) = redact_sensitive_text(input);
        assert!(changed);
        assert!(!out.contains("sk-proj-1234567890"));
        assert!(!out.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!out.contains("ghp_1234567890"));
        assert!(!out.contains("abcdefghijklmnopqrstuvwx123"));
        assert!(!out.contains("S3cr3tPass"));
        assert!(!out.contains("hunter2"));
        assert!(!out.contains("123-45-6789"));
        assert!(!out.contains("DE89370400440532013000"));
        assert!(out.contains("password=<password>"));
    }

    #[test]
    fn redacts_luhn_valid_card_and_ignores_non_card_numbers() {
        let (redacted, changed) = redact_sensitive_text("card 4111-1111-1111-1111 ok");
        assert!(changed);
        assert!(!redacted.contains("4111-1111-1111-1111"));

        let (plain, changed_plain) = redact_sensitive_text("order 1234567890123456 ok");
        assert!(!changed_plain);
        assert_eq!(plain, "order 1234567890123456 ok");
    }

    #[test]
    fn sanitize_preview_truncates_utf8_safely() {
        let (out, _) = sanitize_preview("héllo 🌍 world", 8);
        assert_eq!(out.chars().count(), 8);
        assert!(out.ends_with('…'));
    }

    #[test]
    fn otlp_filters_drop_strands_prompts_reasoning_and_tool_payloads() {
        let attrs = json!({
            "gen_ai.request.model": "claude-sonnet-4",
            "gen_ai.usage.input_tokens": 42,
            "gen_ai.user.message": "Private medical bill question",
            "gen_ai.input.messages": "[{\"role\":\"user\",\"content\":\"secret\"}]",
            "gen_ai.output.messages": "[{\"reasoning\":\"private chain of thought\"}]",
            "gen_ai.tool.call.arguments": "{\"path\":\"/home/alice/taxes.pdf\"}",
            "gen_ai.tool.call.result": "refund $1200",
            "gen_ai.system_instructions": "system prompt",
            "ua.owner_canonical_user_id": "alice",
            "ua.visibility_scope": "person"
        });
        let filtered = filter_otlp_attributes(
            attrs.as_object().unwrap(),
            is_allowed_otlp_attribute_key,
            MAX_SPAN_ATTRIBUTES_JSON_BYTES,
        );
        let obj = filtered.as_object().unwrap();
        assert_eq!(
            obj.get("gen_ai.request.model"),
            Some(&json!("claude-sonnet-4"))
        );
        assert_eq!(obj.get("gen_ai.usage.input_tokens"), Some(&json!(42)));
        assert_eq!(obj.get("ua.owner_canonical_user_id"), Some(&json!("alice")));
        assert!(!obj.contains_key("gen_ai.user.message"));
        assert!(!obj.contains_key("gen_ai.input.messages"));
        assert!(!obj.contains_key("gen_ai.output.messages"));
        assert!(!obj.contains_key("gen_ai.tool.call.arguments"));
        assert!(!obj.contains_key("gen_ai.tool.call.result"));
        assert!(!obj.contains_key("gen_ai.system_instructions"));

        let events = vec![
            json!({"name": "gen_ai.user.message", "attributes": {"content": "private prompt"}}),
            json!({"name": "gen_ai.choice", "attributes": {"message": "private reasoning"}}),
            json!({"name": "gen_ai.tool.message", "attributes": {"content": "tool output"}}),
            json!({"name": "exception", "time_unix_nano": 1234, "attributes": {"exception.type": "TimeoutError", "exception.message": "leaked user input"}}),
        ];
        let kept = filter_otlp_events(&events);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0]["name"], json!("exception"));
        assert_eq!(
            kept[0]["attributes"]["exception.type"],
            json!("TimeoutError")
        );
        assert!(kept[0]["attributes"].get("exception.message").is_none());
    }
}

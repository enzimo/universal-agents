//! Metadata-only local OTLP/HTTP trace ingest decoder (`POST /v1/traces`, C01, C15, C30).
//!
//! Security and scalability invariants:
//! - Accepts OTLP/HTTP v1 `ExportTraceServiceRequest` in both `application/x-protobuf` and
//!   `application/json` formats, with optional `Content-Encoding: gzip` (or `x-gzip`).
//! - Caps decompressed gzip payloads at `MAX_OTLP_DECOMPRESSED_BYTES` (4 MiB) to stop gzip bombs
//!   without buffering unbounded memory.
//! - Caps spans per request at `MAX_OTLP_SPANS_PER_REQUEST` (2,000) and protobuf nesting depth at
//!   `MAX_PROTO_DEPTH` (16).
//! - Privacy-by-construction: non-allowlisted span/resource attribute keys and all `gen_ai.*`
//!   message/prompt/completion/choice events are skipped during decode, and every span is
//!   finalized through `TelemetrySpan::into_checked()` (C01/C15/C30 defense-in-depth).
//! - Ownership (`ua.owner_canonical_user_id`, `ua.visibility_scope`) is read strictly from span
//!   attributes (never from resource attributes) and defaults fail-closed to `private_unowned`.

use crate::models::{Checked, TelemetrySpan, VisibilityScope};
use crate::redaction::{
    MAX_OTLP_ARRAY_LEN, MAX_SPAN_EVENTS, is_allowed_otlp_attribute_key,
    is_allowed_otlp_event_attribute_key, is_allowed_otlp_event_name, is_allowed_otlp_resource_key,
};
use crate::retention::format_utc_iso;
use chrono::{DateTime, Utc};
use flate2::read::MultiGzDecoder;
use serde_json::{Map, Number, Value, json};
use std::borrow::Cow;
use std::fmt;
use std::io::Read;

/// Maximum decompressed payload size accepted by `POST /v1/traces` (4 MiB).
pub const MAX_OTLP_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024;
/// Maximum spans accepted in a single OTLP trace export request.
pub const MAX_OTLP_SPANS_PER_REQUEST: usize = 2_000;
/// Maximum protobuf/JSON nesting depth for `AnyValue` and embedded messages.
const MAX_PROTO_DEPTH: usize = 16;

/// OTLP/HTTP wire serialization format determined from `Content-Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtlpFormat {
    Protobuf,
    Json,
}

impl OtlpFormat {
    /// Parse `Content-Type` header (ignoring optional `; charset=...` parameters).
    pub fn from_content_type(header_val: Option<&str>) -> Result<Self, OtlpDecodeError> {
        let Some(raw) = header_val else {
            return Err(OtlpDecodeError::UnsupportedMediaType(
                "Missing Content-Type header; expected application/x-protobuf or application/json."
                    .into(),
            ));
        };
        let media_type = raw
            .split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        match media_type.as_str() {
            "application/x-protobuf" => Ok(Self::Protobuf),
            "application/json" => Ok(Self::Json),
            _ => Err(OtlpDecodeError::UnsupportedMediaType(
                "Unsupported Content-Type for OTLP traces; expected application/x-protobuf or application/json.".into(),
            )),
        }
    }

    pub const fn response_content_type(self) -> &'static str {
        match self {
            Self::Protobuf => "application/x-protobuf",
            Self::Json => "application/json",
        }
    }
}

/// Errors produced while decoding an OTLP/HTTP trace export request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OtlpDecodeError {
    UnsupportedMediaType(String),
    PayloadTooLarge(String),
    BadRequest(String),
}

impl fmt::Display for OtlpDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedMediaType(msg)
            | Self::PayloadTooLarge(msg)
            | Self::BadRequest(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for OtlpDecodeError {}

/// Decode optional `Content-Encoding` (`identity`, `gzip`, `x-gzip`) with a strict 4 MiB output cap.
pub fn decode_content_encoding<'a>(
    body: &'a [u8],
    content_encoding: Option<&str>,
) -> Result<Cow<'a, [u8]>, OtlpDecodeError> {
    let enc = content_encoding
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    match enc.as_deref() {
        None | Some("identity") => {
            if body.len() > MAX_OTLP_DECOMPRESSED_BYTES {
                return Err(OtlpDecodeError::PayloadTooLarge(format!(
                    "OTLP payload exceeds maximum size of {MAX_OTLP_DECOMPRESSED_BYTES} bytes."
                )));
            }
            Ok(Cow::Borrowed(body))
        }
        Some("gzip") | Some("x-gzip") => {
            if body.is_empty() {
                return Err(OtlpDecodeError::BadRequest(
                    "Gzip-encoded OTLP payload must not be empty.".into(),
                ));
            }
            let decoder = MultiGzDecoder::new(body);
            let mut limited = decoder.take((MAX_OTLP_DECOMPRESSED_BYTES + 1) as u64);
            let mut out = Vec::new();
            limited.read_to_end(&mut out).map_err(|_| {
                OtlpDecodeError::BadRequest("Invalid gzip-encoded OTLP payload.".into())
            })?;
            if out.len() > MAX_OTLP_DECOMPRESSED_BYTES {
                return Err(OtlpDecodeError::PayloadTooLarge(format!(
                    "Decompressed OTLP payload exceeds limit of {MAX_OTLP_DECOMPRESSED_BYTES} bytes."
                )));
            }
            Ok(Cow::Owned(out))
        }
        Some(_) => Err(OtlpDecodeError::UnsupportedMediaType(
            "Unsupported Content-Encoding for OTLP traces; expected identity or gzip.".into(),
        )),
    }
}

/// Result of decoding an OTLP/HTTP trace export request with OTLP partial-success tracking (C80).
#[derive(Debug)]
pub struct OtlpDecodeResult {
    pub format: OtlpFormat,
    pub spans: Vec<Checked<TelemetrySpan>>,
    pub rejected_spans: usize,
    pub error_message: Option<String>,
}

impl OtlpDecodeResult {
    fn record_rejection(&mut self, reason: String) {
        self.rejected_spans += 1;
        if self.error_message.is_none() {
            self.error_message = Some(reason);
        }
    }
}

/// Encode an OTLP/HTTP `ExportTraceServiceResponse` (empty when `rejected_spans == 0`, or with
/// `partial_success` / `partialSuccess` when individual spans were skipped, C80).
pub fn encode_otlp_response(
    format: OtlpFormat,
    rejected_spans: usize,
    error_message: Option<&str>,
) -> Vec<u8> {
    match format {
        OtlpFormat::Protobuf => {
            if rejected_spans == 0 {
                return Vec::new();
            }
            let mut partial = Vec::new();
            // ExportTracePartialSuccess.rejected_spans = field 1 (int64 / varint, wire type 0)
            encode_varint(&mut partial, 1u64 << 3);
            encode_varint(&mut partial, rejected_spans as u64);
            if let Some(msg) = error_message.map(str::trim).filter(|s| !s.is_empty()) {
                // ExportTracePartialSuccess.error_message = field 2 (string / length-delimited)
                let bytes = msg.as_bytes();
                encode_varint(&mut partial, (2u64 << 3) | 2);
                encode_varint(&mut partial, bytes.len() as u64);
                partial.extend_from_slice(bytes);
            }
            // ExportTraceServiceResponse.partial_success = field 1 (message / length-delimited)
            let mut resp = Vec::with_capacity(partial.len() + 8);
            encode_varint(&mut resp, (1u64 << 3) | 2);
            encode_varint(&mut resp, partial.len() as u64);
            resp.extend_from_slice(&partial);
            resp
        }
        OtlpFormat::Json => {
            if rejected_spans == 0 {
                return b"{}".to_vec();
            }
            let mut partial = Map::new();
            partial.insert(
                "rejectedSpans".to_string(),
                Value::String(rejected_spans.to_string()),
            );
            if let Some(msg) = error_message.map(str::trim).filter(|s| !s.is_empty()) {
                partial.insert("errorMessage".to_string(), Value::String(msg.to_string()));
            }
            serde_json::to_vec(&json!({ "partialSuccess": partial }))
                .unwrap_or_else(|_| b"{}".to_vec())
        }
    }
}

fn encode_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if v == 0 {
            break;
        }
    }
}

/// Decode an OTLP/HTTP trace export request into validated, allowlist-filtered `Checked<TelemetrySpan>`s,
/// preserving valid spans and recording `rejected_spans` for OTLP partial-success responses (C80).
pub fn decode_otlp_trace_request(
    body: &[u8],
    content_type: Option<&str>,
    content_encoding: Option<&str>,
) -> Result<OtlpDecodeResult, OtlpDecodeError> {
    let format = OtlpFormat::from_content_type(content_type)?;
    let decoded_bytes = decode_content_encoding(body, content_encoding)?;
    let mut result = OtlpDecodeResult {
        format,
        spans: Vec::new(),
        rejected_spans: 0,
        error_message: None,
    };
    match format {
        OtlpFormat::Protobuf => decode_otlp_protobuf(&decoded_bytes, &mut result)?,
        OtlpFormat::Json => decode_otlp_json(&decoded_bytes, &mut result)?,
    };
    Ok(result)
}

fn parse_visibility_scope(raw: Option<&str>) -> VisibilityScope {
    match raw.map(str::trim).unwrap_or_default() {
        "person" => VisibilityScope::Person,
        "team" => VisibilityScope::Team,
        "system" => VisibilityScope::System,
        _ => VisibilityScope::PrivateUnowned,
    }
}

fn attr_string(attrs: &Map<String, Value>, key: &str) -> Option<String> {
    attrs
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn normalize_hex_id(
    raw: &str,
    expected_hex_len: usize,
    field: &str,
) -> Result<String, OtlpDecodeError> {
    let trimmed = raw.trim();
    if trimmed.len() != expected_hex_len || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(OtlpDecodeError::BadRequest(format!(
            "Invalid OTLP {field}: expected {expected_hex_len} hex characters."
        )));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.bytes().all(|b| b == b'0') {
        return Err(OtlpDecodeError::BadRequest(format!(
            "Invalid OTLP {field}: all-zero identifier is not permitted."
        )));
    }
    Ok(lower)
}

fn normalize_opt_parent_hex_id(raw: Option<&str>) -> Result<Option<String>, OtlpDecodeError> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if trimmed.len() != 16 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(OtlpDecodeError::BadRequest(
            "Invalid OTLP parent_span_id: expected 16 hex characters.".into(),
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.bytes().all(|b| b == b'0') {
        Ok(None)
    } else {
        Ok(Some(lower))
    }
}

fn normalize_proto_id(
    raw: &[u8],
    expected_bytes: usize,
    field: &str,
) -> Result<String, OtlpDecodeError> {
    if raw.len() != expected_bytes {
        return Err(OtlpDecodeError::BadRequest(format!(
            "Invalid OTLP {field}: expected {expected_bytes} bytes."
        )));
    }
    if raw.iter().all(|&b| b == 0) {
        return Err(OtlpDecodeError::BadRequest(format!(
            "Invalid OTLP {field}: all-zero identifier is not permitted."
        )));
    }
    Ok(hex::encode(raw))
}

fn normalize_proto_parent_id(raw: &[u8]) -> Result<Option<String>, OtlpDecodeError> {
    if raw.is_empty() {
        return Ok(None);
    }
    if raw.len() != 8 {
        return Err(OtlpDecodeError::BadRequest(
            "Invalid OTLP parent_span_id: expected 8 bytes.".into(),
        ));
    }
    if raw.iter().all(|&b| b == 0) {
        Ok(None)
    } else {
        Ok(Some(hex::encode(raw)))
    }
}

struct RawSpanInput {
    trace_id: String,
    span_id: String,
    parent_span_id: Option<String>,
    service_name: Option<String>,
    scope_name: Option<String>,
    name: String,
    kind: i32,
    start_time_unix_nano: u64,
    end_time_unix_nano: u64,
    status_code: i32,
    status_message: Option<String>,
    attributes: Map<String, Value>,
    events: Vec<Value>,
    resource: Map<String, Value>,
}

fn build_checked_span(raw: RawSpanInput) -> Result<Checked<TelemetrySpan>, OtlpDecodeError> {
    let start_ns = i64::try_from(raw.start_time_unix_nano).unwrap_or(i64::MAX);
    let end_ns = i64::try_from(raw.end_time_unix_nano).unwrap_or(i64::MAX);
    let duration_ns = raw
        .end_time_unix_nano
        .saturating_sub(raw.start_time_unix_nano);
    let duration_ms = i64::try_from(duration_ns / 1_000_000).unwrap_or(i64::MAX);

    let created_at = if start_ns > 0 {
        // Guard against wildly out-of-range nanosecond timestamps before formatting.
        let dt = DateTime::from_timestamp_nanos(start_ns);
        format_utc_iso(dt)
    } else {
        format_utc_iso(Utc::now())
    };

    let team_id = attr_string(&raw.attributes, "ua.team_id")
        .or_else(|| attr_string(&raw.resource, "ua.team_id"));
    // Ownership and visibility scope come strictly from span attributes (never resource attributes).
    let owner_canonical_user_id = attr_string(&raw.attributes, "ua.owner_canonical_user_id");
    let visibility_scope = parse_visibility_scope(
        raw.attributes
            .get("ua.visibility_scope")
            .and_then(Value::as_str),
    );
    let top_level_task_id = attr_string(&raw.attributes, "ua.top_level_task_id");
    let task_id = attr_string(&raw.attributes, "ua.task_id");
    let agent_id = attr_string(&raw.attributes, "ua.agent_id")
        .or_else(|| attr_string(&raw.resource, "ua.agent_id"));
    let status_message = raw
        .status_message
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    // C80: Per OTLP specification, an empty span name defaults to "unknown" instead of failing the span.
    let name = if raw.name.trim().is_empty() {
        "unknown".to_string()
    } else {
        raw.name
    };

    let span = TelemetrySpan {
        span_row_id: format!("{}:{}", raw.trace_id, raw.span_id),
        ingest_seq: None,
        trace_id: raw.trace_id,
        span_id: raw.span_id,
        parent_span_id: raw.parent_span_id,
        service_name: raw.service_name,
        scope_name: raw.scope_name,
        name,
        kind: raw.kind,
        start_time_unix_nano: start_ns,
        end_time_unix_nano: end_ns,
        duration_ms,
        status_code: raw.status_code,
        status_message,
        created_at,
        team_id,
        owner_canonical_user_id,
        visibility_scope,
        top_level_task_id,
        task_id,
        agent_id,
        attributes: Value::Object(raw.attributes),
        events: raw.events,
        resource: Value::Object(raw.resource),
    };
    span.into_checked()
        .map_err(|err| OtlpDecodeError::BadRequest(format!("Invalid OTLP span: {err}")))
}

// ============================================================================
// Minimal, bounded-depth Protobuf v3 wire decoder for OTLP TraceServiceRequest
// ============================================================================

struct ProtoReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64, OtlpDecodeError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for i in 0..10 {
            if self.pos >= self.buf.len() {
                return Err(OtlpDecodeError::BadRequest(
                    "Truncated varint in OTLP protobuf payload.".into(),
                ));
            }
            let byte = self.buf[self.pos];
            self.pos += 1;
            if i == 9 && byte > 1 {
                return Err(OtlpDecodeError::BadRequest(
                    "Overflowing varint in OTLP protobuf payload.".into(),
                ));
            }
            result |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(OtlpDecodeError::BadRequest(
            "Unterminated varint in OTLP protobuf payload.".into(),
        ))
    }

    fn read_tag(&mut self) -> Result<(u32, u8), OtlpDecodeError> {
        let tag = self.read_varint()?;
        let field_number = u32::try_from(tag >> 3).map_err(|_| {
            OtlpDecodeError::BadRequest("Invalid field number in OTLP protobuf payload.".into())
        })?;
        if field_number == 0 {
            return Err(OtlpDecodeError::BadRequest(
                "Zero field number in OTLP protobuf payload.".into(),
            ));
        }
        let wire_type = (tag & 0x07) as u8;
        Ok((field_number, wire_type))
    }

    fn read_fixed64(&mut self) -> Result<u64, OtlpDecodeError> {
        let end = self
            .pos
            .checked_add(8)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                OtlpDecodeError::BadRequest("Truncated fixed64 in OTLP protobuf payload.".into())
            })?;
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&self.buf[self.pos..end]);
        self.pos = end;
        Ok(u64::from_le_bytes(bytes))
    }

    fn read_fixed32(&mut self) -> Result<u32, OtlpDecodeError> {
        let end = self
            .pos
            .checked_add(4)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                OtlpDecodeError::BadRequest("Truncated fixed32 in OTLP protobuf payload.".into())
            })?;
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(&self.buf[self.pos..end]);
        self.pos = end;
        Ok(u32::from_le_bytes(bytes))
    }

    fn read_bytes(&mut self) -> Result<&'a [u8], OtlpDecodeError> {
        let len_u64 = self.read_varint()?;
        let len = usize::try_from(len_u64).map_err(|_| {
            OtlpDecodeError::BadRequest("Oversized length-delimited field in OTLP protobuf.".into())
        })?;
        let end = self
            .pos
            .checked_add(len)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                OtlpDecodeError::BadRequest(
                    "Truncated length-delimited field in OTLP protobuf.".into(),
                )
            })?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_string(&mut self) -> Result<&'a str, OtlpDecodeError> {
        let bytes = self.read_bytes()?;
        std::str::from_utf8(bytes).map_err(|_| {
            OtlpDecodeError::BadRequest("Invalid UTF-8 string in OTLP protobuf payload.".into())
        })
    }

    fn skip_field(&mut self, wire_type: u8) -> Result<(), OtlpDecodeError> {
        match wire_type {
            0 => {
                self.read_varint()?;
                Ok(())
            }
            1 => {
                self.read_fixed64()?;
                Ok(())
            }
            2 => {
                self.read_bytes()?;
                Ok(())
            }
            5 => {
                self.read_fixed32()?;
                Ok(())
            }
            _ => Err(OtlpDecodeError::BadRequest(
                "Unsupported wire type in OTLP protobuf payload.".into(),
            )),
        }
    }
}

fn check_depth(depth: usize) -> Result<(), OtlpDecodeError> {
    if depth > MAX_PROTO_DEPTH {
        return Err(OtlpDecodeError::BadRequest(
            "OTLP payload exceeds maximum nesting depth.".into(),
        ));
    }
    Ok(())
}

fn decode_otlp_protobuf(bytes: &[u8], out: &mut OtlpDecodeResult) -> Result<(), OtlpDecodeError> {
    let mut reader = ProtoReader::new(bytes);
    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        if field == 1 && wire == 2 {
            let rs_bytes = reader.read_bytes()?;
            decode_proto_resource_spans(rs_bytes, out)?;
        } else {
            reader.skip_field(wire)?;
        }
    }
    Ok(())
}

fn decode_proto_resource_spans(
    bytes: &[u8],
    out: &mut OtlpDecodeResult,
) -> Result<(), OtlpDecodeError> {
    let mut reader = ProtoReader::new(bytes);
    let mut resource = Map::new();
    let mut scope_spans_slices: Vec<&[u8]> = Vec::new();

    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, 2) => {
                let res_bytes = reader.read_bytes()?;
                decode_proto_resource(res_bytes, &mut resource)?;
            }
            (2, 2) => {
                scope_spans_slices.push(reader.read_bytes()?);
            }
            _ => reader.skip_field(wire)?,
        }
    }

    // Process scope_spans after reading resource so field order in protobuf never drops resource attrs.
    let service_name = attr_string(&resource, "service.name");
    for ss_bytes in scope_spans_slices {
        decode_proto_scope_spans(ss_bytes, &resource, service_name.as_deref(), out)?;
    }
    Ok(())
}

fn decode_proto_resource(
    bytes: &[u8],
    out_attrs: &mut Map<String, Value>,
) -> Result<(), OtlpDecodeError> {
    let mut reader = ProtoReader::new(bytes);
    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        if field == 1 && wire == 2 {
            let kv_bytes = reader.read_bytes()?;
            decode_proto_key_value_filtered(kv_bytes, is_allowed_otlp_resource_key, out_attrs, 1)?;
        } else {
            reader.skip_field(wire)?;
        }
    }
    Ok(())
}

fn decode_proto_scope_spans(
    bytes: &[u8],
    resource: &Map<String, Value>,
    service_name: Option<&str>,
    out: &mut OtlpDecodeResult,
) -> Result<(), OtlpDecodeError> {
    let mut reader = ProtoReader::new(bytes);
    let mut scope_name: Option<String> = None;
    let mut span_slices: Vec<&[u8]> = Vec::new();

    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, 2) => {
                let scope_bytes = reader.read_bytes()?;
                scope_name = decode_proto_instrumentation_scope_name(scope_bytes)?;
            }
            (2, 2) => {
                if out.spans.len() + out.rejected_spans + span_slices.len()
                    >= MAX_OTLP_SPANS_PER_REQUEST
                {
                    return Err(OtlpDecodeError::PayloadTooLarge(format!(
                        "OTLP request exceeds limit of {MAX_OTLP_SPANS_PER_REQUEST} spans."
                    )));
                }
                span_slices.push(reader.read_bytes()?);
            }
            _ => reader.skip_field(wire)?,
        }
    }

    for span_bytes in span_slices {
        match decode_proto_span(span_bytes, resource, service_name, scope_name.as_deref()) {
            Ok(checked) => out.spans.push(checked),
            Err(OtlpDecodeError::BadRequest(reason)) => out.record_rejection(reason),
            Err(other) => return Err(other),
        }
    }
    Ok(())
}

fn decode_proto_instrumentation_scope_name(
    bytes: &[u8],
) -> Result<Option<String>, OtlpDecodeError> {
    let mut reader = ProtoReader::new(bytes);
    let mut name: Option<String> = None;
    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        if field == 1 && wire == 2 {
            let s = reader.read_string()?.trim();
            if !s.is_empty() {
                name = Some(s.to_string());
            }
        } else {
            reader.skip_field(wire)?;
        }
    }
    Ok(name)
}

fn decode_proto_span(
    bytes: &[u8],
    resource: &Map<String, Value>,
    service_name: Option<&str>,
    scope_name: Option<&str>,
) -> Result<Checked<TelemetrySpan>, OtlpDecodeError> {
    let mut reader = ProtoReader::new(bytes);
    let mut trace_id_raw: &[u8] = &[];
    let mut span_id_raw: &[u8] = &[];
    let mut parent_span_id_raw: &[u8] = &[];
    let mut name = String::new();
    let mut kind: i32 = 0;
    let mut start_time_unix_nano: u64 = 0;
    let mut end_time_unix_nano: u64 = 0;
    let mut status_code: i32 = 0;
    let mut status_message: Option<String> = None;
    let mut attributes = Map::new();
    let mut events: Vec<Value> = Vec::new();

    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, 2) => trace_id_raw = reader.read_bytes()?,
            (2, 2) => span_id_raw = reader.read_bytes()?,
            (4, 2) => parent_span_id_raw = reader.read_bytes()?,
            (5, 2) => name = reader.read_string()?.to_string(),
            (6, 0) => kind = reader.read_varint()? as i32,
            (7, 1) => start_time_unix_nano = reader.read_fixed64()?,
            (8, 1) => end_time_unix_nano = reader.read_fixed64()?,
            (9, 2) => {
                let kv_bytes = reader.read_bytes()?;
                decode_proto_key_value_filtered(
                    kv_bytes,
                    is_allowed_otlp_attribute_key,
                    &mut attributes,
                    1,
                )?;
            }
            (11, 2) => {
                let ev_bytes = reader.read_bytes()?;
                if events.len() < MAX_SPAN_EVENTS
                    && let Some(ev) = decode_proto_span_event(ev_bytes)?
                {
                    events.push(ev);
                }
            }
            (15, 2) => {
                let st_bytes = reader.read_bytes()?;
                let (code, msg) = decode_proto_status(st_bytes)?;
                status_code = code;
                status_message = msg;
            }
            _ => reader.skip_field(wire)?,
        }
    }

    let trace_id = normalize_proto_id(trace_id_raw, 16, "trace_id")?;
    let span_id = normalize_proto_id(span_id_raw, 8, "span_id")?;
    let parent_span_id = normalize_proto_parent_id(parent_span_id_raw)?;

    build_checked_span(RawSpanInput {
        trace_id,
        span_id,
        parent_span_id,
        service_name: service_name.map(ToString::to_string),
        scope_name: scope_name.map(ToString::to_string),
        name,
        kind,
        start_time_unix_nano,
        end_time_unix_nano,
        status_code,
        status_message,
        attributes,
        events,
        resource: resource.clone(),
    })
}

fn decode_proto_span_event(bytes: &[u8]) -> Result<Option<Value>, OtlpDecodeError> {
    let mut reader = ProtoReader::new(bytes);
    let mut time_unix_nano: u64 = 0;
    let mut name = String::new();
    let mut attrs = Map::new();

    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, 1) => time_unix_nano = reader.read_fixed64()?,
            (2, 2) => name = reader.read_string()?.to_string(),
            (3, 2) => {
                let kv_bytes = reader.read_bytes()?;
                decode_proto_key_value_filtered(
                    kv_bytes,
                    is_allowed_otlp_event_attribute_key,
                    &mut attrs,
                    1,
                )?;
            }
            _ => reader.skip_field(wire)?,
        }
    }

    if !is_allowed_otlp_event_name(&name) {
        return Ok(None);
    }
    let mut ev = Map::new();
    ev.insert("name".to_string(), Value::String(name));
    if time_unix_nano > 0 {
        ev.insert(
            "time_unix_nano".to_string(),
            Value::Number(time_unix_nano.into()),
        );
    }
    if !attrs.is_empty() {
        ev.insert("attributes".to_string(), Value::Object(attrs));
    }
    Ok(Some(Value::Object(ev)))
}

fn decode_proto_status(bytes: &[u8]) -> Result<(i32, Option<String>), OtlpDecodeError> {
    let mut reader = ProtoReader::new(bytes);
    let mut code: i32 = 0;
    let mut message: Option<String> = None;
    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (2, 2) => {
                let msg = reader.read_string()?.trim();
                if !msg.is_empty() {
                    message = Some(msg.to_string());
                }
            }
            (3, 0) => code = reader.read_varint()? as i32,
            _ => reader.skip_field(wire)?,
        }
    }
    Ok((code, message))
}

/// Decode a protobuf `KeyValue`, skipping disallowed keys' `AnyValue` bytes without allocating.
fn decode_proto_key_value_filtered(
    bytes: &[u8],
    allow_fn: fn(&str) -> bool,
    out: &mut Map<String, Value>,
    depth: usize,
) -> Result<(), OtlpDecodeError> {
    check_depth(depth)?;
    let mut reader = ProtoReader::new(bytes);
    let mut key: Option<&str> = None;
    let mut value_slice: Option<&[u8]> = None;

    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, 2) => key = Some(reader.read_string()?),
            (2, 2) => value_slice = Some(reader.read_bytes()?),
            _ => reader.skip_field(wire)?,
        }
    }

    let Some(k) = key else {
        return Ok(());
    };
    if !allow_fn(k) {
        return Ok(());
    }
    if let Some(vs) = value_slice
        && let Some(val) = decode_proto_any_value(vs, depth + 1)?
    {
        out.insert(k.to_string(), val);
    }
    Ok(())
}

fn decode_proto_any_value(bytes: &[u8], depth: usize) -> Result<Option<Value>, OtlpDecodeError> {
    check_depth(depth)?;
    let mut reader = ProtoReader::new(bytes);
    let mut decoded: Option<Value> = None;
    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        match (field, wire) {
            (1, 2) => decoded = Some(Value::String(reader.read_string()?.to_string())),
            (2, 0) => decoded = Some(Value::Bool(reader.read_varint()? != 0)),
            (3, 0) => decoded = Some(Value::Number((reader.read_varint()? as i64).into())),
            (4, 1) => {
                let f = f64::from_bits(reader.read_fixed64()?);
                decoded = Number::from_f64(f).map(Value::Number);
            }
            (5, 2) => {
                let arr_bytes = reader.read_bytes()?;
                decoded = Some(Value::Array(decode_proto_array_value(
                    arr_bytes,
                    depth + 1,
                )?));
            }
            (6, 2) => {
                // Nested kvlist_value is omitted by C01 scalar-only OTLP attribute policy.
                reader.read_bytes()?;
                decoded = Some(Value::String("[omitted]".to_string()));
            }
            (7, 2) => {
                // Raw bytes_value is omitted by metadata-only policy.
                reader.read_bytes()?;
                decoded = None;
            }
            _ => reader.skip_field(wire)?,
        }
    }
    Ok(decoded)
}

fn decode_proto_array_value(bytes: &[u8], depth: usize) -> Result<Vec<Value>, OtlpDecodeError> {
    check_depth(depth)?;
    let mut reader = ProtoReader::new(bytes);
    let mut items = Vec::new();
    while !reader.is_eof() {
        let (field, wire) = reader.read_tag()?;
        if field == 1 && wire == 2 {
            let elem_bytes = reader.read_bytes()?;
            if items.len() < MAX_OTLP_ARRAY_LEN
                && let Some(val) = decode_proto_any_value(elem_bytes, depth + 1)?
            {
                items.push(val);
            }
        } else {
            reader.skip_field(wire)?;
        }
    }
    Ok(items)
}

// ============================================================================
// OTLP/HTTP JSON decoder (accepts both camelCase and snake_case field names)
// ============================================================================

fn json_get<'a>(obj: &'a Map<String, Value>, camel: &str, snake: &str) -> Option<&'a Value> {
    obj.get(camel).or_else(|| obj.get(snake))
}

fn json_parse_u64(val: &Value, field: &str) -> Result<u64, OtlpDecodeError> {
    match val {
        Value::Number(n) => n.as_u64().ok_or_else(|| {
            OtlpDecodeError::BadRequest(format!("Invalid OTLP integer field '{field}'."))
        }),
        Value::String(s) => s.trim().parse::<u64>().map_err(|_| {
            OtlpDecodeError::BadRequest(format!("Invalid OTLP integer field '{field}'."))
        }),
        _ => Err(OtlpDecodeError::BadRequest(format!(
            "Invalid OTLP integer field '{field}'."
        ))),
    }
}

fn json_parse_span_kind(val: Option<&Value>) -> Result<i32, OtlpDecodeError> {
    let Some(v) = val else {
        return Ok(0);
    };
    match v {
        Value::Number(n) => n
            .as_i64()
            .and_then(|x| i32::try_from(x).ok())
            .ok_or_else(|| OtlpDecodeError::BadRequest("Invalid OTLP span kind.".into())),
        Value::String(s) => match s.trim().to_ascii_uppercase().as_str() {
            "SPAN_KIND_UNSPECIFIED" | "" => Ok(0),
            "SPAN_KIND_INTERNAL" => Ok(1),
            "SPAN_KIND_SERVER" => Ok(2),
            "SPAN_KIND_CLIENT" => Ok(3),
            "SPAN_KIND_PRODUCER" => Ok(4),
            "SPAN_KIND_CONSUMER" => Ok(5),
            _ => Err(OtlpDecodeError::BadRequest(
                "Invalid OTLP span kind.".into(),
            )),
        },
        _ => Err(OtlpDecodeError::BadRequest(
            "Invalid OTLP span kind.".into(),
        )),
    }
}

fn json_parse_status_code(val: Option<&Value>) -> Result<i32, OtlpDecodeError> {
    let Some(v) = val else {
        return Ok(0);
    };
    match v {
        Value::Number(n) => n
            .as_i64()
            .and_then(|x| i32::try_from(x).ok())
            .ok_or_else(|| OtlpDecodeError::BadRequest("Invalid OTLP status code.".into())),
        Value::String(s) => match s.trim().to_ascii_uppercase().as_str() {
            "STATUS_CODE_UNSET" | "" => Ok(0),
            "STATUS_CODE_OK" => Ok(1),
            "STATUS_CODE_ERROR" => Ok(2),
            _ => Err(OtlpDecodeError::BadRequest(
                "Invalid OTLP status code.".into(),
            )),
        },
        _ => Err(OtlpDecodeError::BadRequest(
            "Invalid OTLP status code.".into(),
        )),
    }
}

fn decode_json_any_value(val: &Value, depth: usize) -> Result<Option<Value>, OtlpDecodeError> {
    check_depth(depth)?;
    let Some(obj) = val.as_object() else {
        return Ok(None);
    };
    if let Some(s) = json_get(obj, "stringValue", "string_value").and_then(Value::as_str) {
        return Ok(Some(Value::String(s.to_string())));
    }
    if let Some(b) = json_get(obj, "boolValue", "bool_value").and_then(Value::as_bool) {
        return Ok(Some(Value::Bool(b)));
    }
    if let Some(iv) = json_get(obj, "intValue", "int_value") {
        let parsed = match iv {
            Value::Number(n) => n.as_i64(),
            Value::String(s) => s.trim().parse::<i64>().ok(),
            _ => None,
        };
        if let Some(i) = parsed {
            return Ok(Some(Value::Number(i.into())));
        }
        return Err(OtlpDecodeError::BadRequest(
            "Invalid OTLP intValue in attribute.".into(),
        ));
    }
    if let Some(dv) = json_get(obj, "doubleValue", "double_value") {
        if let Some(f) = dv.as_f64() {
            return Ok(Number::from_f64(f).map(Value::Number));
        }
        // C80: Proto3 JSON encodes non-finite IEEE 754 doubles as "NaN", "Infinity", "-Infinity";
        // omit them cleanly just like protobuf Number::from_f64 instead of failing the span.
        if let Some(s) = dv.as_str() {
            match s.trim() {
                "NaN" | "Infinity" | "-Infinity" => return Ok(None),
                other => {
                    if let Ok(f) = other.parse::<f64>() {
                        return Ok(Number::from_f64(f).map(Value::Number));
                    }
                }
            }
        }
        return Err(OtlpDecodeError::BadRequest(
            "Invalid OTLP doubleValue in attribute.".into(),
        ));
    }
    if let Some(av) = json_get(obj, "arrayValue", "array_value").and_then(Value::as_object) {
        let mut items = Vec::new();
        if let Some(values) = av.get("values").and_then(Value::as_array) {
            for elem in values.iter().take(MAX_OTLP_ARRAY_LEN) {
                if let Some(decoded) = decode_json_any_value(elem, depth + 1)? {
                    items.push(decoded);
                }
            }
        }
        return Ok(Some(Value::Array(items)));
    }
    if json_get(obj, "kvlistValue", "kvlist_value").is_some() {
        return Ok(Some(Value::String("[omitted]".to_string())));
    }
    Ok(None)
}

fn decode_json_kv_list(
    val: Option<&Value>,
    allow_fn: fn(&str) -> bool,
) -> Result<Map<String, Value>, OtlpDecodeError> {
    let mut out = Map::new();
    let Some(arr) = val.and_then(Value::as_array) else {
        return Ok(out);
    };
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(key) = obj.get("key").and_then(Value::as_str) else {
            continue;
        };
        if !allow_fn(key) {
            continue;
        }
        if let Some(raw_val) = obj.get("value")
            && let Some(decoded) = decode_json_any_value(raw_val, 1)?
        {
            out.insert(key.to_string(), decoded);
        }
    }
    Ok(out)
}

fn decode_otlp_json_span(
    raw_span: &Value,
    resource: &Map<String, Value>,
    service_name: Option<&str>,
    scope_name: Option<&str>,
) -> Result<Checked<TelemetrySpan>, OtlpDecodeError> {
    let Some(sp_obj) = raw_span.as_object() else {
        return Err(OtlpDecodeError::BadRequest(
            "Each OTLP span must be a JSON object.".into(),
        ));
    };
    let trace_id_str = json_get(sp_obj, "traceId", "trace_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let span_id_str = json_get(sp_obj, "spanId", "span_id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let parent_span_id_str =
        json_get(sp_obj, "parentSpanId", "parent_span_id").and_then(Value::as_str);

    let trace_id = normalize_hex_id(trace_id_str, 32, "traceId")?;
    let span_id = normalize_hex_id(span_id_str, 16, "spanId")?;
    let parent_span_id = normalize_opt_parent_hex_id(parent_span_id_str)?;

    let name = sp_obj
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let kind = json_parse_span_kind(sp_obj.get("kind"))?;
    let start_time_unix_nano = match json_get(sp_obj, "startTimeUnixNano", "start_time_unix_nano") {
        Some(v) => json_parse_u64(v, "startTimeUnixNano")?,
        None => 0,
    };
    let end_time_unix_nano = match json_get(sp_obj, "endTimeUnixNano", "end_time_unix_nano") {
        Some(v) => json_parse_u64(v, "endTimeUnixNano")?,
        None => 0,
    };

    let (status_code, status_message) =
        if let Some(st) = sp_obj.get("status").and_then(Value::as_object) {
            let code = json_parse_status_code(st.get("code"))?;
            let msg = st
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            (code, msg)
        } else {
            (0, None)
        };

    let attributes = decode_json_kv_list(sp_obj.get("attributes"), is_allowed_otlp_attribute_key)?;

    let mut events = Vec::new();
    if let Some(raw_events) = sp_obj.get("events").and_then(Value::as_array) {
        for raw_ev in raw_events {
            if events.len() >= MAX_SPAN_EVENTS {
                break;
            }
            let Some(ev_obj) = raw_ev.as_object() else {
                continue;
            };
            let ev_name = ev_obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if !is_allowed_otlp_event_name(ev_name) {
                continue;
            }
            let mut clean_ev = Map::new();
            clean_ev.insert("name".to_string(), Value::String(ev_name.to_string()));
            if let Some(ts_val) = json_get(ev_obj, "timeUnixNano", "time_unix_nano") {
                let ts = json_parse_u64(ts_val, "timeUnixNano")?;
                if ts > 0 {
                    clean_ev.insert("time_unix_nano".to_string(), Value::Number(ts.into()));
                }
            }
            let ev_attrs = decode_json_kv_list(
                ev_obj.get("attributes"),
                is_allowed_otlp_event_attribute_key,
            )?;
            if !ev_attrs.is_empty() {
                clean_ev.insert("attributes".to_string(), Value::Object(ev_attrs));
            }
            events.push(Value::Object(clean_ev));
        }
    }

    build_checked_span(RawSpanInput {
        trace_id,
        span_id,
        parent_span_id,
        service_name: service_name.map(ToString::to_string),
        scope_name: scope_name.map(ToString::to_string),
        name,
        kind,
        start_time_unix_nano,
        end_time_unix_nano,
        status_code,
        status_message,
        attributes,
        events,
        resource: resource.clone(),
    })
}

fn decode_otlp_json(bytes: &[u8], out: &mut OtlpDecodeResult) -> Result<(), OtlpDecodeError> {
    let root: Value = serde_json::from_slice(bytes)
        .map_err(|_| OtlpDecodeError::BadRequest("Invalid JSON in OTLP trace payload.".into()))?;
    let Some(root_obj) = root.as_object() else {
        return Err(OtlpDecodeError::BadRequest(
            "OTLP JSON payload must be a JSON object.".into(),
        ));
    };

    let resource_spans = match json_get(root_obj, "resourceSpans", "resource_spans") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Array(arr)) => arr,
        Some(_) => {
            return Err(OtlpDecodeError::BadRequest(
                "OTLP 'resourceSpans' must be a JSON array.".into(),
            ));
        }
    };

    for rs in resource_spans {
        let Some(rs_obj) = rs.as_object() else {
            return Err(OtlpDecodeError::BadRequest(
                "Each OTLP resourceSpans entry must be a JSON object.".into(),
            ));
        };
        let resource = rs_obj
            .get("resource")
            .and_then(Value::as_object)
            .map(|res| decode_json_kv_list(res.get("attributes"), is_allowed_otlp_resource_key))
            .transpose()?
            .unwrap_or_default();
        let service_name = attr_string(&resource, "service.name");

        let scope_spans = match json_get(rs_obj, "scopeSpans", "scope_spans") {
            None | Some(Value::Null) => continue,
            Some(Value::Array(arr)) => arr,
            Some(_) => {
                return Err(OtlpDecodeError::BadRequest(
                    "OTLP 'scopeSpans' must be a JSON array.".into(),
                ));
            }
        };

        for ss in scope_spans {
            let Some(ss_obj) = ss.as_object() else {
                return Err(OtlpDecodeError::BadRequest(
                    "Each OTLP scopeSpans entry must be a JSON object.".into(),
                ));
            };
            let scope_name = ss_obj
                .get("scope")
                .and_then(Value::as_object)
                .and_then(|sc| sc.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);

            let raw_spans = match ss_obj.get("spans") {
                None | Some(Value::Null) => continue,
                Some(Value::Array(arr)) => arr,
                Some(_) => {
                    return Err(OtlpDecodeError::BadRequest(
                        "OTLP 'spans' must be a JSON array.".into(),
                    ));
                }
            };
            for raw_span in raw_spans {
                if out.spans.len() + out.rejected_spans >= MAX_OTLP_SPANS_PER_REQUEST {
                    return Err(OtlpDecodeError::PayloadTooLarge(format!(
                        "OTLP request exceeds limit of {MAX_OTLP_SPANS_PER_REQUEST} spans."
                    )));
                }
                match decode_otlp_json_span(
                    raw_span,
                    &resource,
                    service_name.as_deref(),
                    scope_name.as_deref(),
                ) {
                    Ok(checked) => out.spans.push(checked),
                    Err(OtlpDecodeError::BadRequest(reason)) => out.record_rejection(reason),
                    Err(other) => return Err(other),
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
pub(crate) mod test_proto {
    //! Minimal protobuf encoder used by unit & HTTP tests to synthesize real OTLP v1 wire bytes.

    pub fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut byte = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            buf.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    pub fn push_tag(buf: &mut Vec<u8>, field: u32, wire: u8) {
        push_varint(buf, (u64::from(field) << 3) | u64::from(wire));
    }

    pub fn push_bytes_field(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
        push_tag(buf, field, 2);
        push_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    pub fn push_str_field(buf: &mut Vec<u8>, field: u32, s: &str) {
        push_bytes_field(buf, field, s.as_bytes());
    }

    pub fn push_varint_field(buf: &mut Vec<u8>, field: u32, v: u64) {
        push_tag(buf, field, 0);
        push_varint(buf, v);
    }

    pub fn push_fixed64_field(buf: &mut Vec<u8>, field: u32, v: u64) {
        push_tag(buf, field, 1);
        buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn encode_kv_str(key: &str, value: &str) -> Vec<u8> {
        let mut av = Vec::new();
        push_str_field(&mut av, 1, value);
        let mut kv = Vec::new();
        push_str_field(&mut kv, 1, key);
        push_bytes_field(&mut kv, 2, &av);
        kv
    }

    pub fn encode_kv_int(key: &str, value: i64) -> Vec<u8> {
        let mut av = Vec::new();
        push_varint_field(&mut av, 3, value as u64);
        let mut kv = Vec::new();
        push_str_field(&mut kv, 1, key);
        push_bytes_field(&mut kv, 2, &av);
        kv
    }

    pub fn encode_kv_bool(key: &str, value: bool) -> Vec<u8> {
        let mut av = Vec::new();
        push_varint_field(&mut av, 2, u64::from(value));
        let mut kv = Vec::new();
        push_str_field(&mut kv, 1, key);
        push_bytes_field(&mut kv, 2, &av);
        kv
    }

    pub fn encode_event(name: &str, time_ns: u64, kvs: &[Vec<u8>]) -> Vec<u8> {
        let mut ev = Vec::new();
        push_fixed64_field(&mut ev, 1, time_ns);
        push_str_field(&mut ev, 2, name);
        for kv in kvs {
            push_bytes_field(&mut ev, 3, kv);
        }
        ev
    }

    pub fn encode_status(code: u64, message: &str) -> Vec<u8> {
        let mut st = Vec::new();
        if !message.is_empty() {
            push_str_field(&mut st, 2, message);
        }
        push_varint_field(&mut st, 3, code);
        st
    }
}

#[cfg(test)]
mod tests {
    use super::test_proto::*;
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use serde_json::json;
    use std::io::Write;

    #[test]
    fn decodes_strands_protobuf_and_gzip_stripping_all_prompts_and_messages() {
        let trace_id_bytes = hex::decode("0123456789abcdef0123456789abcdef").unwrap();
        let span_id_bytes = hex::decode("1122334455667788").unwrap();
        let parent_id_bytes = hex::decode("8877665544332211").unwrap();

        let start_ns: u64 = 1_776_859_200_000_000_000; // 2026-04-22T12:00:00Z
        let end_ns: u64 = start_ns + 420_000_000; // +420 ms

        let mut span = Vec::new();
        push_bytes_field(&mut span, 1, &trace_id_bytes);
        push_bytes_field(&mut span, 2, &span_id_bytes);
        push_bytes_field(&mut span, 4, &parent_id_bytes);
        push_str_field(
            &mut span,
            5,
            "chat claude-sonnet-4 Bearer sk-secret-token-12345678901234567890",
        );
        push_varint_field(&mut span, 6, 3); // CLIENT
        push_fixed64_field(&mut span, 7, start_ns);
        push_fixed64_field(&mut span, 8, end_ns);

        // Allowed UA + Strands metadata attributes
        for kv in [
            encode_kv_str("ua.team_id", "team_alpha"),
            encode_kv_str("ua.owner_canonical_user_id", "alice"),
            encode_kv_str("ua.visibility_scope", "person"),
            encode_kv_str("ua.task_id", "task-42"),
            encode_kv_str("gen_ai.system", "anthropic"),
            encode_kv_str("gen_ai.request.model", "claude-sonnet-4"),
            encode_kv_int("gen_ai.usage.input_tokens", 1200),
            encode_kv_int("gen_ai.usage.output_tokens", 350),
            encode_kv_int("gen_ai.usage.cache_read.input_tokens", 800),
            encode_kv_str("event_loop.cycle_id", "cycle-9"),
            // Disallowed Strands content attributes — MUST be stripped!
            encode_kv_str("gen_ai.prompt", "PRIVATE USER PROMPT WITH SSN 123-45-6789"),
            encode_kv_str("gen_ai.completion", "PRIVATE MODEL COMPLETION"),
            encode_kv_str(
                "gen_ai.input.messages",
                "[{\"role\":\"user\",\"content\":\"secret\"}]",
            ),
            encode_kv_str(
                "gen_ai.output.messages",
                "[{\"role\":\"assistant\",\"content\":\"secret\"}]",
            ),
            encode_kv_str("gen_ai.system_instructions", "TOP SECRET SYSTEM PROMPT"),
            encode_kv_str("gen_ai.tool.definitions", "[{\"name\":\"shell\"}]"),
            encode_kv_str("tool.arguments", "{\"password\":\"p@ss\"} "),
        ] {
            push_bytes_field(&mut span, 9, &kv);
        }

        // Disallowed gen_ai.* message events + allowed exception event (with disallowed exception.message)
        let user_msg_ev = encode_event(
            "gen_ai.user.message",
            start_ns + 1_000,
            &[encode_kv_str("content", "SUPER PRIVATE USER PROMPT")],
        );
        let choice_ev = encode_event(
            "gen_ai.choice",
            start_ns + 2_000,
            &[encode_kv_str("message", "SUPER PRIVATE ASSISTANT OUTPUT")],
        );
        let exc_ev = encode_event(
            "exception",
            start_ns + 3_000,
            &[
                encode_kv_str("exception.type", "TimeoutError"),
                encode_kv_str("exception.message", "raw stack trace with user prompt"),
                encode_kv_str("exception.stacktrace", "File ... secret"),
            ],
        );
        push_bytes_field(&mut span, 11, &user_msg_ev);
        push_bytes_field(&mut span, 11, &choice_ev);
        push_bytes_field(&mut span, 11, &exc_ev);

        let status = encode_status(
            2,
            "Failed with token sk-ant-api03-abcdefghijklmnopqrstuvwxyz1234567890",
        );
        push_bytes_field(&mut span, 15, &status);

        let mut scope = Vec::new();
        push_str_field(&mut scope, 1, "strands.telemetry.tracer");

        let mut scope_spans = Vec::new();
        push_bytes_field(&mut scope_spans, 2, &span); // span BEFORE scope (out-of-order test!)
        push_bytes_field(&mut scope_spans, 1, &scope);

        let mut resource = Vec::new();
        push_bytes_field(
            &mut resource,
            1,
            &encode_kv_str("service.name", "ua-manager"),
        );
        push_bytes_field(
            &mut resource,
            1,
            &encode_kv_str("secret.resource.attr", "MUST_BE_DROPPED"),
        );
        // Resource-level owner/visibility MUST NOT be honored (only span attrs!)
        push_bytes_field(
            &mut resource,
            1,
            &encode_kv_str("ua.owner_canonical_user_id", "mallory"),
        );

        let mut resource_spans = Vec::new();
        push_bytes_field(&mut resource_spans, 2, &scope_spans); // scope_spans BEFORE resource!
        push_bytes_field(&mut resource_spans, 1, &resource);

        let mut req = Vec::new();
        push_bytes_field(&mut req, 1, &resource_spans);

        // Compress with gzip and decode via full entry point
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&req).unwrap();
        let compressed = gz.finish().unwrap();

        let decoded = decode_otlp_trace_request(
            &compressed,
            Some("application/x-protobuf; charset=utf-8"),
            Some("gzip"),
        )
        .unwrap();
        assert_eq!(decoded.format, OtlpFormat::Protobuf);
        assert_eq!(decoded.rejected_spans, 0);
        assert_eq!(decoded.spans.len(), 1);
        let s = decoded.spans[0].inner();
        assert_eq!(s.trace_id, "0123456789abcdef0123456789abcdef");
        assert_eq!(s.span_id, "1122334455667788");
        assert_eq!(s.parent_span_id.as_deref(), Some("8877665544332211"));
        assert_eq!(s.service_name.as_deref(), Some("ua-manager"));
        assert_eq!(s.scope_name.as_deref(), Some("strands.telemetry.tracer"));
        assert_eq!(s.duration_ms, 420);
        assert_eq!(s.status_code, 2);
        assert_eq!(s.team_id.as_deref(), Some("team_alpha"));
        assert_eq!(s.owner_canonical_user_id.as_deref(), Some("alice"));
        assert_eq!(s.visibility_scope, VisibilityScope::Person);
        // C83(4): Owner and visibility scope live in dedicated columns, never duplicated in attributes_json.
        assert!(s.attributes.get("ua.owner_canonical_user_id").is_none());
        assert!(s.attributes.get("ua.visibility_scope").is_none());
        assert!(!s.name.contains("sk-secret-token"));
        assert!(s.name.contains("[REDACTED]"));
        assert!(
            !s.status_message
                .as_deref()
                .unwrap_or_default()
                .contains("sk-ant-api03")
        );

        let serialized = serde_json::to_string(s).unwrap();
        for forbidden in [
            "PRIVATE USER PROMPT",
            "PRIVATE MODEL COMPLETION",
            "TOP SECRET SYSTEM PROMPT",
            "SUPER PRIVATE USER PROMPT",
            "SUPER PRIVATE ASSISTANT OUTPUT",
            "raw stack trace",
            "MUST_BE_DROPPED",
            "mallory",
            "123-45-6789",
            "gen_ai.prompt",
            "gen_ai.input.messages",
        ] {
            assert!(
                !serialized.contains(forbidden),
                "disallowed content '{forbidden}' leaked into stored span: {serialized}"
            );
        }
        assert_eq!(s.attributes["gen_ai.usage.input_tokens"], json!(1200));
        assert_eq!(
            s.attributes["gen_ai.usage.cache_read.input_tokens"],
            json!(800)
        );
        assert_eq!(s.events.len(), 1);
        assert_eq!(s.events[0]["name"], json!("exception"));
        assert_eq!(
            s.events[0]["attributes"]["exception.type"],
            json!("TimeoutError")
        );
        assert!(s.events[0]["attributes"].get("exception.message").is_none());
    }

    #[test]
    fn decodes_real_strands_golden_protobuf_fixture() {
        use base64::Engine;

        let b64 = include_str!("fixtures/golden-strands-otlp-request.b64").trim();
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .expect("valid base64 golden OTLP fixture");
        let decoded =
            decode_otlp_trace_request(&raw, Some("application/x-protobuf"), None).unwrap();
        assert_eq!(decoded.format, OtlpFormat::Protobuf);
        assert_eq!(decoded.rejected_spans, 0);
        assert_eq!(decoded.spans.len(), 6);

        let names: Vec<&str> = decoded
            .spans
            .iter()
            .map(|s| s.inner().name.as_str())
            .collect();
        assert!(names.contains(&"chat"), "missing chat span: {names:?}");
        assert!(
            names.contains(&"execute_tool shell"),
            "missing execute_tool shell: {names:?}"
        );
        assert!(
            names.contains(&"execute_tool http_fetch"),
            "missing execute_tool http_fetch: {names:?}"
        );
        assert!(
            names.contains(&"execute_event_loop_cycle"),
            "missing execute_event_loop_cycle: {names:?}"
        );
        assert!(
            names.contains(&"invoke_agent TeamLead"),
            "missing invoke_agent TeamLead: {names:?}"
        );

        let chat = decoded
            .spans
            .iter()
            .map(Checked::inner)
            .find(|s| s.name == "chat")
            .unwrap();
        assert!(
            chat.attributes["gen_ai.usage.input_tokens"]
                .as_i64()
                .unwrap()
                > 0
        );
        assert!(
            chat.attributes["gen_ai.usage.output_tokens"]
                .as_i64()
                .unwrap()
                > 0
        );

        let wrapper = decoded
            .spans
            .iter()
            .map(Checked::inner)
            .find(|s| s.owner_canonical_user_id.is_some())
            .expect("wrapper span must carry verified owner");
        assert_eq!(wrapper.visibility_scope, VisibilityScope::Person);
        assert!(
            wrapper
                .attributes
                .get("ua.owner_canonical_user_id")
                .is_none()
        );
        assert!(wrapper.attributes.get("ua.visibility_scope").is_none());

        for sp in &decoded.spans {
            let dumped = serde_json::to_string(sp.inner()).unwrap();
            for forbidden in [
                "PRIVATE-SYSTEM-7Q2",
                "PRIVATE-PROMPT-7Q1",
                "PRIVATE-COMPLETION-7Q3",
                "PRIVATE-TOOLINPUT-7Q4",
                "PRIVATE-TOOLOUTPUT-7Q5",
                "sk-ant-api03",
            ] {
                assert!(
                    !dumped.contains(forbidden),
                    "golden Strands fixture leaked '{forbidden}' in span '{}': {dumped}",
                    sp.inner().name
                );
            }
        }
    }

    #[test]
    fn decodes_otlp_json_with_camel_and_snake_case_gzip_and_partial_success() {
        let camel_payload = json!({
            "resourceSpans": [{
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "ua-agent"}},
                        {"key": "ua.team_id", "value": {"stringValue": "team_beta"}},
                        {"key": "secret.env", "value": {"stringValue": "drop-me"}}
                    ]
                },
                "scopeSpans": [{
                    "scope": {"name": "strands.telemetry"},
                    "spans": [{
                        "traceId": "AABBCCDDEEFF00112233445566778899",
                        "spanId": "0011223344556677",
                        "parentSpanId": "0000000000000000",
                        "name": "execute_tool web_search",
                        "kind": "SPAN_KIND_INTERNAL",
                        "startTimeUnixNano": "1776859200000000000",
                        "endTimeUnixNano": "1776859200150000000",
                        "status": {"code": "STATUS_CODE_OK"},
                        "attributes": [
                            {"key": "gen_ai.tool.name", "value": {"stringValue": "web_search"}},
                            {"key": "gen_ai.tool.status", "value": {"stringValue": "success"}},
                            {"key": "gen_ai.server.request.duration", "value": {"doubleValue": "NaN"}},
                            {"key": "gen_ai.prompt", "value": {"stringValue": "secret prompt"}}
                        ],
                        "events": [
                            {"name": "gen_ai.tool.message", "timeUnixNano": "1776859200010000000", "attributes": [{"key": "content", "value": {"stringValue": "secret"}}]},
                            {"name": "ua.retry", "timeUnixNano": "1776859200020000000", "attributes": [{"key": "error.type", "value": {"stringValue": "RateLimitError"}}]}
                        ]
                    }]
                }]
            }]
        });

        // C82(c): Compress valid JSON with gzip and decode
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&serde_json::to_vec(&camel_payload).unwrap())
            .unwrap();
        let gz_json = gz.finish().unwrap();

        let decoded =
            decode_otlp_trace_request(&gz_json, Some("application/json"), Some("gzip")).unwrap();
        assert_eq!(decoded.format, OtlpFormat::Json);
        assert_eq!(decoded.rejected_spans, 0);
        assert_eq!(decoded.spans.len(), 1);
        let s = decoded.spans[0].inner();
        assert_eq!(s.trace_id, "aabbccddeeff00112233445566778899");
        assert_eq!(s.span_id, "0011223344556677");
        assert_eq!(s.parent_span_id, None);
        assert_eq!(s.kind, 1);
        assert_eq!(s.status_code, 1);
        assert_eq!(s.duration_ms, 150);
        // Unstamped span defaults fail-closed to private_unowned even when resource has ua.team_id.
        assert_eq!(s.team_id.as_deref(), Some("team_beta"));
        assert_eq!(s.visibility_scope, VisibilityScope::PrivateUnowned);
        assert_eq!(s.attributes["gen_ai.tool.name"], json!("web_search"));
        assert!(s.attributes.get("gen_ai.prompt").is_none());
        // C80: Proto3 JSON "NaN" doubleValue omitted cleanly without failing the span.
        assert!(s.attributes.get("gen_ai.server.request.duration").is_none());
        assert_eq!(s.events.len(), 1);
        assert_eq!(s.events[0]["name"], json!("ua.retry"));

        // C82(b) + C80: snake_case JSON + empty span name ("unknown") + one bad span -> partial success!
        let snake_payload = json!({
            "resource_spans": [{
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"string_value": "ua-snake"}}
                    ]
                },
                "scope_spans": [{
                    "scope": {"name": "snake.scope"},
                    "spans": [
                        {
                            "trace_id": "11223344556677889900aabbccddeeff",
                            "span_id": "1111222233334444",
                            "name": "",
                            "start_time_unix_nano": "1776859200000000000",
                            "end_time_unix_nano": "1776859200050000000"
                        },
                        {
                            "trace_id": "00000000000000000000000000000000",
                            "span_id": "2222333344445555",
                            "name": "bad-zero-trace"
                        }
                    ]
                }]
            }]
        });
        let snake_res = decode_otlp_trace_request(
            &serde_json::to_vec(&snake_payload).unwrap(),
            Some("application/json"),
            None,
        )
        .unwrap();
        assert_eq!(snake_res.spans.len(), 1);
        assert_eq!(snake_res.spans[0].inner().name, "unknown");
        assert_eq!(
            snake_res.spans[0].inner().service_name.as_deref(),
            Some("ua-snake")
        );
        assert_eq!(snake_res.rejected_spans, 1);
        assert!(snake_res.error_message.is_some());

        // C80: Verify both JSON and Protobuf partial_success encodings
        let json_partial: Value = serde_json::from_slice(&encode_otlp_response(
            OtlpFormat::Json,
            snake_res.rejected_spans,
            snake_res.error_message.as_deref(),
        ))
        .unwrap();
        assert_eq!(json_partial["partialSuccess"]["rejectedSpans"], json!("1"));
        assert!(json_partial["partialSuccess"]["errorMessage"].is_string());

        let pb_partial = encode_otlp_response(
            OtlpFormat::Protobuf,
            snake_res.rejected_spans,
            snake_res.error_message.as_deref(),
        );
        assert!(!pb_partial.is_empty());
        let mut r = ProtoReader::new(&pb_partial);
        assert_eq!(r.read_tag().unwrap(), (1, 2));
        let inner = r.read_bytes().unwrap();
        let mut ir = ProtoReader::new(inner);
        assert_eq!(ir.read_tag().unwrap(), (1, 0));
        assert_eq!(ir.read_varint().unwrap(), 1);
        assert_eq!(ir.read_tag().unwrap(), (2, 2));
        assert!(!ir.read_string().unwrap().is_empty());
    }

    #[test]
    fn rejects_gzip_bomb_unsupported_media_and_over_limit_spans_in_both_formats() {
        // 1. Gzip bomb expanding past 4 MiB -> PayloadTooLarge
        let big = vec![b'A'; MAX_OTLP_DECOMPRESSED_BYTES + 4096];
        let mut gz = GzEncoder::new(Vec::new(), Compression::best());
        gz.write_all(&big).unwrap();
        let compressed = gz.finish().unwrap();
        assert!(compressed.len() < 32_768, "bomb should compress tiny");
        let err = decode_otlp_trace_request(&compressed, Some("application/json"), Some("gzip"))
            .unwrap_err();
        assert!(matches!(err, OtlpDecodeError::PayloadTooLarge(_)));

        // 2. Unsupported Content-Type and Content-Encoding -> UnsupportedMediaType
        assert!(matches!(
            decode_otlp_trace_request(b"{}", Some("text/plain"), None).unwrap_err(),
            OtlpDecodeError::UnsupportedMediaType(_)
        ));
        assert!(matches!(
            decode_otlp_trace_request(b"{}", Some("application/json"), Some("br")).unwrap_err(),
            OtlpDecodeError::UnsupportedMediaType(_)
        ));

        // 3. Corrupt gzip -> BadRequest
        assert!(matches!(
            decode_otlp_trace_request(b"not-gzip", Some("application/json"), Some("gzip"))
                .unwrap_err(),
            OtlpDecodeError::BadRequest(_)
        ));

        // 4. Over MAX_OTLP_SPANS_PER_REQUEST in JSON -> PayloadTooLarge
        let mut many_spans = Vec::with_capacity(MAX_OTLP_SPANS_PER_REQUEST + 1);
        for i in 0..=MAX_OTLP_SPANS_PER_REQUEST {
            many_spans.push(json!({
                "traceId": "0123456789abcdef0123456789abcdef",
                "spanId": format!("{:016x}", i + 1),
                "name": "span"
            }));
        }
        let too_many = json!({
            "resourceSpans": [{"scopeSpans": [{"spans": many_spans}]}]
        });
        assert!(matches!(
            decode_otlp_trace_request(
                &serde_json::to_vec(&too_many).unwrap(),
                Some("application/json"),
                None,
            )
            .unwrap_err(),
            OtlpDecodeError::PayloadTooLarge(_)
        ));

        // 5. C82(d): Over MAX_OTLP_SPANS_PER_REQUEST in Protobuf (2,001 spans) -> PayloadTooLarge
        let trace_id = hex::decode("0123456789abcdef0123456789abcdef").unwrap();
        let mut ss_pb = Vec::new();
        for i in 0..=MAX_OTLP_SPANS_PER_REQUEST {
            let mut sp = Vec::new();
            push_bytes_field(&mut sp, 1, &trace_id);
            push_bytes_field(&mut sp, 2, &(i as u64 + 1).to_be_bytes());
            push_str_field(&mut sp, 5, "s");
            push_bytes_field(&mut ss_pb, 2, &sp);
        }
        let mut rs_pb = Vec::new();
        push_bytes_field(&mut rs_pb, 2, &ss_pb);
        let mut req_pb = Vec::new();
        push_bytes_field(&mut req_pb, 1, &rs_pb);
        assert!(matches!(
            decode_otlp_trace_request(&req_pb, Some("application/x-protobuf"), None).unwrap_err(),
            OtlpDecodeError::PayloadTooLarge(_)
        ));

        // 6. Deeply nested ArrayValue in protobuf -> BadRequest (no stack overflow!)
        let mut nested = Vec::new();
        push_str_field(&mut nested, 1, "leaf");
        for _ in 0..(MAX_PROTO_DEPTH + 4) {
            let mut arr = Vec::new();
            push_bytes_field(&mut arr, 1, &nested);
            let mut av = Vec::new();
            push_bytes_field(&mut av, 5, &arr);
            nested = av;
        }
        assert!(matches!(
            decode_proto_any_value(&nested, 1).unwrap_err(),
            OtlpDecodeError::BadRequest(_)
        ));
    }

    #[test]
    fn encodes_bool_kv_round_trip_for_allowed_keys() {
        let kv = encode_kv_bool("gen_ai.tool.status", true);
        let mut out = Map::new();
        decode_proto_key_value_filtered(&kv, is_allowed_otlp_attribute_key, &mut out, 1).unwrap();
        assert_eq!(out["gen_ai.tool.status"], json!(true));
    }
}

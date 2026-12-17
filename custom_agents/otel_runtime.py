"""OpenTelemetry helpers layered onto the existing Strands telemetry surface (C10, C79, C90).

Security and operability invariants:
- One decision point (`resolve_otlp_trace_export_target`) resolves `(endpoint, headers)` together:
  - Auto-routes traces to `{activity_collector_base_url}/v1/traces` ONLY when `otel.enabled` is
    true, `enable_traces` is true, `activity_collector_otlp_ingest_enabled` is true, AND no
    operator endpoint is configured (`otel.otlp_endpoint` is empty AND
    `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is unset).
  - Attaches `Authorization: Bearer <ingest_token>` ONLY when auto-routing to the local collector,
    strictly in memory on the exporter's `headers` argument (NEVER via `OTEL_EXPORTER_OTLP_HEADERS`,
    config, or manifests) and NEVER on an operator's external endpoint.
  - Metrics stay on their existing `StrandsTelemetry.setup_meter` destination and NEVER receive the
    activity collector ingest token.
- Local-collector trace export ONLY enables gzip compression (`Compression.Gzip`), bounded batch
  export (`max_export_batch_size=128`), a 5-second timeout, and SDK GenAI content redaction
  (`gen_ai_unredacted_attributes=` appended to `OTEL_SEMCONV_STABILITY_OPT_IN`). Operator-configured
  external OTLP endpoints keep their existing Strands/OTel behavior untouched (C90).
- Logged destination labels include only `scheme://host[:port]` (never credentials, paths, or query
  parameters, C90).
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Mapping, MutableMapping, Optional
from urllib.parse import urlsplit

from opentelemetry import trace as trace_api

from env_secrets import get_env_with_file_fallback

LOGGER = logging.getLogger(__name__)

_OTEL_INIT_LOCK = threading.Lock()
_OTEL_CONFIGURED = False
_OTEL_CONFIGURATION_KEY: Optional[tuple[Any, ...]] = None
_ACTIVE_TRACER_PROVIDER: Any = None
_ATEXIT_REGISTERED = False

DEFAULT_OTLP_BATCH_MAX_EXPORT_SIZE = 128
DEFAULT_OTLP_EXPORT_TIMEOUT_SECONDS = 5.0
DEFAULT_OTLP_SHUTDOWN_FLUSH_TIMEOUT_MS = 2000
OTEL_SEMCONV_STABILITY_OPT_IN_ENV = "OTEL_SEMCONV_STABILITY_OPT_IN"
GEN_AI_REDACT_OPT_IN_ENTRY = "gen_ai_unredacted_attributes="


@dataclass(frozen=True)
class OtlpTraceExportTarget:
    """Resolved OTLP trace destination and in-memory headers from a single decision point (C10)."""

    endpoint: Optional[str]
    headers: Dict[str, str]
    routed_to_local_collector: bool
    warning_reason: Optional[str] = None
    destination_label: str = "default-otlp-environment"


def sanitize_endpoint_for_log(url: Optional[str]) -> str:
    """Return only ``scheme://host[:port]`` so URL credentials/query keys are never logged (C90)."""

    raw = str(url or "").strip()
    if not raw:
        return "default-otlp-environment"
    try:
        parsed = urlsplit(raw)
        scheme = (parsed.scheme or "").strip().lower()
        hostname = (parsed.hostname or "").strip()
        if not scheme or not hostname:
            return "<configured-endpoint>"
        host_repr = f"[{hostname}]" if ":" in hostname else hostname
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port is not None:
            return f"{scheme}://{host_repr}:{port}"
        return f"{scheme}://{host_repr}"
    except Exception as exc:  # noqa: BLE001
        LOGGER.debug("Could not parse OTLP endpoint for safe display: %s", exc)
        return "<configured-endpoint>"


def ensure_otel_content_redaction_opt_in(
    env: Optional[MutableMapping[str, str]] = None,
) -> str:
    """Append ``gen_ai_unredacted_attributes=`` to ``OTEL_SEMCONV_STABILITY_OPT_IN`` without
    overwriting existing operator entries (C10, C79)."""

    target_env = os.environ if env is None else env
    existing = str(target_env.get(OTEL_SEMCONV_STABILITY_OPT_IN_ENV) or "").strip()
    parts = [part.strip() for part in existing.split(",") if part.strip()]
    has_entry = any(part.startswith("gen_ai_unredacted_attributes=") for part in parts)
    if not has_entry:
        parts.append(GEN_AI_REDACT_OPT_IN_ENTRY)
    merged = ",".join(parts)
    target_env[OTEL_SEMCONV_STABILITY_OPT_IN_ENV] = merged
    return merged


def resolve_otlp_trace_export_target(
    *,
    otlp_endpoint: Optional[str],
    headers: Optional[Mapping[str, str]],
    activity_collector_base_url: Optional[str] = None,
    activity_collector_ingest_token_env_var: str = "ACTIVITY_COLLECTOR_INGEST_TOKEN",
    activity_collector_otlp_ingest_enabled: bool = True,
    env: Optional[Mapping[str, str]] = None,
) -> OtlpTraceExportTarget:
    """Single decision point resolving OTLP trace ``(endpoint, headers)`` together (C10 amended).

    Never attaches the activity collector ingest token to an external/operator endpoint, and never
    mutates ``OTEL_EXPORTER_OTLP_HEADERS``.
    """

    source_env = os.environ if env is None else env
    base_headers = {str(k): str(v) for k, v in (headers or {}).items()}

    explicit_endpoint = str(otlp_endpoint or "").strip()
    if explicit_endpoint:
        return OtlpTraceExportTarget(
            endpoint=explicit_endpoint,
            headers=base_headers,
            routed_to_local_collector=False,
            destination_label=sanitize_endpoint_for_log(explicit_endpoint),
        )

    env_traces_endpoint = str(
        source_env.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or ""
    ).strip()
    if env_traces_endpoint:
        return OtlpTraceExportTarget(
            endpoint=env_traces_endpoint,
            headers=base_headers,
            routed_to_local_collector=False,
            destination_label=sanitize_endpoint_for_log(env_traces_endpoint),
        )

    if not activity_collector_otlp_ingest_enabled:
        return OtlpTraceExportTarget(
            endpoint=None,
            headers=base_headers,
            routed_to_local_collector=False,
            warning_reason=(
                "Local OTLP trace auto-routing skipped because activity_collector.otlp_ingest_enabled "
                "is false; traces will use default OpenTelemetry exporter settings without collector auth."
            ),
        )

    collector_base = str(activity_collector_base_url or "").strip().rstrip("/")
    if not collector_base:
        return OtlpTraceExportTarget(
            endpoint=None,
            headers=base_headers,
            routed_to_local_collector=False,
            warning_reason=(
                "Local OTLP trace auto-routing skipped because activity_collector.base_url is not set; "
                "traces will use default OpenTelemetry exporter settings without collector auth."
            ),
        )

    token_env = (
        str(activity_collector_ingest_token_env_var or "").strip()
        or "ACTIVITY_COLLECTOR_INGEST_TOKEN"
    )
    ingest_token = get_env_with_file_fallback(token_env, env=source_env)
    if not ingest_token:
        return OtlpTraceExportTarget(
            endpoint=None,
            headers=base_headers,
            routed_to_local_collector=False,
            warning_reason=(
                f"Local OTLP trace auto-routing skipped because {token_env} (or {token_env}_FILE) "
                "is not set in this process; traces will use default OpenTelemetry exporter settings "
                "without collector auth."
            ),
        )

    local_endpoint = f"{collector_base}/v1/traces"
    local_headers = dict(base_headers)
    local_headers["Authorization"] = f"Bearer {ingest_token}"
    return OtlpTraceExportTarget(
        endpoint=local_endpoint,
        headers=local_headers,
        routed_to_local_collector=True,
        destination_label=sanitize_endpoint_for_log(local_endpoint),
    )


def _headers_fingerprint(headers: Mapping[str, str]) -> str:
    """Hash headers so in-memory configuration keys never retain raw secrets."""

    digest = hashlib.sha256()
    for k, v in sorted(headers.items()):
        digest.update(k.encode("utf-8"))
        digest.update(b"=")
        digest.update(v.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def shutdown_strands_otel(timeout_millis: int = DEFAULT_OTLP_SHUTDOWN_FLUSH_TIMEOUT_MS) -> None:
    """Best-effort, bounded shutdown flush of the active tracer provider."""

    provider = _ACTIVE_TRACER_PROVIDER
    if provider is None:
        return
    with contextlib.suppress(Exception):
        force_flush = getattr(provider, "force_flush", None)
        if callable(force_flush):
            force_flush(timeout_millis=max(100, int(timeout_millis)))
    with contextlib.suppress(Exception):
        shutdown = getattr(provider, "shutdown", None)
        if callable(shutdown):
            shutdown()


def reset_otel_configuration_for_tests() -> None:
    """Reset process-local OTel init guard between tests."""

    global _OTEL_CONFIGURED, _OTEL_CONFIGURATION_KEY, _ACTIVE_TRACER_PROVIDER
    with _OTEL_INIT_LOCK:
        shutdown_strands_otel(timeout_millis=500)
        _OTEL_CONFIGURED = False
        _OTEL_CONFIGURATION_KEY = None
        _ACTIVE_TRACER_PROVIDER = None


def configure_strands_otel(
    *,
    enabled: bool,
    enable_traces: bool,
    enable_metrics: bool,
    otlp_endpoint: Optional[str],
    service_name: Optional[str],
    headers: Optional[Dict[str, str]],
    logger: logging.Logger,
    activity_collector_base_url: Optional[str] = None,
    activity_collector_ingest_token_env_var: str = "ACTIVITY_COLLECTOR_INGEST_TOKEN",
    activity_collector_otlp_ingest_enabled: bool = True,
    tracer_provider: Any = None,
) -> bool:
    """Initialize Strands/OpenTelemetry exporters once per process when enabled (C10, C79, C90)."""
    global _OTEL_CONFIGURED, _OTEL_CONFIGURATION_KEY, _ACTIVE_TRACER_PROVIDER, _ATEXIT_REGISTERED

    if not enabled:
        return False

    target = resolve_otlp_trace_export_target(
        otlp_endpoint=otlp_endpoint,
        headers=headers,
        activity_collector_base_url=activity_collector_base_url,
        activity_collector_ingest_token_env_var=activity_collector_ingest_token_env_var,
        activity_collector_otlp_ingest_enabled=activity_collector_otlp_ingest_enabled,
    )

    configuration_key = (
        bool(enable_traces),
        bool(enable_metrics),
        str(target.endpoint or ""),
        bool(target.routed_to_local_collector),
        str(service_name or ""),
        _headers_fingerprint(target.headers),
    )

    with _OTEL_INIT_LOCK:
        if _OTEL_CONFIGURED and _OTEL_CONFIGURATION_KEY == configuration_key:
            return True

        from strands.telemetry.config import StrandsTelemetry

        if service_name:
            os.environ.setdefault("OTEL_SERVICE_NAME", service_name)

        telemetry = StrandsTelemetry(tracer_provider=tracer_provider)

        if enable_traces:
            if target.warning_reason:
                logger.warning(
                    "%s event=otel_local_trace_autoroute_skipped",
                    target.warning_reason,
                )
            if target.routed_to_local_collector:
                # Apply local-collector redaction, gzip compression, bounded batch size, and
                # short timeout ONLY when routing to the local ua-telemetry collector (C90).
                ensure_otel_content_redaction_opt_in()
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    Compression,
                    OTLPSpanExporter,
                )
                from opentelemetry.sdk.trace.export import BatchSpanProcessor

                exporter_kwargs: Dict[str, Any] = {
                    "compression": Compression.Gzip,
                    "timeout": DEFAULT_OTLP_EXPORT_TIMEOUT_SECONDS,
                }
                if target.endpoint:
                    exporter_kwargs["endpoint"] = target.endpoint
                if target.headers:
                    # Headers (including local collector Bearer token) stay strictly in memory.
                    exporter_kwargs["headers"] = dict(target.headers)

                otlp_exporter = OTLPSpanExporter(**exporter_kwargs)
                batch_processor = BatchSpanProcessor(
                    otlp_exporter,
                    max_export_batch_size=DEFAULT_OTLP_BATCH_MAX_EXPORT_SIZE,
                    export_timeout_millis=int(DEFAULT_OTLP_EXPORT_TIMEOUT_SECONDS * 1000),
                )
                telemetry.tracer_provider.add_span_processor(batch_processor)
            else:
                # Preserve operator endpoint configuration and OTel environment variables untouched.
                otlp_kwargs: Dict[str, Any] = {}
                if target.endpoint:
                    otlp_kwargs["endpoint"] = target.endpoint
                if target.headers:
                    otlp_kwargs["headers"] = dict(target.headers)
                telemetry.setup_otlp_exporter(**otlp_kwargs)

            _ACTIVE_TRACER_PROVIDER = telemetry.tracer_provider
            if not _ATEXIT_REGISTERED:
                atexit.register(shutdown_strands_otel)
                _ATEXIT_REGISTERED = True
            logger.info(
                "Configured Strands OTLP trace export. "
                "event=otel_trace_export_configured destination=%s local_collector=%s",
                target.destination_label,
                str(target.routed_to_local_collector).lower(),
            )
        if enable_metrics:
            # Metrics stay on their own destination and never receive the collector ingest token.
            telemetry.setup_meter(enable_otlp_exporter=True)
            logger.info("Enabled Strands OTEL metrics export.")

        _OTEL_CONFIGURED = True
        _OTEL_CONFIGURATION_KEY = configuration_key
        return True


def current_trace_context() -> tuple[Optional[str], Optional[str]]:
    """Return current trace/span ids when an OpenTelemetry span is active."""
    span = trace_api.get_current_span()
    context = span.get_span_context()
    if context is None or not context.is_valid:
        return None, None
    return f"{context.trace_id:032x}", f"{context.span_id:016x}"


@contextlib.contextmanager
def start_runtime_span(
    name: str,
    *,
    enabled: bool,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[None]:
    """Start a lightweight wrapper span when OTEL is enabled."""
    if not enabled:
        yield
        return
    tracer = trace_api.get_tracer("team_nats_agents.runtime")
    with tracer.start_as_current_span(name, attributes=attributes or {}):
        yield

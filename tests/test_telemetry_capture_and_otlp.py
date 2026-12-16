"""Phase 2 tests for rich Python telemetry capture hooks, separated client buffers, and local OTLP ingest (A3)."""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from opentelemetry.sdk.trace import TracerProvider

from assistant_gateway.config import GatewayInstanceConfig
from custom_agents.activity_callbacks import ActivityPhaseCallbackHandler
from custom_agents.activity_client import (
    ActivityCollectorClient,
    ActivityCollectorClientSettings,
)
from custom_agents.otel_runtime import (
    GEN_AI_REDACT_OPT_IN_ENTRY,
    OTEL_SEMCONV_STABILITY_OPT_IN_ENV,
    configure_strands_otel,
    ensure_otel_content_redaction_opt_in,
    reset_otel_configuration_for_tests,
    resolve_otlp_trace_export_target,
    shutdown_strands_otel,
)
from custom_agents.telemetry_capture import (
    TelemetryCaptureSettings,
    build_action_record,
    build_telemetry_redaction_rules,
    build_turn_record,
    build_ua_trace_attributes,
    classify_usage_status,
    derive_action_id,
    extract_strands_turn_usage,
    redact_and_cap_preview,
    resolve_telemetry_visibility,
)
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.enums import TaskActivityStage, TaskActivityType
from knowledge_base.sensitive_content import SensitiveContentRules
from tests.telemetry_support import RunningTelemetryCollector


@dataclass
class _FakeInvocation:
    usage: dict[str, Any]
    cycles: list[Any] = field(default_factory=list)


@dataclass
class _FakeToolMetric:
    call_count: int


@dataclass
class _FakeMetrics:
    latest_agent_invocation: Any = None
    accumulated_usage: dict[str, Any] = field(default_factory=dict)
    accumulated_metrics: dict[str, Any] = field(default_factory=dict)
    cycle_count: int = 0
    tool_metrics: dict[str, Any] = field(default_factory=dict)


def test_turn_usage_extraction_status_and_whole_number_contract() -> None:
    """Observed, partial, and missing usage_status plus whole-int/bool wire contract (C80)."""

    observed_result = SimpleNamespace(
        metrics=_FakeMetrics(
            latest_agent_invocation=_FakeInvocation(
                usage={
                    "inputTokens": 1200,
                    "outputTokens": 350,
                    "cacheReadInputTokens": 800,
                    "cacheWriteInputTokens": 100,
                    "reasoningTokens": 75,
                },
                cycles=[object(), object()],
            ),
            accumulated_metrics={"latencyMs": 950.4, "timeToFirstByteMs": 140.7},
            tool_metrics={"shell": _FakeToolMetric(call_count=2), "read": _FakeToolMetric(call_count=1)},
        )
    )
    usage = extract_strands_turn_usage(observed_result)
    assert usage["input_tokens"] == 1200
    assert usage["output_tokens"] == 350
    assert usage["total_tokens"] == 1550
    assert usage["cache_read_tokens"] == 800
    assert usage["cache_write_tokens"] == 100
    assert usage["reasoning_tokens"] == 75
    assert usage["sdk_latency_ms"] == 950
    assert usage["first_token_ms"] == 141
    assert usage["cycle_count"] == 2
    assert usage["tool_call_count"] == 3

    rec = build_turn_record(
        team_id="team_alpha",
        owner_canonical_user_id="alice",
        visibility_scope="person",
        provider="anthropic",
        model_id="claude-sonnet-4",
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        total_tokens=usage["total_tokens"],
        cache_read_tokens=usage["cache_read_tokens"],
        cache_write_tokens=usage["cache_write_tokens"],
        reasoning_tokens=usage["reasoning_tokens"],
        latency_ms=950.6,
        first_token_ms=140.2,
        cycle_count=usage["cycle_count"],
        tool_call_count=usage["tool_call_count"],
        failover_occurred=True,
        failover_from_model="anthropic/claude-sonnet-4",
        failover_to_model="openai/gpt-5",
        failover_reason="rate limit Bearer sk-live-secret-12345678901234567890",
        outcome="completed",
    )
    assert rec["usage_status"] == "observed"
    assert type(rec["latency_ms"]) is int and rec["latency_ms"] == 951
    assert type(rec["first_token_ms"]) is int and rec["first_token_ms"] == 140
    assert type(rec["failover_occurred"]) is bool and rec["failover_occurred"] is True
    assert "sk-live-secret" not in (rec["failover_reason"] or "")
    assert "[REDACTED]" in (rec["failover_reason"] or "")

    assert classify_usage_status(input_tokens=100, output_tokens=None, total_tokens=None) == "partial"
    assert classify_usage_status(input_tokens=None, output_tokens=None, total_tokens=200) == "partial"
    assert classify_usage_status(input_tokens=None, output_tokens=None, total_tokens=None) == "missing"

    missing_usage = extract_strands_turn_usage(SimpleNamespace(metrics=None))
    assert classify_usage_status(
        input_tokens=missing_usage["input_tokens"],
        output_tokens=missing_usage["output_tokens"],
        total_tokens=missing_usage["total_tokens"],
    ) == "missing"


def test_visibility_stamping_strictly_follows_verified_person_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C05: Unverified person-origin tasks stamp private_unowned, never system or team."""

    import custom_agents.access_runtime as access_runtime

    # 1. Verified person -> ("person", "alice")
    monkeypatch.setattr(access_runtime, "verified_person_id", lambda _a: "alice")
    agent = SimpleNamespace(id="lead-1", team_id="team_x", named_agent_type="TeamArchitect")
    assert resolve_telemetry_visibility(agent) == ("person", "alice")

    # 2. Unverified person claim -> ("private_unowned", None)
    monkeypatch.setattr(access_runtime, "verified_person_id", lambda _a: None)
    claimed_meta = SimpleNamespace(
        requester_type="user",
        gateway_context=SimpleNamespace(sender_canonical_user_id="bob", task_context=object()),
    )
    assert resolve_telemetry_visibility(agent, msg_meta=claimed_meta) == ("private_unowned", None)

    # 3. InternalImprovementAgent with no person claim -> ("system", None)
    sys_agent = SimpleNamespace(
        id="imp-1", team_id="team_x", named_agent_type="InternalImprovementAgent"
    )
    assert resolve_telemetry_visibility(sys_agent) == ("system", None)

    # 4. Team-level non-person work -> ("team", None)
    team_agent = SimpleNamespace(id="wrk-1", team_id="team_x", named_agent_type="ResearchAgent")
    assert resolve_telemetry_visibility(team_agent) == ("team", None)

    # 5. UA trace attributes include verified owner only for person scope
    monkeypatch.setattr(access_runtime, "verified_person_id", lambda _a: "alice")
    attrs = build_ua_trace_attributes(
        agent, turn_id="turn-1", task_id="task-1", top_level_task_id="root-1"
    )
    assert attrs["ua.team_id"] == "team_x"
    assert attrs["ua.visibility_scope"] == "person"
    assert attrs["ua.owner_canonical_user_id"] == "alice"
    assert attrs["ua.turn_id"] == "turn-1"


def test_sensitive_content_redaction_and_preview_caps_including_custom_patterns() -> None:
    """A3: SensitiveContentRules redacts secrets + custom patterns; 512 default, 4 KB debug opt-in."""

    rules = build_telemetry_redaction_rules(
        {
            "sensitive_content": {
                "blocked_patterns": [{"name": "internal_acct", "pattern": r"ACCT-\d{6}"}]
            }
        }
    )
    assert isinstance(rules, SensitiveContentRules)
    raw_input = (
        "token=ghp_1234567890abcdef1234567890abcdef "
        "ssn 123-45-6789 "
        "acct ACCT-998877 "
        + "a" * 1200
    )

    preview, changed, raw_bytes = redact_and_cap_preview(raw_input, max_chars=512, rules=rules)
    assert changed is True
    assert raw_bytes == len(raw_input.encode("utf-8"))
    assert preview is not None and len(preview) == 512
    assert "ghp_123456" not in preview
    assert "123-45-6789" not in preview
    assert "ACCT-998877" not in preview
    assert "[REDACTED]" in preview

    # Default capture settings omit debug previews
    default_rec = build_action_record(
        action_id="call_op_1",
        tool_name="http_fetch",
        phase="completed",
        tool_input=raw_input,
        tool_output="Bearer sk-output-secret-12345678901234567890 " + "b" * 1000,
        capture_settings=TelemetryCaptureSettings(
            preview_max_chars=512,
            debug_preview_enabled=False,
            debug_preview_max_chars=4096,
            rules=rules,
        ),
    )
    assert default_rec["redaction_applied"] is True
    assert len(default_rec["redacted_input_preview"]) == 512
    assert default_rec["debug_input_preview"] is None
    assert default_rec["debug_output_preview"] is None

    # Admin opt-in debug_preview_enabled retains up to 4 KB while STILL redacting secrets!
    debug_rec = build_action_record(
        action_id="call_op_2",
        tool_name="http_fetch",
        phase="completed",
        tool_input=raw_input,
        tool_output="Bearer sk-output-secret-12345678901234567890 " + "b" * 5000,
        capture_settings=TelemetryCaptureSettings(
            preview_max_chars=512,
            debug_preview_enabled=True,
            debug_preview_max_chars=4096,
            rules=rules,
        ),
    )
    assert debug_rec["debug_input_preview"] is not None
    assert len(debug_rec["debug_input_preview"]) > 512
    assert "ghp_123456" not in debug_rec["debug_input_preview"]
    assert "ACCT-998877" not in debug_rec["debug_input_preview"]
    assert debug_rec["debug_output_preview"] is not None
    assert len(debug_rec["debug_output_preview"]) == 4096
    assert "sk-output-secret" not in debug_rec["debug_output_preview"]


def test_action_id_correlation_and_activity_callbacks_proposed_emission() -> None:
    """C06: Unified action_id from step_tool_call_id or deterministic fallback; proposed phase emitted."""

    assert derive_action_id("step-call-42", agent_id="a1", turn_id="t1", call_seq=1) == "step-call-42"
    fb1 = derive_action_id(None, agent_id="a1", turn_id="t1", call_seq=1, raw_tool_use_id="tu-1")
    fb2 = derive_action_id(None, agent_id="a1", turn_id="t1", call_seq=1, raw_tool_use_id="tu-1")
    fb3 = derive_action_id(None, agent_id="a1", turn_id="t1", call_seq=2, raw_tool_use_id="tu-1")
    assert fb1 == fb2 and fb1 != fb3 and fb1.startswith("act_")

    activities: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: activities.append(kw),
        task_id="task-9",
        emit_telemetry_action=actions.append,
        action_context={
            "team_id": "team_alpha",
            "owner_canonical_user_id": "alice",
            "visibility_scope": "person",
            "agent_id": "lead-1",
            "turn_id": "turn-9",
        },
    )
    handler(
        current_tool_use={
            "toolUseId": "tu-abc",
            "step_tool_call_id": "step_call_99",
            "name": "web_search",
            "input": {"query": "rust telemetry", "api_key": "sk-secret-12345678901234567890"},
        }
    )
    assert len(activities) == 1
    assert len(actions) == 1
    assert actions[0]["action_id"] == "step_call_99"
    assert actions[0]["raw_tool_use_id"] == "tu-abc"
    assert actions[0]["phase"] == "proposed"
    assert actions[0]["tool_name"] == "web_search"
    assert "sk-secret-" not in (actions[0]["redacted_input_preview"] or "")


@pytest.mark.asyncio
async def test_access_decision_hook_emits_correlated_lifecycle_replays_and_stays_fire_and_forget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C06: AccessDecisionHook emits allowed/started/completed, denied, failed, replay attempt_number, and never fails on telemetry error."""

    import custom_agents.access_runtime as ar
    from custom_agents.access_runtime import AccessDecisionHook

    captured: list[dict[str, Any]] = []
    agent = SimpleNamespace(
        id="agent-1",
        name="Worker-1",
        team_id="team_alpha",
        named_agent_type="ResearchAgent",
        emit_telemetry_action=captured.append,
        _active_msg_meta=None,
        _active_task_id="task-42",
        task_manager=None,
    )
    hook = AccessDecisionHook(agent)
    monkeypatch.setattr(ar, "verified_person_id", lambda _a: "alice")
    monkeypatch.setattr(ar, "call_operation_id", lambda _a, _e: "step_op_42")
    monkeypatch.setattr(hook, "_record_post_access_outward_begin", lambda *_a, **_kw: None)

    allowed_outcome = SimpleNamespace(
        decision=SimpleNamespace(
            allowed=True, tool_id="fn:web", operation="search", reason="granted"
        ),
        task_id="task-42",
        identity_key=None,
        consumed_grant_ids=(),
        refusal_reason_code=None,
    )
    monkeypatch.setattr(ar, "_decide_call_outcome", lambda *_a, **_kw: allowed_outcome)

    before_ev = SimpleNamespace(
        cancel_tool=False,
        selected_tool=object(),
        tool_use={"toolUseId": "tu-1", "name": "web_search", "input": {"q": "rust"}},
    )
    await hook.before_tool_call(before_ev)
    after_ev = SimpleNamespace(
        cancel_tool=False,
        tool_use=before_ev.tool_use,
        result={"status": "success", "content": [{"text": "found 3 results"}]},
        exception=None,
    )
    hook.after_tool_call(after_ev)

    # Replay of same step_op_42 increments attempt_number to 2 and records failed phase on error!
    await hook.before_tool_call(before_ev)
    fail_ev = SimpleNamespace(
        cancel_tool=False,
        tool_use=before_ev.tool_use,
        result={"status": "error", "content": [{"text": "network timeout"}]},
        exception=TimeoutError("timed out"),
    )
    hook.after_tool_call(fail_ev)

    # Denied call emits denied phase with denial_reason and cancels tool
    denied_outcome = SimpleNamespace(
        decision=SimpleNamespace(
            allowed=False,
            tool_id="fn:shell",
            operation="exec",
            reason="Requires admin grant Bearer sk-secret-12345678901234567890",
        ),
        task_id="task-42",
        identity_key=None,
        consumed_grant_ids=(),
        refusal_reason_code="missing_grant",
    )
    monkeypatch.setattr(ar, "_decide_call_outcome", lambda *_a, **_kw: denied_outcome)
    monkeypatch.setattr(ar, "refusal_text", lambda *_a, **_kw: "denied")
    denied_ev = SimpleNamespace(
        cancel_tool=False,
        selected_tool=object(),
        tool_use={"toolUseId": "tu-2", "name": "shell", "input": {"cmd": "rm -rf"}},
    )
    await hook.before_tool_call(denied_ev)
    assert denied_ev.cancel_tool == "denied"

    assert [(c["action_id"], c["phase"], c["attempt_number"]) for c in captured] == [
        ("step_op_42", "allowed", 1),
        ("step_op_42", "started", 1),
        ("step_op_42", "completed", 1),
        ("step_op_42", "allowed", 2),
        ("step_op_42", "started", 2),
        ("step_op_42", "failed", 2),
        ("step_op_42", "denied", 3),
    ]
    assert captured[2]["duration_ms"] >= 0
    assert captured[5]["error_kind"] == "TimeoutError"
    assert "sk-secret-" not in (captured[6]["denial_reason"] or "")

    # Fire-and-forget: raising emitter NEVER changes or breaks an access decision!
    def _boom(_rec):
        raise RuntimeError("telemetry offline")

    agent.emit_telemetry_action = _boom
    monkeypatch.setattr(ar, "_decide_call_outcome", lambda *_a, **_kw: allowed_outcome)
    safe_ev = SimpleNamespace(
        cancel_tool=False,
        selected_tool=object(),
        tool_use={"toolUseId": "tu-3", "name": "web_search", "input": {"q": "ok"}},
    )
    await hook.before_tool_call(safe_ev)
    assert safe_ev.cancel_tool is False


def test_otel_target_decision_point_token_isolation_and_semconv_merge(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C10 amended + C79: Single decision point, in-memory token only on local collector, semconv append."""

    reset_otel_configuration_for_tests()
    try:
        # 1. Auto-route to local collector attaches Bearer token ONLY in memory (never OTEL_EXPORTER_OTLP_HEADERS)
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_HEADERS", raising=False)
        local_target = resolve_otlp_trace_export_target(
            otlp_endpoint=None,
            headers=None,
            activity_collector_base_url="http://127.0.0.1:8787",
            activity_collector_ingest_token_env_var="ACTIVITY_COLLECTOR_INGEST_TOKEN",
            activity_collector_otlp_ingest_enabled=True,
            env={"ACTIVITY_COLLECTOR_INGEST_TOKEN": "aci_local_secret_token"},
        )
        assert local_target.routed_to_local_collector is True
        assert local_target.endpoint == "http://127.0.0.1:8787/v1/traces"
        assert local_target.headers["Authorization"] == "Bearer aci_local_secret_token"
        assert "OTEL_EXPORTER_OTLP_HEADERS" not in os.environ

        # 2. Explicit otlp_endpoint -> NEVER attaches collector ingest token!
        ext_target = resolve_otlp_trace_export_target(
            otlp_endpoint="https://otel.external.example/v1/traces",
            headers={"X-Custom": "1"},
            activity_collector_base_url="http://127.0.0.1:8787",
            env={"ACTIVITY_COLLECTOR_INGEST_TOKEN": "aci_local_secret_token"},
        )
        assert ext_target.routed_to_local_collector is False
        assert ext_target.endpoint == "https://otel.external.example/v1/traces"
        assert "Authorization" not in ext_target.headers
        assert ext_target.headers == {"X-Custom": "1"}

        # 3. OTEL_EXPORTER_OTLP_TRACES_ENDPOINT set -> NEVER attaches collector ingest token!
        env_target = resolve_otlp_trace_export_target(
            otlp_endpoint=None,
            headers=None,
            activity_collector_base_url="http://127.0.0.1:8787",
            env={
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://localhost:4318/v1/traces",
                "ACTIVITY_COLLECTOR_INGEST_TOKEN": "aci_local_secret_token",
            },
        )
        assert env_target.routed_to_local_collector is False
        assert env_target.endpoint == "http://localhost:4318/v1/traces"
        assert "Authorization" not in env_target.headers

        # 4. Missing ingest token -> no token attached anywhere + clear warning reason
        no_tok_target = resolve_otlp_trace_export_target(
            otlp_endpoint=None,
            headers=None,
            activity_collector_base_url="http://127.0.0.1:8787",
            env={},
        )
        assert no_tok_target.routed_to_local_collector is False
        assert "Authorization" not in no_tok_target.headers
        assert no_tok_target.warning_reason and "ACTIVITY_COLLECTOR_INGEST_TOKEN" in no_tok_target.warning_reason

        # 5. C79: ensure_otel_content_redaction_opt_in preserves existing operator opt-in entries
        sample_env = {OTEL_SEMCONV_STABILITY_OPT_IN_ENV: "http,database/dup"}
        merged = ensure_otel_content_redaction_opt_in(sample_env)
        assert "http" in merged and "database/dup" in merged
        assert GEN_AI_REDACT_OPT_IN_ENTRY in merged
        # Idempotent second call does not duplicate
        assert ensure_otel_content_redaction_opt_in(sample_env) == merged

        # 6. Metrics setup never receives collector ingest token, and startup log never prints token
        monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "aci_secret_never_log_999")
        test_logger = logging.getLogger("test.otel_runtime.isolation")
        provider = TracerProvider()
        with (
            patch("strands.telemetry.config.StrandsTelemetry.setup_meter") as mock_meter,
            caplog.at_level(logging.INFO, logger=test_logger.name),
        ):
            configured = configure_strands_otel(
                enabled=True,
                enable_traces=True,
                enable_metrics=True,
                otlp_endpoint=None,
                service_name="ua-test",
                headers=None,
                logger=test_logger,
                activity_collector_base_url="http://127.0.0.1:8787",
                tracer_provider=provider,
            )
        assert configured is True
        mock_meter.assert_called_once_with(enable_otlp_exporter=True)
        assert "OTEL_EXPORTER_OTLP_HEADERS" not in os.environ
        assert "event=otel_trace_export_configured" in caplog.text
        assert "aci_secret_never_log_999" not in caplog.text
    finally:
        reset_otel_configuration_for_tests()


@pytest.mark.asyncio
async def test_separated_buffers_byte_bounded_batches_and_end_to_end_ingest(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C12 + A3: Telemetry bursts never evict live activity events; turns & actions persist in ua-telemetry."""

    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "u-tok")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "a-tok")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "i-tok")

    config = GatewayInstanceConfig.create(
        instance_name="telemetry-e2e",
        instance_root=str(tmp_path / "instance"),
        team_id="team_e2e",
        timezone="UTC",
    )
    config.activity_collector.debug_preview_enabled = True
    config.activity_collector.debug_preview_max_chars = 4096

    async with RunningTelemetryCollector(config) as collector:
        client = ActivityCollectorClient(
            ActivityCollectorClientSettings(
                base_url=collector.base_url,
                batch_max_events=25,
                max_buffered_events=50,
                max_buffered_telemetry=10,
                max_batch_bytes=12_000,  # forces multi-batch byte-bounded splitting!
                flush_interval_seconds=60.0,
            ),
            logger=logging.getLogger("test.activity_client.e2e"),
        )
        await client.start()
        try:
            # Queue 3 live activity events first
            for idx in range(3):
                client._enqueue_event(
                    TaskActivityEvent(
                        activity_event_id=f"evt-live-{idx}",
                        created_at="2026-04-22T12:00:00+00:00",
                        sequence=idx + 1,
                        team_id="team_e2e",
                        top_level_task_id="root-1",
                        task_id="root-1",
                        activity_type=TaskActivityType.TOOL_PHASE,
                        stage=TaskActivityStage.RUNNING,
                        summary=f"Live step {idx}",
                    )
                )
            # Overflow telemetry buffer (> max_buffered_telemetry=10): MUST NOT touch live _buffer!
            for idx in range(15):
                client._enqueue_telemetry(
                    client._turn_buffer,
                    build_turn_record(
                        turn_id=f"turn-{idx}",
                        team_id="team_e2e",
                        owner_canonical_user_id="alice",
                        visibility_scope="person",
                        provider="anthropic",
                        model_id="claude-sonnet-4",
                        input_tokens=100 + idx,
                        output_tokens=50 + idx,
                        latency_ms=200 + idx,
                        outcome="completed",
                    ),
                )
            assert len(client._buffer) == 3  # zero live activity events evicted!
            assert len(client._turn_buffer) == 10

            # Enqueue 6 actions with ~3 KB debug previews (total ~18 KB > 12 KB max_batch_bytes -> split!)
            rules = SensitiveContentRules()
            settings = TelemetryCaptureSettings(
                preview_max_chars=512,
                debug_preview_enabled=True,
                debug_preview_max_chars=4096,
                rules=rules,
            )
            for idx, phase in enumerate(["proposed", "allowed", "started", "completed", "denied", "failed"]):
                client._enqueue_telemetry(
                    client._action_buffer,
                    build_action_record(
                        action_id="step_call_unified" if idx < 4 else f"step_call_{idx}",
                        tool_name="shell",
                        phase=phase,
                        tool_input={"cmd": "echo hi Bearer sk-secret-12345678901234567890 " + "x" * 2800},
                        tool_output="ok " + "y" * 2800 if phase in {"completed", "failed"} else None,
                        team_id="team_e2e",
                        owner_canonical_user_id="alice",
                        visibility_scope="person",
                        task_id="root-1",
                        duration_ms=42 if phase in {"completed", "failed"} else None,
                        capture_settings=settings,
                    ),
                )

            await client.flush_now()
        finally:
            await client.close()

        # Verify all persisted cleanly in SQLite without hitting HTTP 413
        db_path = config.activity_collector_storage_settings.sqlite_path
        conn = sqlite3.connect(db_path)
        try:
            ev_count = conn.execute("SELECT COUNT(*) FROM activity_events").fetchone()[0]
            turn_count = conn.execute("SELECT COUNT(*) FROM telemetry_turns").fetchone()[0]
            action_count = conn.execute("SELECT COUNT(*) FROM telemetry_actions").fetchone()[0]
            unified_phases = [
                row[0]
                for row in conn.execute(
                    "SELECT phase FROM telemetry_actions WHERE action_id = 'step_call_unified' ORDER BY ingest_seq"
                ).fetchall()
            ]
            leaked = conn.execute(
                "SELECT COUNT(*) FROM telemetry_actions WHERE redacted_input_preview LIKE '%sk-secret-%' OR debug_input_preview LIKE '%sk-secret-%'"
            ).fetchone()[0]
        finally:
            conn.close()

        assert ev_count == 3
        assert turn_count == 10
        assert action_count == 6
        assert unified_phases == ["proposed", "allowed", "started", "completed"]
        assert leaked == 0


@pytest.mark.asyncio
async def test_real_otlp_exporter_end_to_end_with_strands_redaction_and_long_conversation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C10 + C79 + A3: Real OTLPSpanExporter (protobuf + gzip + in-memory Bearer) -> real ua-telemetry binary,
    including a 400,000-char 3-cycle long conversation with gen_ai_unredacted_attributes= active."""

    reset_otel_configuration_for_tests()
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.delenv("OTEL_TRACES_EXPORTER", raising=False)
    monkeypatch.delenv("OTEL_TRACES_SAMPLER", raising=False)
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "u-otlp")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "a-otlp")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "aci_real_otlp_token")
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_HEADERS", raising=False)
    monkeypatch.setenv(OTEL_SEMCONV_STABILITY_OPT_IN_ENV, "http")

    config = GatewayInstanceConfig.create(
        instance_name="otlp-e2e",
        instance_root=str(tmp_path / "instance"),
        team_id="team_otlp",
        timezone="UTC",
    )
    config.activity_collector.otlp_ingest_enabled = True

    try:
        async with RunningTelemetryCollector(config) as collector:
            provider = TracerProvider()
            test_logger = logging.getLogger("test.otlp.e2e")
            assert (
                configure_strands_otel(
                    enabled=True,
                    enable_traces=True,
                    enable_metrics=False,
                    otlp_endpoint=None,
                    service_name="ua-otlp-e2e",
                    headers=None,
                    logger=test_logger,
                    activity_collector_base_url=collector.base_url,
                    activity_collector_otlp_ingest_enabled=True,
                    tracer_provider=provider,
                )
                is True
            )
            assert "OTEL_EXPORTER_OTLP_HEADERS" not in os.environ
            assert "http" in os.environ[OTEL_SEMCONV_STABILITY_OPT_IN_ENV]
            assert GEN_AI_REDACT_OPT_IN_ENTRY in os.environ[OTEL_SEMCONV_STABILITY_OPT_IN_ENV]

            from opentelemetry import trace as trace_api
            from strands.telemetry.tracer import Tracer as StrandsTracer

            # 1. Direct parent UA wrapper + child Strands spans with disallowed prompt/message events
            tracer = provider.get_tracer("ua.test")
            with tracer.start_as_current_span(
                "process_llm_interaction",
                attributes={
                    "ua.team_id": "team_otlp",
                    "ua.owner_canonical_user_id": "alice",
                    "ua.visibility_scope": "person",
                    "ua.task_id": "task-otlp-e2e",
                },
            ):
                with tracer.start_as_current_span(
                    "chat claude-sonnet-4",
                    attributes={
                        "gen_ai.system": "anthropic",
                        "gen_ai.request.model": "claude-sonnet-4",
                        "gen_ai.usage.input_tokens": 1234,
                        "gen_ai.usage.output_tokens": 567,
                        "gen_ai.prompt": "SUPER PRIVATE USER PROMPT E2E",
                        "gen_ai.completion": "SUPER PRIVATE MODEL REPLY E2E",
                    },
                ) as child:
                    child.add_event(
                        "gen_ai.user.message",
                        {"content": "SUPER PRIVATE EVENT PROMPT E2E"},
                    )

            # 2. C79: Long conversation (400,000-character message across 3 model cycles) via real StrandsTracer
            prev_provider = trace_api.get_tracer_provider()
            try:
                # Emit StrandsTracer spans using our configured provider
                strands_tracer = StrandsTracer()
                strands_tracer.tracer = provider.get_tracer("strands.telemetry.tracer")
                huge_user_text = "LONG_CONVERSATION_PROMPT_SECRET " + ("x" * 400_000)
                messages: list[dict[str, Any]] = [
                    {"role": "user", "content": [{"text": huge_user_text}]}
                ]
                with tracer.start_as_current_span(
                    "process_llm_interaction",
                    attributes={
                        "ua.team_id": "team_otlp",
                        "ua.owner_canonical_user_id": "alice",
                        "ua.visibility_scope": "person",
                        "ua.task_id": "task-long-conv",
                    },
                ):
                    for cycle_idx in range(3):
                        cycle_span = strands_tracer.start_event_loop_cycle_span(
                            invocation_state={"event_loop_cycle_id": f"cycle-{cycle_idx}"},
                            messages=messages,
                        )
                        with trace_api.use_span(cycle_span, end_on_exit=False):
                            model_span = strands_tracer.start_model_invoke_span(
                                messages=messages,
                                model_id="claude-sonnet-4",
                            )
                            strands_tracer.end_model_invoke_span(
                                model_span,
                                message={
                                    "role": "assistant",
                                    "content": [{"text": f"reply {cycle_idx} " + ("y" * 50_000)}],
                                },
                                usage={
                                    "inputTokens": 100_000 + cycle_idx,
                                    "outputTokens": 500 + cycle_idx,
                                    "totalTokens": 100_500 + 2 * cycle_idx,
                                },
                                metrics={"latencyMs": 320},
                                stop_reason="end_turn",
                            )
                        strands_tracer.end_event_loop_cycle_span(
                            cycle_span,
                            message={"role": "assistant", "content": [{"text": "done"}]},
                        )
            finally:
                _ = prev_provider

            shutdown_strands_otel(timeout_millis=5000)

            # Check health: zero rejected requests (no 413!)
            assert collector.client is not None
            health_resp = await collector.client.get(
                "/api/admin/health",
                headers={"Authorization": "Bearer a-otlp"},
            )
            assert health_resp.status == 200
            health = await health_resp.json()
            assert health["collector"]["rejected_requests"] == 0
            assert health["collector"]["ingested_spans"] >= 8

            # Verify stored spans in SQLite: owner propagated, token counts kept, zero content leaked!
            db_path = config.activity_collector_storage_settings.sqlite_path
            conn = sqlite3.connect(db_path)
            try:
                rows = conn.execute(
                    "SELECT name, visibility_scope, owner_canonical_user_id, attributes_json, events_json FROM telemetry_spans"
                ).fetchall()
            finally:
                conn.close()

            assert len(rows) >= 8
            for name, scope, owner, attrs_json, events_json in rows:
                assert scope == "person", f"span {name} lost propagated person scope"
                assert owner == "alice", f"span {name} lost propagated owner"
                assert "ua.owner_canonical_user_id" not in attrs_json
                assert "ua.visibility_scope" not in attrs_json
                for forbidden in (
                    "SUPER PRIVATE USER PROMPT E2E",
                    "SUPER PRIVATE MODEL REPLY E2E",
                    "SUPER PRIVATE EVENT PROMPT E2E",
                    "LONG_CONVERSATION_PROMPT_SECRET",
                ):
                    assert forbidden not in attrs_json
                    assert forbidden not in events_json

            # Verify long-conversation model span token counts survived intact
            assert any("100000" in attrs_json for _n, _s, _o, attrs_json, _e in rows)
            assert any("1234" in attrs_json for _n, _s, _o, attrs_json, _e in rows)
    finally:
        reset_otel_configuration_for_tests()


def test_llm_turn_executor_emits_turn_telemetry_with_failover_and_redaction() -> None:
    """Verify LLMTurnExecutor._emit_turn_telemetry emits whole-int, redacted turn records with failover info."""

    import time
    from custom_agents.sdk.strands.turn import _TurnState
    from tests.llm_turn_fixtures import turn_executor_for

    emitted_turns: list[dict[str, Any]] = []
    subject = SimpleNamespace(
        id="agent-lead-1",
        name="Lisa",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
        model_provider="anthropic",
        model_id="claude-sonnet-4",
        is_team_lead=True,
        otel_enabled=False,
        otel_enable_traces=False,
        emit_telemetry_turn=emitted_turns.append,
        resolve_telemetry_visibility=lambda **_kw: ("person", "alice"),
    )
    executor = turn_executor_for(subject)
    turn = _TurnState(
        msg_content=SimpleNamespace(task_id="task-7", parent_task_id=None, top_level_task_id="task-7"),
        msg_header=SimpleNamespace(),
        msg_meta=SimpleNamespace(conversation_id="conv-7", gateway_context=None),
    )
    turn.active_task_id = "task-7"
    turn.work_session = None
    turn.invocation_started = time.monotonic() - 0.25
    turn.failover_occurred = True
    turn.failover_from_model = "anthropic/claude-sonnet-4"
    turn.failover_to_model = "openai/gpt-5"
    turn.failover_reason = "529 overload Bearer sk-failover-secret-12345678901234567890"
    turn.result = SimpleNamespace(
        metrics=_FakeMetrics(
            latest_agent_invocation=_FakeInvocation(
                usage={"inputTokens": 450, "outputTokens": 125},
                cycles=[object()],
            ),
            accumulated_metrics={"latencyMs": 250.2},
            tool_metrics={"read_file": _FakeToolMetric(call_count=2)},
        )
    )

    executor._emit_turn_telemetry(turn, outcome="completed")

    assert len(emitted_turns) == 1
    rec = emitted_turns[0]
    assert rec["turn_id"] == turn.telemetry_turn_id
    assert rec["team_id"] == "team_alpha"
    assert rec["owner_canonical_user_id"] == "alice"
    assert rec["visibility_scope"] == "person"
    assert rec["usage_status"] == "observed"
    assert rec["input_tokens"] == 450
    assert rec["output_tokens"] == 125
    assert rec["total_tokens"] == 575
    assert rec["tool_call_count"] == 2
    assert rec["failover_occurred"] is True
    assert rec["failover_from_model"] == "anthropic/claude-sonnet-4"
    assert rec["failover_to_model"] == "openai/gpt-5"
    assert "sk-failover-secret" not in (rec["failover_reason"] or "")
    assert "[REDACTED]" in (rec["failover_reason"] or "")

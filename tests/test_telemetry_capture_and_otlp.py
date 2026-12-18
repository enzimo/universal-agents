"""Phase 2 tests for rich Python telemetry capture hooks, redaction parity, Strands OTLP keys,
separated client buffers, and local OTLP ingest (A3, C25, C84-C91)."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from aiohttp import web
from opentelemetry.sdk.trace import TracerProvider
from strands import Agent, tool
from strands.hooks import BeforeToolCallEvent
from strands.models.model import Model

from custom_agents.activity_callbacks import ActivityPhaseCallbackHandler
from custom_agents.activity_client import (
    ActivityCollectorClient,
    ActivityCollectorClientSettings,
)
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
)
from custom_agents.otel_runtime import (
    GEN_AI_REDACT_OPT_IN_ENTRY,
    OTEL_SEMCONV_STABILITY_OPT_IN_ENV,
    configure_strands_otel,
    ensure_otel_content_redaction_opt_in,
    reset_otel_configuration_for_tests,
    resolve_otlp_trace_export_target,
    sanitize_endpoint_for_log,
    shutdown_strands_otel,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_records import TaskInfo
from custom_agents.telemetry_capture import (
    TelemetryCaptureSettings,
    build_action_record,
    build_telemetry_redaction_rules,
    build_turn_record,
    build_ua_trace_attributes,
    classify_usage_status,
    compute_input_fingerprint,
    derive_action_id,
    extract_strands_turn_usage,
    prepare_preview,
    resolve_telemetry_context,
    resolve_telemetry_visibility,
    snapshot_strands_metrics,
)
from ua_kernel.telemetry_context import TelemetryContext
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
    TaskActivityStage,
    TaskActivityType,
)
from custom_tools.runtime_context import task_work
from runtime_settings.instance_config import GatewayInstanceConfig
from tests.telemetry_support import RunningTelemetryCollector
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


# ---------------------------------------------------------------------------
# C25 / C87: Shared redaction & Strands OTLP attribute classification fixtures
# ---------------------------------------------------------------------------


def test_shared_redaction_fixture_matches_sensitive_content_rules() -> None:
    """C16/C25: Python SensitiveContentRules and Rust redact_sensitive_text stay in sync."""

    fixture = json.loads(
        (FIXTURES_DIR / "telemetry_redaction_cases.json").read_text(encoding="utf-8")
    )
    rules = SensitiveContentRules()

    for case in fixture["must_redact"]:
        scan = rules.scan(case["text"])
        assert scan.blocked, f"SensitiveContentRules did not block case {case['label']!r}"

    for case in fixture["must_keep"]:
        scan = rules.scan(case["text"])
        assert not scan.blocked, (
            f"SensitiveContentRules unexpectedly blocked case {case['label']!r}: {scan.blocked}"
        )


def test_shared_redaction_fixture_redacts_secrets_and_preserves_benign_text() -> None:
    """C87: SensitiveContentRules.redact transforms every must_redact case and leaves must_keep untouched."""

    fixture = json.loads(
        (FIXTURES_DIR / "telemetry_redaction_cases.json").read_text(encoding="utf-8")
    )
    rules = SensitiveContentRules()

    for case in fixture["must_redact"]:
        redacted, changed = rules.redact(case["text"])
        assert changed is True, f"redact() did not report change for {case['label']!r}"
        assert redacted != case["text"], f"redact() returned unchanged text for {case['label']!r}"
        assert case["secret"] not in redacted, (
            f"Secret leaked after redact() for {case['label']!r}: {redacted!r}"
        )

    for case in fixture["must_keep"]:
        redacted, changed = rules.redact(case["text"])
        assert changed is False, f"redact() unexpectedly modified {case['label']!r}: {redacted!r}"
        assert redacted == case["text"]


def test_strands_tracer_keys_are_classified_in_shared_otlp_fixture() -> None:
    """C15/C25: Every attribute emitted by Strands' tracer is explicitly kept or dropped."""

    import strands.telemetry.tracer as strands_tracer

    fixture = json.loads(
        (FIXTURES_DIR / "telemetry_otlp_strands_keys.json").read_text(encoding="utf-8")
    )
    kept = set(fixture["kept"])
    dropped = set(fixture["dropped"])
    assert kept.isdisjoint(dropped), f"Overlapping kept/dropped OTLP keys: {kept & dropped}"

    src = inspect.getsource(strands_tracer)
    discovered = set(
        re.findall(r'"((?:gen_ai|event_loop|agent|tool|strands)\.[a-zA-Z0-9_.-]+)"', src)
    )
    assert discovered, "Expected Strands tracer source to emit OTel attributes"

    unclassified = sorted(discovered - (kept | dropped))
    assert not unclassified, (
        "Strands tracer emits OTel attribute(s) missing from "
        f"tests/fixtures/telemetry_otlp_strands_keys.json: {unclassified}"
    )


# ---------------------------------------------------------------------------
# Helpers for real Strands streaming model & real UA TaskManager fixtures
# ---------------------------------------------------------------------------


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
    agent_invocations: list[Any] = field(default_factory=list)


class _ScriptedStreamingStrandsModel(Model):
    """Real Strands Model subclass that streams partial tool-call JSON chunks and reports latency."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self._script = list(script)
        self.call_index = 0

    def update_config(self, **config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted-telemetry-model"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        raise AssertionError("No structured output expected")
        yield

    async def stream(self, *args: Any, **kwargs: Any):
        step = self._script[self.call_index]
        self.call_index += 1
        yield {"messageStart": {"role": "assistant"}}
        if "tool_calls" in step:
            for tc in step["tool_calls"]:
                yield {
                    "contentBlockStart": {
                        "start": {
                            "toolUse": {
                                "toolUseId": tc["toolUseId"],
                                "name": tc["name"],
                            }
                        }
                    }
                }
                for chunk in tc["input_chunks"]:
                    yield {"contentBlockDelta": {"delta": {"toolUse": {"input": chunk}}}}
                yield {"contentBlockStop": {}}
            stop_reason = "tool_use"
        elif "tool_call" in step:
            tc = step["tool_call"]
            yield {
                "contentBlockStart": {
                    "start": {
                        "toolUse": {
                            "toolUseId": tc["toolUseId"],
                            "name": tc["name"],
                        }
                    }
                }
            }
            for chunk in tc["input_chunks"]:
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": chunk}}}}
            yield {"contentBlockStop": {}}
            stop_reason = "tool_use"
        else:
            for text_chunk in step.get("text_chunks", ["done"]):
                yield {"contentBlockDelta": {"delta": {"text": text_chunk}}}
            yield {"contentBlockStop": {}}
            stop_reason = "end_turn"
        yield {"messageStop": {"stopReason": stop_reason}}
        yield {
            "metadata": {
                "usage": step.get(
                    "usage",
                    {"inputTokens": 100, "outputTokens": 40, "totalTokens": 140},
                ),
                "metrics": {"latencyMs": step.get("latency_ms", 400)},
            }
        }


def _make_real_task_manager_with_subtask(
    tmp_path: Path,
    *,
    owner_person_id: str | None = "usr_alice",
    gateway_context: GatewayContext | None = None,
    requester_type: RequesterType = RequesterType.USER_REQUESTER,
) -> tuple[TaskManager, TaskInfo, TaskInfo]:
    tm = TaskManager(db_path=str(tmp_path / "task_history.db"))
    root_task = Task(
        task_id="root-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Root user request",
    )
    root_header = MessageHeader(msg_id="msg-root", sender="gateway", receiver="lead-1")
    root_meta = MessageMeta(
        requester_type=requester_type,
        conversation_id="conv-77",
        objective_id="obj-9",
        gateway_context=gateway_context,
    )
    root_info = TaskInfo(root_task, root_header, root_meta, owner_person_id=owner_person_id)
    tm.task_state.tasks["root-1"] = root_info

    sub_task = Task(
        task_id="sub-2",
        parent_task_id="root-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Delegated subtask",
    )
    sub_header = MessageHeader(msg_id="msg-sub", sender="lead-1", receiver="worker-1")
    sub_meta = MessageMeta(
        requester_type=requester_type,
        conversation_id="conv-77",
        objective_id="obj-9",
        gateway_context=gateway_context,
    )
    sub_info = TaskInfo(sub_task, sub_header, sub_meta, owner_person_id=owner_person_id)
    tm.task_state.tasks["sub-2"] = sub_info
    tm.task_state.subtask_to_parent_map["sub-2"] = "root-1"
    return tm, root_info, sub_info


# ---------------------------------------------------------------------------
# C86: Real UA objects (MessageMeta, GatewayContext, RequesterType, TaskInfo, active_task_context)
# ---------------------------------------------------------------------------


def test_real_ua_objects_visibility_and_lineage_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C05/C86: Real MessageMeta, GatewayContext, RequesterType, Task, TaskInfo, and active_task_context."""

    import custom_agents.access_runtime as access_runtime

    # Fail closed if verified_person_id is consulted when nobody is verified
    monkeypatch.setattr(access_runtime, "verified_person_id", lambda _a: None)

    # 1. Unverified person request naming canonical_user_id -> ("private_unowned", None), NEVER "team"
    gw_user_claim = GatewayContext(canonical_user_id="usr_bob")
    tm_unverified, _, sub_unverified = _make_real_task_manager_with_subtask(
        tmp_path / "unverified",
        owner_person_id=None,
        gateway_context=gw_user_claim,
        requester_type=RequesterType.AGENT_REQUESTER,
    )
    agent_unverified = SimpleNamespace(
        id="worker-1",
        name="Worker-1",
        team_id="team_real",
        named_agent_type="ResearchAgent",
        task_manager=tm_unverified,
    )
    with task_work("sub-2"):
        assert resolve_telemetry_visibility(agent_unverified) == ("private_unowned", None)

    # 2. Unverified person scheduled run (schedule_run set) -> ("private_unowned", None), NEVER "system"
    fake_schedule_run = SimpleNamespace(context_id="schedule_run_abc", schedule_id="sched-42")
    gw_sched_claim = GatewayContext.model_construct(schedule_run=fake_schedule_run)
    meta_sched = MessageMeta(
        requester_type=RequesterType.TIMER_REQUESTER,
        conversation_id="conv-sched",
        gateway_context=gw_sched_claim,
    )
    assert resolve_telemetry_visibility(
        SimpleNamespace(id="lead-1", team_id="team_real", named_agent_type="TeamArchitect"),
        msg_meta=meta_sched,
    ) == ("private_unowned", None)

    # 3. Unverified RequesterType.USER_REQUESTER even with empty GatewayContext -> ("private_unowned", None)
    meta_user_req = MessageMeta(requester_type=RequesterType.USER_REQUESTER)
    assert resolve_telemetry_visibility(
        SimpleNamespace(id="lead-1", team_id="team_real", named_agent_type="TeamArchitect"),
        msg_meta=meta_user_req,
    ) == ("private_unowned", None)

    # 4. Real verified TaskInfo.owner_person_id -> ("person", "usr_alice") AND complete real lineage!
    tm_verified, _, _ = _make_real_task_manager_with_subtask(
        tmp_path / "verified",
        owner_person_id="usr_alice",
        gateway_context=GatewayContext(canonical_user_id="usr_alice"),
        requester_type=RequesterType.USER_REQUESTER,
    )
    agent_verified = SimpleNamespace(
        id="worker-1",
        name="Worker-1",
        team_id="team_real",
        named_agent_type="ResearchAgent",
        task_manager=tm_verified,
    )
    with task_work("sub-2"):
        ctx = resolve_telemetry_context(agent_verified)
        assert ctx.visibility_scope == "person"
        assert ctx.owner_canonical_user_id == "usr_alice"
        assert ctx.conversation_id == "conv-77"
        assert ctx.parent_task_id == "root-1"
        assert ctx.top_level_task_id == "root-1"
        assert ctx.task_id == "sub-2"
        assert ctx.objective_id == "obj-9"

        attrs = build_ua_trace_attributes(agent_verified, turn_id="turn-real-1")
        assert attrs["ua.visibility_scope"] == "person"
        assert attrs["ua.owner_canonical_user_id"] == "usr_alice"
        assert attrs["ua.top_level_task_id"] == "root-1"
        assert attrs["ua.parent_task_id"] == "root-1"
        assert attrs["ua.objective_id"] == "obj-9"
        assert attrs["ua.task_id"] == "sub-2"
        assert attrs["ua.turn_id"] == "turn-real-1"

    # 5. True system work (InternalImprovementAgent or TIMER_REQUESTER with NO PERSON_GATEWAY_FIELDS) -> "system"
    sys_agent = SimpleNamespace(
        id="imp-1", team_id="team_real", named_agent_type="InternalImprovementAgent"
    )
    assert resolve_telemetry_visibility(sys_agent) == ("system", None)
    assert resolve_telemetry_visibility(
        SimpleNamespace(id="lead-1", team_id="team_real", named_agent_type="TeamArchitect"),
        msg_meta=MessageMeta(requester_type=RequesterType.TIMER_REQUESTER),
    ) == ("system", None)

    # 6. Team-level work with no person claim -> "team"
    team_agent = SimpleNamespace(id="wrk-1", team_id="team_real", named_agent_type="ResearchAgent")
    assert resolve_telemetry_visibility(
        team_agent, msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER)
    ) == ("team", None)


# ---------------------------------------------------------------------------
# C85: Real Strands Agent + streaming tool call + AccessDecisionHook unified correlation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_strands_agent_streaming_tool_call_unifies_proposed_allowed_started_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C06/C85/C86: Real Strands Agent streaming a tool call shares one action_id (tool_call:...)
    and one input_fingerprint across proposed, allowed, started, and completed, with full lineage."""

    import custom_agents.access_runtime as ar
    from custom_agents.access_runtime import AccessDecisionHook

    @tool
    def read_note(path: str) -> str:
        """Read a note by path."""
        return f"contents of {path}"

    tm, _, _ = _make_real_task_manager_with_subtask(
        tmp_path,
        owner_person_id="usr_alice",
        gateway_context=GatewayContext(canonical_user_id="usr_alice"),
        requester_type=RequesterType.USER_REQUESTER,
    )
    captured_actions: list[dict[str, Any]] = []
    captured_activities: list[dict[str, Any]] = []
    verified_calls = 0

    def _counting_verified(_agent: Any) -> str:
        nonlocal verified_calls
        verified_calls += 1
        return "usr_alice"

    monkeypatch.setattr(ar, "verified_person_id", _counting_verified)

    ua_agent = SimpleNamespace(
        id="worker-1",
        name="Worker-1",
        team_id="team_real",
        named_agent_type="ResearchAgent",
        task_manager=tm,
        logger=logging.getLogger("test.telemetry.worker"),
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(),
        emit_telemetry_action=captured_actions.append,
    )
    hook = AccessDecisionHook(ua_agent)
    monkeypatch.setattr(hook, "_record_post_access_outward_begin", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        ar,
        "_decide_call_outcome",
        lambda *_a, **_kw: SimpleNamespace(
            decision=SimpleNamespace(
                allowed=True, tool_id="fn:notes", operation="read", reason="allowed"
            ),
            task_id="sub-2",
            identity_key=None,
            consumed_grant_ids=(),
            refusal_reason_code=None,
        ),
    )

    model = _ScriptedStreamingStrandsModel(
        [
            {
                "tool_call": {
                    "toolUseId": "tu_stream_1",
                    "name": "read_note",
                    # Streamed in partial fragments to prove 'proposed' gets the COMPLETE input!
                    "input_chunks": ['{"path": "', 'notes/report.md"}'],
                },
                "latency_ms": 400,
            },
            {"text_chunks": ["Here is the note."], "latency_ms": 400},
        ]
    )
    cb_handler = ActivityPhaseCallbackHandler(
        emit_activity=lambda **kw: captured_activities.append(kw),
        task_id="sub-2",
    )
    strands_agent = Agent(
        model=model,
        tools=[read_note],
        hooks=[hook],
        callback_handler=cb_handler,
    )

    with task_work("sub-2"):
        await strands_agent.invoke_async("Read my report note")

    assert [a["phase"] for a in captured_actions] == [
        "proposed",
        "allowed",
        "started",
        "completed",
    ]
    # All four phases MUST share the EXACT SAME tool_call:... action_id and input_fingerprint!
    action_ids = {a["action_id"] for a in captured_actions}
    fingerprints = {a["input_fingerprint"] for a in captured_actions}
    assert len(action_ids) == 1
    only_id = next(iter(action_ids))
    assert only_id.startswith("tool_call:")
    assert len(fingerprints) == 1
    assert next(iter(fingerprints)) == compute_input_fingerprint(
        "read_note", {"path": "notes/report.md"}
    )
    # Complete input on 'proposed', NOT partial '{"path": "'!
    assert captured_actions[0]["redacted_input_preview"] == '{"path": "notes/report.md"}'
    # Real lineage and verified owner propagated on EVERY phase from TaskInfo!
    for rec in captured_actions:
        assert rec["visibility_scope"] == "person"
        assert rec["owner_canonical_user_id"] == "usr_alice"
        assert rec["conversation_id"] == "conv-77"
        assert rec["parent_task_id"] == "root-1"
        assert rec["top_level_task_id"] == "root-1"
        assert rec["objective_id"] == "obj-9"
        assert rec["task_id"] == "sub-2"
    # Because TaskInfo.owner_person_id was used directly, verified_person_id was never re-run 3x!
    assert verified_calls == 0
    # ActivityPhaseCallbackHandler still emitted its live TOOL_PHASE activity event cleanly
    assert len(captured_activities) == 1


@pytest.mark.asyncio
async def test_access_hook_emits_proposed_and_failed_for_unknown_tool_and_earlier_hook_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C85: Early returns in AccessDecisionHook (unknown tool, earlier hook cancel) emit correlated proposed+failed."""

    import custom_agents.access_runtime as ar
    from custom_agents.access_runtime import AccessDecisionHook

    tm, _, _ = _make_real_task_manager_with_subtask(
        tmp_path,
        owner_person_id="usr_alice",
        gateway_context=GatewayContext(canonical_user_id="usr_alice"),
    )
    captured: list[dict[str, Any]] = []
    ua_agent = SimpleNamespace(
        id="worker-1",
        name="Worker-1",
        team_id="team_real",
        named_agent_type="ResearchAgent",
        task_manager=tm,
        logger=logging.getLogger("test.telemetry.worker"),
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(),
        emit_telemetry_action=captured.append,
    )
    hook = AccessDecisionHook(ua_agent)

    # 1. Unknown tool called by a real Strands Agent
    model_unknown = _ScriptedStreamingStrandsModel(
        [
            {
                "tool_call": {
                    "toolUseId": "tu_missing_1",
                    "name": "nonexistent_tool",
                    "input_chunks": ['{"x": 1}'],
                },
                "latency_ms": 200,
            },
            {"text_chunks": ["Sorry, missing tool."], "latency_ms": 200},
        ]
    )
    strands_unknown = Agent(model=model_unknown, tools=[], hooks=[hook], callback_handler=None)
    with task_work("sub-2"):
        await strands_unknown.invoke_async("Call missing tool")

    assert [(r["phase"], r["error_kind"]) for r in captured] == [
        ("proposed", None),
        ("failed", "unknown_tool"),
    ]
    assert captured[0]["action_id"] == captured[1]["action_id"]
    assert captured[0]["action_id"].startswith("tool_call:")

    # 2. Tool cancelled by an earlier BeforeToolCallEvent hook
    captured.clear()

    @tool
    def dummy_tool(arg: str) -> str:
        """Dummy tool."""
        return arg

    class _EarlyCancelHook:
        def register_hooks(self, registry: Any, **_: Any) -> None:
            registry.add_callback(BeforeToolCallEvent, self._cancel, order=0)

        def _cancel(self, event: BeforeToolCallEvent) -> None:
            event.cancel_tool = "cancelled by steering policy"

    model_cancel = _ScriptedStreamingStrandsModel(
        [
            {
                "tool_call": {
                    "toolUseId": "tu_cancel_1",
                    "name": "dummy_tool",
                    "input_chunks": ['{"arg": "hello"}'],
                },
                "latency_ms": 200,
            },
            {"text_chunks": ["Cancelled."], "latency_ms": 200},
        ]
    )
    strands_cancel = Agent(
        model=model_cancel,
        tools=[dummy_tool],
        hooks=[_EarlyCancelHook(), hook],
        callback_handler=None,
    )
    with task_work("sub-2"):
        await strands_cancel.invoke_async("Call dummy tool")

    assert [(r["phase"], r["status"], r["error_kind"]) for r in captured] == [
        ("proposed", "proposed", None),
        ("failed", "cancelled", "cancelled_by_hook"),
    ]
    assert captured[0]["action_id"] == captured[1]["action_id"]
    assert "steering policy" in (captured[1]["denial_reason"] or "")

    # 3. C91(3) & C92: Paused call cleanup via per-task ContextVar & FIFO eviction on _action_attempts
    ar._push_active_action_telemetry("stale_paused_key", {"action_id": "stale"}, nested=False)
    monkeypatch.setattr(ar, "call_operation_id", lambda _a, _e: "op_fresh")
    monkeypatch.setattr(
        ar,
        "_decide_call_outcome",
        lambda *_a, **_kw: SimpleNamespace(
            decision=SimpleNamespace(allowed=False, tool_id="fn:x", operation="y", reason="no"),
            task_id="sub-2",
            identity_key=None,
            consumed_grant_ids=(),
            refusal_reason_code="denied",
        ),
    )
    monkeypatch.setattr(ar, "refusal_text", lambda *_a, **_kw: "denied")
    with task_work("sub-2"):
        await hook.before_tool_call(
            SimpleNamespace(
                cancel_tool=False,
                selected_tool=object(),
                tool_use={"toolUseId": "tu_clean", "name": "dummy_tool", "input": {}},
            )
        )
    assert ar._pop_active_action_telemetry("stale_paused_key") is None

    # Fill _action_attempts past 2048 and confirm ONLY oldest is evicted (recent entry stays!)
    hook._action_attempts.clear()
    for idx in range(2050):
        hook._next_action_attempt("t", f"act_{idx}")
    assert len(hook._action_attempts) == 2048
    assert ("t", "act_0") not in hook._action_attempts
    assert ("t", "act_1") not in hook._action_attempts
    assert ("t", "act_2049") in hook._action_attempts
    assert hook._next_action_attempt("t", "act_2049") == 2


@pytest.mark.asyncio
async def test_concurrent_sibling_tool_calls_both_keep_completed_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C92: ConcurrentToolExecutor sibling calls in one step never wipe each other's telemetry state."""

    import custom_agents.access_runtime as ar
    from custom_agents.access_runtime import AccessDecisionHook

    @tool
    async def slow_fetch(url: str) -> str:
        """Slow async fetch tool."""
        await asyncio.sleep(0.15)
        return f"fetched:{url}"

    @tool
    async def fast_check(target: str) -> str:
        """Fast check tool."""
        return f"checked:{target}"

    class _DelayedEarlierHook:
        """Stands in for steering/CallToolHook awaiting before AccessDecisionHook on one sibling only."""

        def register_hooks(self, registry: Any, **_: Any) -> None:
            registry.add_callback(BeforeToolCallEvent, self._delay_fast_check, order=0)

        async def _delay_fast_check(self, event: BeforeToolCallEvent) -> None:
            if event.tool_use.get("name") == "fast_check":
                await asyncio.sleep(0.05)

    tm, _, _ = _make_real_task_manager_with_subtask(
        tmp_path,
        owner_person_id="usr_alice",
        gateway_context=GatewayContext(canonical_user_id="usr_alice"),
        requester_type=RequesterType.USER_REQUESTER,
    )
    captured: list[dict[str, Any]] = []
    ua_agent = SimpleNamespace(
        id="worker-1",
        name="Worker-1",
        team_id="team_real",
        named_agent_type="ResearchAgent",
        task_manager=tm,
        logger=logging.getLogger("test.telemetry.worker"),
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(),
        emit_telemetry_action=captured.append,
    )
    hook = AccessDecisionHook(ua_agent)
    monkeypatch.setattr(hook, "_record_post_access_outward_begin", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        ar,
        "_decide_call_outcome",
        lambda *_a, **_kw: SimpleNamespace(
            decision=SimpleNamespace(
                allowed=True, tool_id="fn:web", operation="fetch", reason="allowed"
            ),
            task_id="sub-2",
            identity_key=None,
            consumed_grant_ids=(),
            refusal_reason_code=None,
        ),
    )

    model = _ScriptedStreamingStrandsModel(
        [
            {
                "tool_calls": [
                    {
                        "toolUseId": "tu_slow",
                        "name": "slow_fetch",
                        "input_chunks": ['{"url": "https://example.com"}'],
                    },
                    {
                        "toolUseId": "tu_fast",
                        "name": "fast_check",
                        "input_chunks": ['{"target": "status"}'],
                    },
                ],
                "latency_ms": 200,
            },
            {"text_chunks": ["Both sibling calls finished."], "latency_ms": 150},
        ]
    )
    strands_agent = Agent(
        model=model,
        tools=[slow_fetch, fast_check],
        hooks=[_DelayedEarlierHook(), hook],
        callback_handler=None,
    )
    with task_work("sub-2"):
        await strands_agent.invoke_async("Run slow_fetch and fast_check together")

    by_tool: dict[str, list[dict[str, Any]]] = {}
    for rec in captured:
        by_tool.setdefault(rec["tool_name"], []).append(rec)

    assert set(by_tool.keys()) == {"slow_fetch", "fast_check"}
    for tool_name in ("slow_fetch", "fast_check"):
        phases = [r["phase"] for r in by_tool[tool_name]]
        assert phases == ["proposed", "allowed", "started", "completed"], (
            f"{tool_name} lost lifecycle phases under concurrency: {phases}"
        )
        ids = {r["action_id"] for r in by_tool[tool_name]}
        assert len(ids) == 1 and next(iter(ids)).startswith("tool_call:")
    assert by_tool["slow_fetch"][0]["action_id"] != by_tool["fast_check"][0]["action_id"]


# ---------------------------------------------------------------------------
# C88 & C84: Per-invocation turn deltas on real Strands Agent + guarded prep + multi-call turns
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_strands_agent_consecutive_turns_do_not_accumulate_latency_or_tool_counts() -> None:
    """C88: Three turns on the SAME real Strands Agent report per-turn latency & tool counts, not cumulative sums."""

    @tool
    def ping_tool(x: str) -> str:
        """Echo ping."""
        return f"pong:{x}"

    model = _ScriptedStreamingStrandsModel(
        [
            # Turn 1: 2 model calls (400 + 400 = 800 ms) + 1 tool call
            {
                "tool_call": {
                    "toolUseId": "tu_t1",
                    "name": "ping_tool",
                    "input_chunks": ['{"x": "1"}'],
                },
                "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
                "latency_ms": 400,
            },
            {
                "text_chunks": ["turn 1 done"],
                "usage": {"inputTokens": 150, "outputTokens": 30, "totalTokens": 180},
                "latency_ms": 400,
            },
            # Turn 2: 1 model call (400 ms) + 0 tool calls
            {
                "text_chunks": ["turn 2 done"],
                "usage": {"inputTokens": 200, "outputTokens": 50, "totalTokens": 250},
                "latency_ms": 400,
            },
            # Turn 3: 2 model calls (400 + 400 = 800 ms) + 1 tool call
            {
                "tool_call": {
                    "toolUseId": "tu_t3",
                    "name": "ping_tool",
                    "input_chunks": ['{"x": "3"}'],
                },
                "usage": {"inputTokens": 250, "outputTokens": 40, "totalTokens": 290},
                "latency_ms": 400,
            },
            {
                "text_chunks": ["turn 3 done"],
                "usage": {"inputTokens": 300, "outputTokens": 60, "totalTokens": 360},
                "latency_ms": 400,
            },
        ]
    )
    agent = Agent(model=model, tools=[ping_tool], callback_handler=None)

    per_turn_usages: list[dict[str, Any]] = []
    for prompt in ("turn 1", "turn 2", "turn 3"):
        snap = snapshot_strands_metrics(agent)
        result = await agent.invoke_async(prompt)
        per_turn_usages.append(extract_strands_turn_usage(result, before=snap))

    assert [u["sdk_latency_ms"] for u in per_turn_usages] == [800, 400, 800]
    assert [u["tool_call_count"] for u in per_turn_usages] == [1, 0, 1]
    assert [u["cycle_count"] for u in per_turn_usages] == [2, 1, 2]
    assert [u["input_tokens"] for u in per_turn_usages] == [250, 200, 550]
    assert [u["output_tokens"] for u in per_turn_usages] == [50, 50, 100]


@pytest.mark.asyncio
async def test_llm_turn_executor_guards_prep_errors_and_emits_one_record_per_invocation_with_first_token_ms(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C84 & C88: Prep errors never fail a turn; each invoke_with_tool_stop emits its own record + first_token_ms."""

    from custom_agents.context_engine import AssembledContext
    from custom_agents.sdk.strands.turn import _TurnState
    from custom_tools.tool_stop import ToolStop
    from tests.llm_turn_fixtures import turn_executor_for

    emitted_turns: list[dict[str, Any]] = []
    call_num = 0
    guidance_queue = ["Please double-check the final answer."]

    class _FakeStreamingModel:
        def __init__(self) -> None:
            self.messages: list[Any] = []
            self.callback_handler: Any = None
            self.event_loop_metrics = _FakeMetrics()

        async def invoke_async(self, _prompt: Any, **kwargs: Any) -> Any:
            nonlocal call_num
            call_num += 1
            cb = kwargs.get("callback_handler") or self.callback_handler
            if callable(cb):
                await asyncio.sleep(0.01)
                cb(data="hello ")
            inv = _FakeInvocation(
                usage={"inputTokens": 100 * call_num, "outputTokens": 25 * call_num},
                cycles=[object()],
            )
            self.event_loop_metrics.agent_invocations.append(inv)
            self.event_loop_metrics.latest_agent_invocation = inv
            self.event_loop_metrics.accumulated_metrics["latencyMs"] = 300 * call_num
            return SimpleNamespace(
                metrics=self.event_loop_metrics,
                stop_reason="end_turn",
                structured_output=None,
            )

    fake_model = _FakeStreamingModel()

    def _boom_context(**_kw: Any) -> Any:
        raise RuntimeError("simulated telemetry context lookup failure")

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
        debug={},
        context_engine={},
        inner_loop_context={},
        strands_runtime=AgentStrandsRuntimeState(strands_agent=fake_model),
        logger=logging.getLogger("test.turn.c84_c88"),
        emit_telemetry_turn=emitted_turns.append,
        resolve_telemetry_context=_boom_context,
        emit_activity_event=lambda **_kw: None,
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda: None,
        wait_for_steering_hold_before_commit=lambda _tid, **_kw: "clear",
        consume_pending_proactive_guidance_message=lambda _tid: (
            guidance_queue.pop(0) if guidance_queue else ""
        ),
    )
    executor = turn_executor_for(subject)
    # Override late guidance helper cleanly for two invoke_with_tool_stop calls in one turn!
    turn = _TurnState(
        msg_content=Task(
            task_id="task-multi",
            parent_task_id="root-multi",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Do work",
        ),
        msg_header=MessageHeader(msg_id="m1", sender="user", receiver="agent-lead-1"),
        msg_meta=MessageMeta(conversation_id="conv-multi", objective_id="obj-multi"),
    )
    turn.active_task_id = "task-multi"
    turn.work_session = None
    turn.tool_stop = ToolStop(agent_id="agent-lead-1", task_id="task-multi")
    turn.invoke_kwargs = {}
    turn.full_prompt = "Do work"
    turn.prompt_content = turn.msg_content
    turn.context_request = SimpleNamespace(direct_images=None)
    turn.assembly = AssembledContext(
        sections=[],
        prompt="Do work",
        char_count=7,
        estimated_tokens=2,
        source_lengths=[],
    )
    turn.runtime_instruction_parts = []

    with caplog.at_level(logging.WARNING, logger="test.turn.c84_c88"):
        # _prepare_invocation MUST NOT raise even though resolve_telemetry_context blew up!
        ctx, span_attrs = executor._safe_telemetry_prep(turn)
    assert ctx.visibility_scope == "private_unowned"
    assert ctx.owner_canonical_user_id is None
    assert span_attrs == {}
    assert "event=telemetry_turn_prep_error" in caplog.text

    # Now wire healthy context & run _invoke_model with 2 invocations (late guidance reinvoke)!
    turn.telemetry_context = TelemetryContext(
        visibility_scope="person",
        owner_canonical_user_id="usr_alice",
        team_id="team_alpha",
        conversation_id="conv-multi",
        top_level_task_id="root-multi",
        task_id="task-multi",
        parent_task_id="root-multi",
        objective_id="obj-multi",
        agent_id="agent-lead-1",
        agent_name="Lisa",
        named_agent_type="TeamArchitect",
    )
    from custom_agents.sdk.strands.turn import _FirstTokenTracker

    turn.first_token_tracker = _FirstTokenTracker()
    turn.callback_handler = turn.first_token_tracker
    turn.span_attributes = {}

    async def _reinvoke_once(_turn: Any) -> bool:
        if guidance_queue:
            guidance_queue.pop(0)
            _turn.strands_invocation_attempt += 1
            return True
        return False

    executor._reinvoke_for_late_guidance = _reinvoke_once  # type: ignore[method-assign]
    executor._write_strands_prompt_input_debug_dump = lambda **_kw: None  # type: ignore[method-assign]
    await executor._invoke_model(turn)

    # TWO distinct TurnRecords emitted (one per invoke_with_tool_stop call!), non-cumulative latency!
    assert len(emitted_turns) == 2
    assert emitted_turns[0]["turn_id"] != emitted_turns[1]["turn_id"]
    assert [r["input_tokens"] for r in emitted_turns] == [100, 200]
    assert [r["output_tokens"] for r in emitted_turns] == [25, 50]
    assert [r["latency_ms"] for r in emitted_turns] == [300, 300]
    assert all(r["first_token_ms"] is not None and r["first_token_ms"] >= 0 for r in emitted_turns)
    assert all(r["top_level_task_id"] == "root-multi" for r in emitted_turns)
    assert all(r["owner_canonical_user_id"] == "usr_alice" for r in emitted_turns)


# ---------------------------------------------------------------------------
# C89: Bounded preview redaction performance (5 MB text & 3 MB image in ms) + boundary secret
# ---------------------------------------------------------------------------


def test_bounded_preview_redaction_is_fast_on_large_payloads_and_catches_boundary_secrets() -> None:
    """C89: 5 MB text & 3 MB binary image redact in milliseconds; secret straddling 512-char cut never leaks."""

    rules = build_telemetry_redaction_rules(
        {
            "sensitive_content": {
                "blocked_patterns": [{"name": "internal_acct", "pattern": r"ACCT-\d{6}"}]
            }
        }
    )
    settings = TelemetryCaptureSettings(
        preview_max_chars=512,
        debug_preview_enabled=True,
        debug_preview_max_chars=4096,
        rules=rules,
    )

    # 1. Secret straddling the 512-char boundary MUST be completely redacted (zero partial characters!)
    secret = "ghp_1234567890abcdef1234567890abcdef"
    straddling_text = ("A" * 500) + " " + secret + " " + ("Z" * 10_000)
    prep_straddle = prepare_preview(straddling_text, capture_settings=settings)
    assert prep_straddle.redaction_applied is True
    assert prep_straddle.preview is not None
    assert len(prep_straddle.preview) == 512
    assert "ghp_" not in prep_straddle.preview
    assert "1234567890" not in prep_straddle.preview
    assert prep_straddle.debug_preview is not None
    assert "ghp_" not in prep_straddle.debug_preview
    assert "[REDACTED]" in prep_straddle.debug_preview

    # 2. 5 MB text payload with debug_preview_enabled=True must finish in well under 100 ms!
    five_mb_text = "token=ACCT-998877 " + ("x" * (5 * 1024 * 1024))
    t0 = time.perf_counter()
    prep_5mb = prepare_preview(five_mb_text, capture_settings=settings)
    elapsed_5mb_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_5mb_ms < 100.0, f"5 MB preview redaction took {elapsed_5mb_ms:.1f} ms (expected < 100 ms)"
    assert prep_5mb.raw_bytes == len(five_mb_text.encode("utf-8"))
    assert prep_5mb.redaction_applied is True
    assert "ACCT-998877" not in (prep_5mb.preview or "")
    assert "ACCT-998877" not in (prep_5mb.debug_preview or "")

    # 3. 3 MB binary image inside a Strands tool result block describes image compactly in < 50 ms!
    three_mb_png = b"\x89PNG\r\n\x1a\n" + (b"\xab" * (3_000_000 - 8))
    image_result = {
        "status": "success",
        "content": [
            {"text": "Rendered chart"},
            {"image": {"format": "png", "source": {"bytes": three_mb_png}}},
        ],
    }
    t1 = time.perf_counter()
    prep_img = prepare_preview(image_result, capture_settings=settings)
    elapsed_img_ms = (time.perf_counter() - t1) * 1000.0
    assert elapsed_img_ms < 50.0, f"3 MB image preview took {elapsed_img_ms:.1f} ms (expected < 50 ms)"
    assert prep_img.raw_bytes >= 3_000_000
    assert "<image/png, 3,000,000 bytes>" in (prep_img.preview or "")

    # 4. C93(1): 100,000-row structured JSON list (~10.9 MB) runs in milliseconds without walking every node!
    huge_rows = [
        {"id": i, "name": f"row-{i}", "status": "ok", "score": 42, "tag": "alpha"}
        for i in range(100_000)
    ]
    t_json = time.perf_counter()
    prep_rows = prepare_preview({"rows": huge_rows}, capture_settings=settings)
    elapsed_rows_ms = (time.perf_counter() - t_json) * 1000.0
    assert elapsed_rows_ms < 50.0, (
        f"100k-row JSON preview took {elapsed_rows_ms:.1f} ms (expected < 50 ms)"
    )
    assert prep_rows.raw_bytes > 5_000_000
    assert prep_rows.preview is not None and len(prep_rows.preview) == 512

    # 4b. C100(5): 100,000-key mapping avoids O(n log n) sort and runs in < 50 ms!
    huge_map = {f"key_{i}": f"val_{i}" for i in range(100_000)}
    t_map = time.perf_counter()
    prep_map = prepare_preview(huge_map, capture_settings=settings)
    elapsed_map_ms = (time.perf_counter() - t_map) * 1000.0
    assert elapsed_map_ms < 50.0, (
        f"100k-key mapping preview took {elapsed_map_ms:.1f} ms (expected < 50 ms)"
    )
    assert prep_map.raw_bytes > 1_000_000

    # 5. 2 MB input fingerprint hashes quickly in C without giant JSON copy
    two_mb_input = {"path": "big.bin", "content": "c" * (2 * 1024 * 1024)}
    t2 = time.perf_counter()
    fp = compute_input_fingerprint("write_file", two_mb_input)
    elapsed_fp_ms = (time.perf_counter() - t2) * 1000.0
    assert fp.startswith("fp_")
    assert elapsed_fp_ms < 100.0, f"2 MB fingerprint took {elapsed_fp_ms:.1f} ms"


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
    assert (
        classify_usage_status(
            input_tokens=missing_usage["input_tokens"],
            output_tokens=missing_usage["output_tokens"],
            total_tokens=missing_usage["total_tokens"],
        )
        == "missing"
    )
    assert derive_action_id("step-call-42", agent_id="a1", turn_id="t1", call_seq=1) == "step-call-42"
    fb1 = derive_action_id(None, agent_id="a1", turn_id="t1", call_seq=1, raw_tool_use_id="tu-1")
    fb2 = derive_action_id(None, agent_id="a1", turn_id="t1", call_seq=1, raw_tool_use_id="tu-1")
    assert fb1 == fb2 and fb1.startswith("act_")


# ---------------------------------------------------------------------------
# C90: External operator OTLP endpoint keeps operator settings & sanitizes logged URLs
# ---------------------------------------------------------------------------


def test_otel_external_operator_endpoint_preserves_settings_and_sanitizes_logged_url(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C90: External operator endpoints keep redaction/compression/batch settings untouched and never log URL credentials."""

    reset_otel_configuration_for_tests()
    monkeypatch.delenv(OTEL_SEMCONV_STABILITY_OPT_IN_ENV, raising=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", "none")
    monkeypatch.setenv("OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "512")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "aci_local_never_sent_externally")

    assert (
        sanitize_endpoint_for_log(
            "https://user:pw-in-url@otel.operator.example:8443/v1/traces?api_key=SECRETKEY123"
        )
        == "https://otel.operator.example:8443"
    )

    try:
        provider = TracerProvider()
        test_logger = logging.getLogger("test.otel_runtime.external")
        with caplog.at_level(logging.INFO, logger=test_logger.name):
            configured = configure_strands_otel(
                enabled=True,
                enable_traces=True,
                enable_metrics=False,
                otlp_endpoint="https://user:pw-in-url@otel.operator.example/v1/traces?api_key=SECRETKEY123",
                service_name="ua-ext-test",
                headers={"X-Custom": "1"},
                logger=test_logger,
                activity_collector_base_url="http://127.0.0.1:8787",
                tracer_provider=provider,
            )
        assert configured is True
        # 1. Operator's OTEL_SEMCONV_STABILITY_OPT_IN MUST NOT be modified!
        assert OTEL_SEMCONV_STABILITY_OPT_IN_ENV not in os.environ
        # 2. Exporter kept operator's compression=none (NOT forced to gzip) and collector token is absent!
        processors = getattr(provider._active_span_processor, "_span_processors", ())
        assert len(processors) == 1
        exporter = processors[0].span_exporter
        assert str(getattr(exporter._compression, "value", exporter._compression)).lower() == "none"
        client_obj = getattr(exporter, "_client", None)
        exporter_headers = {
            k.lower(): v
            for k, v in (
                getattr(client_obj, "_headers", None)
                or getattr(exporter, "_headers", None)
                or {}
            ).items()
        }
        assert "authorization" not in exporter_headers
        assert exporter_headers.get("x-custom") == "1"
        assert getattr(client_obj, "_timeout", None) == 10.0
        assert processors[0]._batch_processor._max_export_batch_size == 512
        # 3. Logs contain scheme://host only and NEVER the password, username, query key, or local token!
        assert "destination=https://otel.operator.example" in caplog.text
        for secret in ("pw-in-url", "SECRETKEY123", "user:", "aci_local_never_sent_externally"):
            assert secret not in caplog.text
    finally:
        reset_otel_configuration_for_tests()


def test_otel_target_decision_point_token_isolation_and_semconv_merge(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C10 amended + C79: Single decision point, in-memory token only on local collector, semconv append."""

    reset_otel_configuration_for_tests()
    try:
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

        ext_target = resolve_otlp_trace_export_target(
            otlp_endpoint="https://otel.external.example/v1/traces",
            headers={"X-Custom": "1"},
            activity_collector_base_url="http://127.0.0.1:8787",
            env={"ACTIVITY_COLLECTOR_INGEST_TOKEN": "aci_local_secret_token"},
        )
        assert ext_target.routed_to_local_collector is False
        assert "Authorization" not in ext_target.headers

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
        assert "Authorization" not in env_target.headers

        no_tok_target = resolve_otlp_trace_export_target(
            otlp_endpoint=None,
            headers=None,
            activity_collector_base_url="http://127.0.0.1:8787",
            env={},
        )
        assert no_tok_target.routed_to_local_collector is False
        assert no_tok_target.warning_reason and "ACTIVITY_COLLECTOR_INGEST_TOKEN" in no_tok_target.warning_reason

        sample_env = {OTEL_SEMCONV_STABILITY_OPT_IN_ENV: "http,database/dup"}
        merged = ensure_otel_content_redaction_opt_in(sample_env)
        assert "http" in merged and "database/dup" in merged
        assert GEN_AI_REDACT_OPT_IN_ENTRY in merged
        assert ensure_otel_content_redaction_opt_in(sample_env) == merged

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


# ---------------------------------------------------------------------------
# C12 & C91: Separated buffers, independent flush tasks, flush-on-close, end-to-end ingest
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_activity_client_flushes_on_close_and_keeps_activity_flush_independent_of_slow_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C91(1, 2): close() drains buffered turns before shutdown; slow telemetry never delays live activity."""

    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "tok-c91")
    activity_received = asyncio.Event()
    telemetry_release = asyncio.Event()
    received_turns: list[dict[str, Any]] = []
    received_activities: list[dict[str, Any]] = []

    async def _handle_activity(request: web.Request) -> web.Response:
        body = await request.json()
        received_activities.extend(body.get("events", []))
        activity_received.set()
        return web.json_response({"accepted": len(body.get("events", []))}, status=202)

    async def _handle_turns(request: web.Request) -> web.Response:
        await telemetry_release.wait()
        body = await request.json()
        received_turns.extend(body.get("turns", []))
        return web.json_response({"accepted": len(body.get("turns", [])), "rejected": []}, status=202)

    app = web.Application()
    app.router.add_post("/api/activity/batch", _handle_activity)
    app.router.add_post("/api/telemetry/turns/batch", _handle_turns)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    try:
        client = ActivityCollectorClient(
            ActivityCollectorClientSettings(
                base_url=f"http://127.0.0.1:{port}",
                batch_max_events=1,
                flush_interval_seconds=60.0,
                request_timeout_seconds=3.0,
            ),
            logger=logging.getLogger("test.activity_client.c91"),
        )
        await client.start()

        # 1. Start a stalled telemetry flush FIRST, then enqueue a live activity event:
        #    live activity MUST arrive immediately without waiting for telemetry_release!
        client._enqueue_telemetry(
            client._turn_buffer,
            build_turn_record(turn_id="turn-slow-1", team_id="team_c91", outcome="completed"),
        )
        await asyncio.sleep(0.02)
        client._enqueue_event(
            TaskActivityEvent(
                activity_event_id="evt-fast-1",
                created_at=datetime.now(timezone.utc).isoformat(),
                sequence=1,
                team_id="team_c91",
                top_level_task_id="root-1",
                task_id="root-1",
                activity_type=TaskActivityType.TOOL_PHASE,
                stage=TaskActivityStage.RUNNING,
                summary="Fast live event",
            )
        )
        await asyncio.wait_for(activity_received.wait(), timeout=1.0)
        assert len(received_activities) == 1
        assert len(received_turns) == 0  # telemetry is STILL blocked!

        # Release telemetry and enqueue one final turn right before close() (no explicit flush_now!)
        telemetry_release.set()
        client._enqueue_telemetry(
            client._turn_buffer,
            build_turn_record(turn_id="turn-on-close", team_id="team_c91", outcome="completed"),
        )
        await client.close()

        assert {t["turn_id"] for t in received_turns} == {"turn-slow-1", "turn-on-close"}

        # C93(3): Cancelling close() itself re-raises CancelledError while still closing _session!
        telemetry_release.clear()
        client2 = ActivityCollectorClient(
            ActivityCollectorClientSettings(
                base_url=f"http://127.0.0.1:{port}",
                batch_max_events=25,
                flush_interval_seconds=60.0,
                close_flush_timeout_seconds=5.0,
            ),
            logger=logging.getLogger("test.activity_client.c93_cancel"),
        )
        await client2.start()
        client2._enqueue_telemetry(
            client2._turn_buffer,
            build_turn_record(turn_id="turn-cancel-close", team_id="team_c91", outcome="completed"),
        )
        close_task = asyncio.create_task(client2.close())
        await asyncio.sleep(0.05)
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close_task
        assert client2._session is None
        telemetry_release.set()
    finally:
        await runner.cleanup()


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
                max_batch_bytes=12_000,
                flush_interval_seconds=60.0,
            ),
            logger=logging.getLogger("test.activity_client.e2e"),
        )
        await client.start()
        try:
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
            assert len(client._buffer) == 3
            assert len(client._turn_buffer) == 10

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

            shutdown_strands_otel(timeout_millis=5000)

            assert collector.client is not None
            health_resp = await collector.client.get(
                "/api/admin/health",
                headers={"Authorization": "Bearer a-otlp"},
            )
            assert health_resp.status == 200
            health = await health_resp.json()
            assert health["collector"]["rejected_requests"] == 0
            assert health["collector"]["ingested_spans"] >= 8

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

            assert any("100000" in attrs_json for _n, _s, _o, attrs_json, _e in rows)
            assert any("1234" in attrs_json for _n, _s, _o, attrs_json, _e in rows)
    finally:
        reset_otel_configuration_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_helper",
    [
        "compute_input_fingerprint",
        "get_agent_capture_settings",
        "resolve_telemetry_context",
        "prepare_preview",
    ],
)
async def test_access_hook_telemetry_prep_fault_never_blocks_allowed_or_refused_calls(
    failing_helper: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C122: A fault in any telemetry capture prep helper logs a warning and never blocks tool decisions."""
    from unittest.mock import patch

    import custom_agents.access_runtime as access_runtime
    import custom_agents.telemetry_capture as telemetry_capture
    from custom_agents.access_runtime import AccessDecisionHook, refusal_text
    from custom_messages.contracts.access_v2 import AccessLevel
    from custom_tools.runtime_context import active_tool_call, drop_active_tool_calls

    fake_agent = SimpleNamespace(
        agent_id="worker-guard-1",
        id="worker-guard-1",
        name="Worker",
        named_agent_type="ResearchAgent",
        team_id="team_guard",
        task_manager=None,
        turn_execution=AgentTurnExecutionState(),
        protocol1=AgentProtocol1Collaborators(),
        _activity_client=None,
    )
    hook = AccessDecisionHook(fake_agent)
    registered = object()

    allowed_decision = SimpleNamespace(
        allowed=True,
        tool_id="fn:communication",
        operation="notify_user",
        level=AccessLevel.WRITE,
        reason=None,
        next_step=None,
        grant_ids=(),
    )
    refused_decision = SimpleNamespace(
        allowed=False,
        tool_id="fn:publishing",
        operation="publish_single_page_site",
        level=AccessLevel.WRITE,
        reason="No grant for fn:publishing",
        next_step=None,
        grant_ids=(),
    )
    expected_refusal = refusal_text(refused_decision, reason_code="no_grant")

    def _boom(*_args, **_kwargs):
        raise RuntimeError(f"injected fault in {failing_helper}")

    monkeypatch.setattr(telemetry_capture, failing_helper, _boom)

    # 1. Allowed call (with resolved_task_id exercising the post-decision context check at line 3340)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        with patch.object(
            access_runtime,
            "_decide_call_outcome",
            return_value=SimpleNamespace(
                decision=allowed_decision,
                task_id="task_resolved_allow",
                identity_key="id_key_allow",
                consumed_grant_ids=(),
                refusal_reason_code=None,
            ),
        ):
            ev_allow = SimpleNamespace(
                tool_use={"name": "notify_user", "toolUseId": "tu_allow", "input": {"message": "hi"}},
                cancel_tool=False,
                selected_tool=registered,
            )
            drop_active_tool_calls()
            await hook.before_tool_call(ev_allow)
            assert ev_allow.cancel_tool is False
            frame = active_tool_call()
            assert frame is not None
            assert frame.function_name == "notify_user"
            assert frame.task_id == "task_resolved_allow"
            drop_active_tool_calls()
    assert any("event=access_hook_telemetry_prep_failed" in rec.message for rec in caplog.records)

    # 2. Refused call (with resolved_task_id exercising the post-decision context check at line 3340)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        with patch.object(
            access_runtime,
            "_decide_call_outcome",
            return_value=SimpleNamespace(
                decision=refused_decision,
                task_id="task_resolved_deny",
                identity_key=None,
                consumed_grant_ids=(),
                refusal_reason_code="no_grant",
            ),
        ):
            ev_deny = SimpleNamespace(
                tool_use={
                    "name": "publish_single_page_site",
                    "toolUseId": "tu_deny",
                    "input": {"title": "x"},
                },
                cancel_tool=False,
                selected_tool=registered,
            )
            drop_active_tool_calls()
            await hook.before_tool_call(ev_deny)
            assert ev_deny.cancel_tool == expected_refusal
            drop_active_tool_calls()
    assert any("event=access_hook_telemetry_prep_failed" in rec.message for rec in caplog.records)


def test_f2_resolve_telemetry_visibility_fails_closed_on_lookup_or_identity_errors(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F2: Exceptions in active_task_context, get_task_info, or verified_person_id fail closed to private_unowned."""
    import custom_agents.access_runtime as access_runtime
    import custom_tools.runtime_context as runtime_context
    from custom_agents.telemetry_capture import resolve_telemetry_visibility

    # 1. active_task_context raises -> private_unowned (never team)
    agent = SimpleNamespace(team_id="team_f2", task_manager=None)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.telemetry_capture"):
        monkeypatch.setattr(
            runtime_context,
            "active_task_context",
            lambda _a: (_ for _ in ()).throw(RuntimeError("ctx boom")),
        )
        assert resolve_telemetry_visibility(agent) == ("private_unowned", None)
    assert any("event=telemetry_visibility_lookup_failed" in r.message for r in caplog.records)

    # 2. task_manager.get_task_info raises -> private_unowned (never team)
    monkeypatch.setattr(runtime_context, "active_task_context", lambda _a: ("task_1", None))
    tm_boom = SimpleNamespace(
        get_task_info=lambda _tid: (_ for _ in ()).throw(RuntimeError("tm boom"))
    )
    agent_tm = SimpleNamespace(team_id="team_f2", task_manager=tm_boom)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.telemetry_capture"):
        assert resolve_telemetry_visibility(agent_tm, task_id="task_1") == (
            "private_unowned",
            None,
        )
    assert any("stage=get_task_info" in r.message for r in caplog.records)

    # 3. verified_person_id raises -> private_unowned (never team)
    agent_no_info = SimpleNamespace(team_id="team_f2", task_manager=None)
    monkeypatch.setattr(
        access_runtime,
        "verified_person_id",
        lambda _a: (_ for _ in ()).throw(RuntimeError("id boom")),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="custom_agents.telemetry_capture"):
        assert resolve_telemetry_visibility(agent_no_info) == ("private_unowned", None)
    assert any("stage=verified_person_id" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_f7_failover_requeue_emits_telemetry_uses_selection_reason_and_does_not_double_count() -> None:
    """F7: Requeue failovers emit telemetry with selection_reason, and post-failover clears state."""
    from unittest.mock import AsyncMock

    from custom_agents.model_failover_runtime import (
        ModelCandidate,
        ModelFailoverOutcome,
        ProviderFailoverRequeued,
    )
    from custom_agents.sdk.strands.turn import LLMTurnExecutor, _TurnState
    from custom_agents.telemetry_capture import TelemetryCaptureSettings
    from ua_kernel.telemetry_context import TelemetryContext
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta

    emitted: list[dict] = []
    from_cand = ModelCandidate(provider="anthropic", model_id="claude-sonnet-4")
    to_cand = ModelCandidate(provider="openai", model_id="gpt-5")
    requeue_outcome = ModelFailoverOutcome(
        from_candidate=from_cand,
        to_candidate=to_cand,
        notice="Switched to backup model",
        retry_inline=False,
        requeue_required=True,
        selection_reason="provider_failover_rate_limit",
    )

    effects = SimpleNamespace(
        handle_provider_failure=AsyncMock(return_value=requeue_outcome),
        requeue_task_after_failover=AsyncMock(return_value=True),
        reset_llm_conversation=lambda: None,
        refresh_skills_plugins=lambda: None,
        telemetry_capture_settings=TelemetryCaptureSettings(),
        emit_telemetry_turn=lambda rec: emitted.append(dict(rec)),
    )
    settings = SimpleNamespace(
        id="agent-f7",
        name="Worker",
        team_id="team_f7",
        named_agent_type="ResearchAgent",
        model_provider="anthropic",
        model_id="claude-sonnet-4",
    )
    executor = LLMTurnExecutor.__new__(LLMTurnExecutor)
    executor.effects = effects
    executor.read_settings = lambda: settings
    executor.logger = logging.getLogger("test.f7")
    executor._notify_user_of_model_failover = AsyncMock()
    executor._take_optional_strands_snapshot = lambda: None

    turn = _TurnState(SimpleNamespace(), MessageHeader(from_agent_id="a", to_routing_path="b"), MessageMeta())
    turn.invocation_started = 0.0
    turn.telemetry_context = TelemetryContext(
        visibility_scope="team",
        owner_canonical_user_id=None,
        team_id="team_f7",
        conversation_id=None,
        top_level_task_id="t1",
        task_id="t1",
        parent_task_id=None,
        objective_id=None,
        agent_id="agent-f7",
        agent_name="Worker",
        named_agent_type="ResearchAgent",
    )
    # C125: Simulate _invoke_model deferring the failed call's telemetry payload before calling
    # _recover_invocation -> _recover_after_provider_failure -> finally flush.
    turn.pending_failed_call_telemetry = {
        "turn_id": turn.telemetry_turn_id,
        "outcome": "failed",
        "error_kind": "RuntimeError",
        "metrics_source": None,
        "metrics_before": None,
        "elapsed_ms": 123,
        "first_token_ms": None,
        "tool_seq_delta": 0,
        "provider": "anthropic",
        "model_id": "claude-sonnet-4",
    }

    with pytest.raises(ProviderFailoverRequeued):
        try:
            await executor._recover_after_provider_failure(
                error=RuntimeError("429 rate limited"),
                task_id="t1",
                tool_calls_started=True,
                msg_content=turn.msg_content,
                msg_header=turn.msg_header,
                msg_meta=turn.msg_meta,
                tool_call_limit_handler=None,
                turn_state=turn,
            )
        finally:
            executor._flush_pending_failed_call_telemetry(turn)

    # C125: Exactly ONE failed row for the failed model call (no phantom second row),
    # keeping its real turn_id and elapsed_ms while carrying failover_*.
    assert len(emitted) == 1
    assert emitted[0]["turn_id"] == turn.telemetry_turn_id
    assert emitted[0]["latency_ms"] == 123
    assert emitted[0]["failover_occurred"] is True
    assert emitted[0]["failover_reason"] == "provider_failover_rate_limit"
    assert emitted[0]["failover_from_model"] == from_cand.key
    assert emitted[0]["failover_to_model"] == to_cand.key
    assert emitted[0]["outcome"] == "failed"

    # A subsequent turn emission on the same _TurnState must NOT double-count failover!
    executor._emit_turn_telemetry(
        turn,
        turn_id="turn_second_reinvocation",
        metrics_source=None,
        metrics_before=None,
        elapsed_ms=50.0,
        first_token_ms=None,
        tool_seq_delta=0,
        outcome="completed",
        error_kind=None,
    )
    assert len(emitted) == 2
    assert emitted[1]["failover_occurred"] is False
    assert emitted[1]["failover_reason"] is None

    # C125: Inline retry flushes the failed pre-failover call without failover_*, then the
    # retried call records failover_occurred=True exactly once.
    emitted.clear()
    inline_outcome = ModelFailoverOutcome(
        from_candidate=from_cand,
        to_candidate=to_cand,
        notice="Switched inline",
        retry_inline=True,
        requeue_required=False,
        selection_reason="provider_failover_timeout",
    )
    effects.handle_provider_failure = AsyncMock(return_value=inline_outcome)
    turn.pending_failed_call_telemetry = {
        "turn_id": "turn_pre_inline",
        "outcome": "failed",
        "error_kind": "TimeoutError",
        "metrics_source": None,
        "metrics_before": None,
        "elapsed_ms": 200,
        "first_token_ms": None,
        "tool_seq_delta": 0,
        "provider": "anthropic",
        "model_id": "claude-sonnet-4",
    }
    try:
        should_retry = await executor._recover_after_provider_failure(
            error=TimeoutError("timed out"),
            task_id="t1",
            tool_calls_started=False,
            msg_content=turn.msg_content,
            msg_header=turn.msg_header,
            msg_meta=turn.msg_meta,
            tool_call_limit_handler=None,
            turn_state=turn,
        )
    finally:
        executor._flush_pending_failed_call_telemetry(turn)
    assert should_retry is True
    assert len(emitted) == 1
    assert emitted[0]["turn_id"] == "turn_pre_inline"
    assert emitted[0]["failover_occurred"] is False
    assert turn.failover_occurred is True
    executor._emit_turn_telemetry(
        turn,
        turn_id="turn_post_inline",
        metrics_source=None,
        metrics_before=None,
        elapsed_ms=80,
        first_token_ms=None,
        tool_seq_delta=0,
        outcome="completed",
        error_kind=None,
    )
    assert len(emitted) == 2
    assert emitted[1]["turn_id"] == "turn_post_inline"
    assert emitted[1]["failover_occurred"] is True
    assert emitted[1]["failover_reason"] == "provider_failover_timeout"
    assert turn.failover_occurred is False


@pytest.mark.asyncio
async def test_f13_f14_activity_client_emit_before_close_and_non_retryable_4xx_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F13 & F14: emit/emit_turn/emit_action before close() flush cleanly; permanent 4xx & oversized records drop cleanly."""
    from contextlib import asynccontextmanager

    from custom_agents.activity_client import (
        ActivityCollectorClient,
        ActivityCollectorClientSettings,
    )
    from custom_messages.contracts.activity_v1 import TaskActivityEvent
    from custom_messages.enums import TaskActivityStage, TaskActivityType

    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "tok-f13")

    # F13: immediate emit/emit_turn/emit_action + await close() on the same loop turn
    posted: list[tuple[str, dict]] = []

    class _FakeResp:
        def __init__(self, status: int, body: dict | None = None) -> None:
            self.status = status
            self._body = body or {"accepted": 1}

        async def json(self) -> dict:
            return self._body

    class _FakeSession:
        def __init__(self, status_fn) -> None:
            self._status_fn = status_fn

        @asynccontextmanager
        async def post(self, url: str, *, json: dict, headers: dict):
            posted.append((url, json))
            yield _FakeResp(self._status_fn(url, json))

        async def close(self) -> None:
            pass

    client = ActivityCollectorClient(
        ActivityCollectorClientSettings(
            base_url="http://127.0.0.1:9999",
            flush_interval_seconds=60.0,
            drop_when_unavailable=False,
        ),
        logger=logging.getLogger("test.f13"),
    )
    await client.start()
    assert client._session is not None
    await client._session.close()
    client._session = _FakeSession(lambda _u, _j: 202)  # type: ignore[assignment]

    ev = TaskActivityEvent(
        activity_event_id="ev_f13",
        created_at="2026-04-22T12:00:00+00:00",
        sequence=1,
        team_id="team_f13",
        activity_type=TaskActivityType.COMPLETED,
        stage=TaskActivityStage.COMPLETED,
        summary="done",
        user_visible=True,
    )
    client.emit(ev)
    client.emit_turn({"turn_id": "turn_f13", "created_at": "2026-04-22T12:00:00+00:00"})
    client.emit_action({"action_id": "act_f13", "tool_name": "calc", "phase": "completed"})
    await client.close()

    urls = [u for u, _ in posted]
    assert any(u.endswith("/api/activity/batch") for u in urls)
    assert any(u.endswith("/api/telemetry/turns/batch") for u in urls)
    assert any(u.endswith("/api/telemetry/actions/batch") for u in urls)

    # F14: permanent 400 drops (does not wedge queue), retryable 503 re-queues, oversized record drops.
    posted.clear()
    statuses = iter([400, 202, 503])
    client2 = ActivityCollectorClient(
        ActivityCollectorClientSettings(
            base_url="http://127.0.0.1:9999",
            flush_interval_seconds=60.0,
            drop_when_unavailable=False,
            max_batch_bytes=4096,
            batch_max_events=1,
        ),
        logger=logging.getLogger("test.f14"),
    )
    await client2.start()
    assert client2._session is not None
    await client2._session.close()
    client2._session = _FakeSession(lambda _u, _j: next(statuses))  # type: ignore[assignment]

    client2.emit_turn({"turn_id": "bad_400"})
    client2.emit_turn({"turn_id": "oversized", "blob": "X" * 10_000})
    client2.emit_turn({"turn_id": "good_202"})
    client2.emit_turn({"turn_id": "retry_503"})

    await client2._flush_telemetry_once()  # bad_400 -> 400 -> dropped!
    assert len(client2._turn_buffer) == 3
    await client2._flush_telemetry_once()  # oversized dropped inside pop; good_202 -> 202!
    assert len(client2._turn_buffer) == 1
    assert client2._turn_buffer[0]["turn_id"] == "retry_503"
    await client2._flush_telemetry_once()  # retry_503 -> 503 -> re-queued!
    assert len(client2._turn_buffer) == 1
    assert client2._turn_buffer[0]["turn_id"] == "retry_503"
    client2._turn_buffer.clear()
    await client2.close()

    # C129(1): Activity batch with 1 invalid event + 1 valid event gets 400 on batch, then
    # isolates individually via /api/activity/events so the valid live-progress event is saved.
    posted.clear()

    def _activity_status(url: str, body: dict) -> int:
        if url.endswith("/api/activity/batch"):
            return 400
        if body.get("activity_event_id") == "ev_bad":
            return 400
        return 202

    client3 = ActivityCollectorClient(
        ActivityCollectorClientSettings(
            base_url="http://127.0.0.1:9999",
            flush_interval_seconds=60.0,
            drop_when_unavailable=False,
            batch_max_events=10,
        ),
        logger=logging.getLogger("test.c129"),
    )
    await client3.start()
    assert client3._session is not None
    await client3._session.close()
    client3._session = _FakeSession(_activity_status)  # type: ignore[assignment]
    client3.emit(
        TaskActivityEvent(
            activity_event_id="ev_bad",
            created_at="2026-04-22T12:00:00+00:00",
            sequence=1,
            team_id="team_c129",
            activity_type=TaskActivityType.COMPLETED,
            stage=TaskActivityStage.COMPLETED,
            summary="bad",
            user_visible=True,
        )
    )
    client3.emit(
        TaskActivityEvent(
            activity_event_id="ev_good",
            created_at="2026-04-22T12:00:01+00:00",
            sequence=2,
            team_id="team_c129",
            activity_type=TaskActivityType.COMPLETED,
            stage=TaskActivityStage.COMPLETED,
            summary="good",
            user_visible=True,
        )
    )
    await client3.close()
    single_posts = [
        body.get("activity_event_id")
        for url, body in posted
        if url.endswith("/api/activity/events")
    ]
    assert single_posts == ["ev_bad", "ev_good"]
    assert client3._dropped_events == 1

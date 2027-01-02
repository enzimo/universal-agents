from __future__ import annotations

import asyncio
import copy
import importlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands import Agent, tool
from strands.models.anthropic import AnthropicModel
from strands.models.bedrock import BedrockModel
from strands.models.litellm import LiteLLMModel
from strands.models.model import CacheConfig, Model

from custom_agents import context_cache_diagnostics as diag
from custom_agents.context_cache_diagnostics import (
    PROMPT_CACHE_CHECKS_STATE_KEY,
    PROMPT_CACHE_TURN_CONTEXT_KEY,
    ContextManifest,
    PrefixDivergenceTracker,
    build_context_manifest,
    compute_cache_cost_telemetry,
    digest_messages_memoized,
    effective_dynamic_trailing_blocks,
    log_context_manifest,
    register_prompt_cache_middleware,
    summarize_prompt_cache_checks,
)
from custom_agents.context_engine.base import (
    ContextAssemblyRequest,
    ContextSection,
)
from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
from custom_agents.context_engine.plugins import ContextLifecycleRecorderPlugin
from custom_agents.prompt_caching import (
    PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY,
    clear_rejected_extended_ttl_routes,
)
from custom_agents.telemetry_capture import extract_strands_turn_usage
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType


def _sample_request(problem_statement: str = "Explain the deployment checklist.") -> ContextAssemblyRequest:
    task = Task(
        task_id="task-diag-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement=problem_statement,
    )
    header = MessageHeader(
        from_routing_path="/team/alpha/user/person_secret_99",
        to_routing_path="/team/alpha/agent/lead",
    )
    meta = MessageMeta(
        msg_correlation_id="corr-1",
        conversation_id="conv-1",
        requester_type=RequesterType.USER_REQUESTER,
    )
    return ContextAssemblyRequest(
        incoming_content=task,
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        execution_task_id="task-diag-1",
        incoming_message_json=json.dumps({"task_id": "task-diag-1"}),
    )


class _DummyTaskManager:
    def render_earlier_turn_work_markdown(self, task_id):
        del task_id
        return ""

    def render_execution_digest_markdown(self, task_id):
        del task_id
        return "Execution digest summary."

    def summarize_task_history_markdown(self, task_id, include_execution_digest=False):
        del task_id, include_execution_digest
        return "Task history summary."

    def render_task_query_history_markdown(self, task_id, latest_only=False):
        del task_id, latest_only
        return ""

    def get_task_info(self, task_id):
        del task_id
        return None


class _DummyHistoryProjector:
    def project(self, **_kwargs):
        msg_u = {"role": "user", "content": [{"text": "Earlier user turn."}]}
        msg_a = {"role": "assistant", "content": [{"text": "Earlier assistant turn."}]}
        return SimpleNamespace(
            messages=[msg_u, msg_a],
            omitted_turn_count=3,
            omitted_notice="",
            unfinished_notice="",
            estimated_tokens=20,
            render_transcript_preview=lambda: "Earlier user turn.\nEarlier assistant turn.",
        )


class _ApproxCountingModel:
    async def count_tokens(
        self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None
    ):
        del tool_specs, system_prompt, system_prompt_content
        return max(1, len(json.dumps(messages, ensure_ascii=False, default=str)) // 4)


def test_context_manifest_built_out_of_band_and_logged_without_private_content(tmp_path, caplog):
    recorder_path = tmp_path / "lifecycle.jsonl"
    plugin = ContextLifecycleRecorderPlugin(
        output_path=str(recorder_path),
        diagnostics_dir=tmp_path,
    )
    engine = DefaultContextEngine(
        agent_id="lead-1",
        system_prompt="You are a concise team lead.",
        logger=logging.getLogger("test_context_cache_diagnostics"),
        model=_ApproxCountingModel(),
        task_manager=_DummyTaskManager(),
        conversation_store=SimpleNamespace(
            get_latest_context_epoch=lambda _cid: {"context_epoch_id": "epoch-7"}
        ),
        conversation_compactor=None,
        adapters=ContextEngineAdapters(
            build_team_routing_prompt_context=lambda: "Route coding tasks to engineer.",
            build_person_role_context=lambda _meta: "Role: administrator.",
            build_request_time_context=lambda _meta: "Current time: 2026-12-19T17:00:00Z",
            build_request_conversation_context=lambda _meta, _text: "",
            verified_person_of=lambda _meta: None,
        ),
        plugins=[plugin],
    )
    engine.history_projector = _DummyHistoryProjector()

    secret_user_text = "PRIVATE_USER_SECRET_TOKEN_XYZ_42"
    req = _sample_request(problem_statement=f"Please review {secret_user_text}")
    assembly = engine.assemble(req)

    assert isinstance(assembly.manifest, ContextManifest)
    manifest = assembly.manifest
    assert manifest.assembly_token == assembly.assembly_token
    assert manifest.context_epoch_id == "epoch-7"
    assert manifest.omitted_count == 3
    assert manifest.included_count == len(assembly.sections)
    assert manifest.degraded_count == 0
    assert manifest.offloaded_count == 0
    assert manifest.layer_tokens["agent_static"] > 0
    assert manifest.layer_tokens["stable_context"] > 0
    assert manifest.layer_tokens["history"] > 0
    assert manifest.layer_tokens["dynamic_tail"] > 0
    assert manifest.stable_block_tokens > 0
    assert manifest.dynamic_block_tokens > 0

    # Manifest must stay strictly out-of-band (never embedded in cached prompts).
    for prompt_text in (assembly.prompt, assembly.stable_prompt, assembly.dynamic_prompt):
        assert "context_manifest" not in prompt_text
        assert manifest.assembly_token not in prompt_text
        assert "stable_context" not in prompt_text

    # Lifecycle recorder plugin captures manifest summary counts cleanly.
    recorded = [json.loads(line) for line in recorder_path.read_text(encoding="utf-8").splitlines()]
    assemble_entry = next(item for item in recorded if item["event"] == "assemble")
    assert assemble_entry["manifest"]["omitted_count"] == 3
    assert assemble_entry["manifest"]["included_count"] == manifest.included_count

    # post_invocation updates offloaded_count and emits event=context_manifest without private content.
    with caplog.at_level(logging.INFO):
        engine.post_invocation(
            req,
            assembly,
            invocation_state={
                "request_state": {
                    "tool_result_budget_events": [
                        {"offload_kind": "ingestion_hygiene", "filter": "html_document"},
                        {"offload_kind": "per_call_limit", "reason": "per_call_limit_exceeded"},
                    ]
                }
            },
        )
    assert assembly.manifest.offloaded_count == 2
    manifest_logs = [rec.getMessage() for rec in caplog.records if "event=context_manifest" in rec.getMessage()]
    assert len(manifest_logs) == 1
    assert "offloaded_count=2" in manifest_logs[0]
    assert "omitted_count=3" in manifest_logs[0]
    assert secret_user_text not in manifest_logs[0]
    assert "person_secret_99" not in manifest_logs[0]


def test_prefix_divergence_tracker_classifies_all_five_states_and_block_index():
    tracker = PrefixDivergenceTracker(max_scopes=2)
    base_state: dict[str, Any] = {}

    snap1 = diag._build_prefix_snapshot(
        provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort="low",
        tool_specs=[{"name": "alpha"}],
        system_prompt="System A",
        messages=[{"role": "user", "content": [{"text": "stable"}, {"text": "turn 1"}]}],
        invocation_state=base_state,
    )
    r1 = tracker.record_and_compare("scope_a", snap1)
    assert r1.first_call is True
    assert r1.diverged_at == "none"

    # Appending assistant + toolResult keeps prefix intact -> diverged_at=none
    snap2 = diag._build_prefix_snapshot(
        provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort="low",
        tool_specs=[{"name": "alpha"}],
        system_prompt="System A",
        messages=[
            {"role": "user", "content": [{"text": "stable"}, {"text": "turn 1"}]},
            {"role": "assistant", "content": [{"text": "calling tool"}]},
        ],
        invocation_state=base_state,
    )
    r2 = tracker.record_and_compare("scope_a", snap2)
    assert r2.first_call is False
    assert r2.diverged_at == "none"
    assert r2.matched_message_prefix_count == 1

    # Turn 2: same stable block 0, different dynamic block 1 -> diverged_at=messages, msg=0, block=1
    turn2_state: dict[str, Any] = {}
    snap3 = diag._build_prefix_snapshot(
        provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort="low",
        tool_specs=[{"name": "alpha"}],
        system_prompt="System A",
        messages=[{"role": "user", "content": [{"text": "stable"}, {"text": "turn 2"}]}],
        invocation_state=turn2_state,
    )
    r3 = tracker.record_and_compare("scope_a", snap3)
    assert r3.diverged_at == "messages"
    assert r3.diverged_message_index == 0
    assert r3.diverged_block_index == 1

    # System prompt change -> diverged_at=system
    snap4 = diag._build_prefix_snapshot(
        provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort="low",
        tool_specs=[{"name": "alpha"}],
        system_prompt="System B",
        messages=[{"role": "user", "content": [{"text": "stable"}, {"text": "turn 2"}]}],
        invocation_state={},
    )
    assert tracker.record_and_compare("scope_a", snap4).diverged_at == "system"

    # Tool spec change -> diverged_at=tools
    snap5 = diag._build_prefix_snapshot(
        provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort="low",
        tool_specs=[{"name": "alpha"}, {"name": "beta"}],
        system_prompt="System B",
        messages=[{"role": "user", "content": [{"text": "stable"}, {"text": "turn 2"}]}],
        invocation_state={},
    )
    assert tracker.record_and_compare("scope_a", snap5).diverged_at == "tools"

    # Model change -> diverged_at=model
    snap6 = diag._build_prefix_snapshot(
        provider="anthropic",
        model_id="claude-opus-4-5",
        litellm_api_mode="chat_completions",
        reasoning_effort="low",
        tool_specs=[{"name": "alpha"}, {"name": "beta"}],
        system_prompt="System B",
        messages=[{"role": "user", "content": [{"text": "stable"}, {"text": "turn 2"}]}],
        invocation_state={},
    )
    assert tracker.record_and_compare("scope_a", snap6).diverged_at == "model"

    # Bounded LRU eviction keeps max_scopes entries
    tracker.record_and_compare("scope_b", snap6)
    tracker.record_and_compare("scope_c", snap6)
    assert tracker.record_and_compare("scope_a", snap6).first_call is True


def test_digest_messages_memoized_hashes_only_new_or_mutated_messages(monkeypatch):
    hash_calls = 0
    real_hash = diag.sha256_canonical_json

    def counting_hash(value: Any) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return real_hash(value)

    monkeypatch.setattr(diag, "sha256_canonical_json", counting_hash)

    m0 = {"role": "user", "content": [{"text": "stable prefix " * 50}, {"text": "dynamic prompt"}]}
    m1 = {"role": "assistant", "content": [{"text": "calling tool"}]}
    m2 = {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "status": "success", "content": [{"text": "ok"}]}}]}
    m3 = {"role": "assistant", "content": [{"text": "step 2"}]}
    m4 = {"role": "user", "content": [{"toolResult": {"toolUseId": "t2", "status": "success", "content": [{"text": "done"}]}}]}

    # Call 1: 1 message (2 blocks + 1 message envelope = 3 hashes)
    d1, _, memo = digest_messages_memoized(copy.deepcopy([m0]), None)
    assert hash_calls == 3

    # Call 2: deepcopy of [m0, m1, m2] reuses m0 with zero hashes, only hashes m1 and m2
    hash_calls = 0
    d2, _, memo = digest_messages_memoized(copy.deepcopy([m0, m1, m2]), memo)
    assert d2[0] == d1[0]
    assert hash_calls == 4  # 2 messages * (1 block + 1 envelope)

    # Call 3: deepcopy of [m0..m4] reuses m0, m1, m2, only hashes m3 and m4
    hash_calls = 0
    d3, _, memo = digest_messages_memoized(copy.deepcopy([m0, m1, m2, m3, m4]), memo)
    assert d3[:3] == d2
    assert hash_calls == 4

    # Mutation of m1 invalidates only m1 (not m0, m2, m3, m4)
    hash_calls = 0
    m1_changed = {"role": "assistant", "content": [{"text": "mutated assistant text"}]}
    d4, _, _ = digest_messages_memoized(copy.deepcopy([m0, m1_changed, m2, m3, m4]), memo)
    assert d4[0] == d3[0]
    assert d4[1] != d3[1]
    assert d4[2:] == d3[2:]
    assert hash_calls == 2


class _CapturingMultiToolModel(Model):
    """Records cloned model configs and dynamic_trailing_blocks across a 2-call tool turn."""

    def __init__(
        self,
        *,
        model_id: str = "claude-sonnet-4-5-20250929",
        reject_1h_once: bool = False,
        emit_tool_call: bool = True,
    ) -> None:
        self.config: dict[str, Any] = {"model_id": model_id}
        self._reject_state = [reject_1h_once]
        self._emit_tool_call = emit_tool_call
        self.rejected_ttls: list[str] = []
        self.observed_calls: list[dict[str, Any]] = []

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):  # pragma: no cover
        raise NotImplementedError
        yield {}

    async def stream(
        self,
        messages,
        tool_specs=None,
        system_prompt=None,
        *,
        tool_choice=None,
        system_prompt_content=None,
        invocation_state=None,
        dynamic_trailing_blocks: int = 0,
        **kwargs,
    ):
        del tool_choice, system_prompt_content, invocation_state, kwargs
        cache_cfg = self.config.get("cache_config")
        if self._reject_state[0] and cache_cfg is not None and cache_cfg.ttl == "1h":
            self._reject_state[0] = False
            self.rejected_ttls.append(cache_cfg.ttl)
            exc = RuntimeError("ValidationException: cache_control.ttl '1h' is not supported")
            exc.status_code = 400  # type: ignore[attr-defined]
            raise exc

        self.observed_calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tool_specs": copy.deepcopy(tool_specs),
                "system_prompt": system_prompt,
                "cache_config": cache_cfg,
                "dynamic_trailing_blocks": dynamic_trailing_blocks,
            }
        )
        call_index = len(self.observed_calls)
        yield {"messageStart": {"role": "assistant"}}
        if self._emit_tool_call and call_index == 1:
            yield {"contentBlockStart": {"start": {"toolUse": {"name": "ping_tool", "toolUseId": "ping_1"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            yield {"metadata": {"usage": {"inputTokens": 200, "outputTokens": 20, "totalTokens": 220}, "metrics": {"latencyMs": 5}}}
            return
        yield {"contentBlockDelta": {"delta": {"text": "All done."}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}
        yield {"metadata": {"usage": {"inputTokens": 50, "outputTokens": 15, "totalTokens": 300, "cacheReadInputTokens": 235}, "metrics": {"latencyMs": 4}}}


def test_middleware_applies_trailing_blocks_only_on_prompt_message_and_keeps_base_model_clean(caplog):
    clear_rejected_extended_ttl_routes()

    @tool
    def ping_tool() -> str:
        """Return pong."""
        return "pong"

    base_model = _CapturingMultiToolModel()
    host = SimpleNamespace(
        id="lead-1",
        team_id="team-alpha",
        named_agent_type="TeamLead",
        is_team_lead=True,
        model_provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True, "strategy": "auto", "ttl": "auto", "upkeep_reasoning_effort": "low"},
    )
    tracker = PrefixDivergenceTracker()
    strands_agent = Agent(
        model=base_model,
        tools=[ping_tool],
        system_prompt="Lead system prompt.",
        sort_tools=True,
        callback_handler=None,
    )
    assert register_prompt_cache_middleware(
        strands_agent,
        agent=host,
        tracker=tracker,
        scope_secret=b"unit-test-scope-secret-32-bytes!",
    )

    stable_block = "Stable team context and pinned memory."
    dynamic_block = "Dynamic turn tail and PRIVATE_USER_PROMPT_999."
    invocation_state = {
        PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY: 1,
        PROMPT_CACHE_TURN_CONTEXT_KEY: {
            "team_id": "team-alpha",
            "named_agent_type": "TeamLead",
            "is_team_lead": True,
            "verified_person_id": "person_raw_secret_42",
            "is_scheduled": False,
            "is_background_upkeep": False,
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250929",
            "litellm_api_mode": "chat_completions",
            "stable_prompt": stable_block,
        },
        "request_state": {},
    }

    with caplog.at_level(logging.INFO):
        strands_agent(
            [{"text": stable_block}, {"text": dynamic_block}],
            invocation_state=invocation_state,
        )

    assert len(base_model.observed_calls) == 2
    # Base model config was never mutated by per-call cloning.
    assert "cache_config" not in base_model.config

    # Call 1: initial two-block prompt gets dynamic_trailing_blocks=1 and 1h TTL.
    call1 = base_model.observed_calls[0]
    assert call1["dynamic_trailing_blocks"] == 1
    assert call1["cache_config"] == CacheConfig(strategy="auto", ttl="1h")

    # Call 2: toolResult user message gets dynamic_trailing_blocks=0 so cache point stays at end.
    call2 = base_model.observed_calls[1]
    assert call2["dynamic_trailing_blocks"] == 0
    assert call2["cache_config"] == CacheConfig(strategy="auto", ttl="1h")

    checks = invocation_state["request_state"][PROMPT_CACHE_CHECKS_STATE_KEY]
    assert [c["diverged_at"] for c in checks] == ["none", "none"]
    assert checks[0]["first_call"] is True
    assert checks[1]["first_call"] is False
    assert checks[0]["dynamic_trailing_blocks"] == 1
    assert checks[1]["dynamic_trailing_blocks"] == 0

    summary = summarize_prompt_cache_checks(invocation_state)
    assert summary["model_calls"] == 2
    assert summary["diverged_at"] == ["none", "none"]
    assert summary["stable_boundary_applied"] is True
    assert summary["cache_ttl"] == "1h"

    prefix_logs = [rec.getMessage() for rec in caplog.records if "event=prompt_cache_prefix_check" in rec.getMessage()]
    assert len(prefix_logs) == 2
    for msg in prefix_logs:
        assert "PRIVATE_USER_PROMPT_999" not in msg
        assert "person_raw_secret_42" not in msg
        assert "Stable team context" not in msg


def test_two_call_cache_point_placement_across_bedrock_anthropic_and_litellm():
    """Verify call 1 places cache point after stable block and call 2 places it after toolResult."""

    stable_block = "Stable team context and domain-grouped memory."
    dynamic_block = "Conversation history and current user request."
    call1_messages = [{"role": "user", "content": [{"text": stable_block}, {"text": dynamic_block}]}]
    call2_messages = [
        *call1_messages,
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "status": "success", "content": [{"text": "found"}]}}]},
    ]
    trail1 = effective_dynamic_trailing_blocks(
        call1_messages, configured_trailing_blocks=1, stable_prompt=stable_block
    )
    trail2 = effective_dynamic_trailing_blocks(
        call2_messages, configured_trailing_blocks=1, stable_prompt=stable_block
    )
    assert trail1 == 1
    assert trail2 == 0

    # Bedrock format_request
    bedrock = BedrockModel(
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        region_name="us-east-1",
        cache_config=CacheConfig(strategy="auto", ttl="5m"),
    )
    b1 = bedrock.format_request(call1_messages, system_prompt="sys", dynamic_trailing_blocks=trail1)
    b1_content = b1["messages"][0]["content"]
    assert b1_content[0] == {"text": stable_block}
    assert "cachePoint" in b1_content[1]
    assert b1_content[2] == {"text": dynamic_block}

    b2 = bedrock.format_request(call2_messages, system_prompt="sys", dynamic_trailing_blocks=trail2)
    b2_last = b2["messages"][-1]["content"]
    assert "toolResult" in b2_last[0]
    assert "cachePoint" in b2_last[-1]

    # Anthropic format_request
    anthropic = AnthropicModel(
        model_id="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        client_args={"api_key": "test-key"},
        cache_config=CacheConfig(strategy="auto", ttl="5m"),
    )
    a1 = anthropic.format_request(call1_messages, system_prompt="sys", dynamic_trailing_blocks=trail1)
    a1_content = a1["messages"][0]["content"]
    assert a1_content[0]["text"] == stable_block
    assert "cache_control" in a1_content[0]
    assert "cache_control" not in a1_content[1]

    a2 = anthropic.format_request(call2_messages, system_prompt="sys", dynamic_trailing_blocks=trail2)
    a2_last = a2["messages"][-1]["content"]
    assert a2_last[-1]["type"] == "tool_result"
    assert "cache_control" in a2_last[-1]

    # LiteLLM Claude route format_request
    litellm_model = LiteLLMModel(
        model_id="anthropic/claude-sonnet-4-5-20250929",
        cache_config=CacheConfig(strategy="auto", ttl="5m"),
    )
    l1 = litellm_model.format_request(call1_messages, system_prompt="sys", dynamic_trailing_blocks=trail1)
    l1_content = l1["messages"][-1]["content"]
    assert l1_content[0]["text"] == stable_block
    assert "cache_control" in l1_content[0]
    assert "cache_control" not in l1_content[1]

    l2 = litellm_model.format_request(call2_messages, system_prompt="sys", dynamic_trailing_blocks=trail2)
    l2_last = l2["messages"][-1]
    assert l2_last["role"] == "tool"
    assert "cache_control" in l2_last or (
        isinstance(l2_last.get("content"), list)
        and any("cache_control" in block for block in l2_last["content"] if isinstance(block, dict))
    )


def test_middleware_ttl_fallback_and_concurrent_lane_isolation(caplog):
    clear_rejected_extended_ttl_routes()

    # 1. TTL fallback retries once with 5m and remembers route
    model = _CapturingMultiToolModel(
        model_id="claude-ttl-test-model",
        reject_1h_once=True,
        emit_tool_call=False,
    )
    host = SimpleNamespace(
        id="lead-ttl",
        team_id="team-alpha",
        named_agent_type="TeamLead",
        is_team_lead=True,
        model_provider="bedrock",
        model_id="claude-ttl-test-model",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True, "strategy": "auto", "ttl": "auto", "upkeep_reasoning_effort": "low"},
    )
    strands_agent = Agent(model=model, system_prompt="sys", callback_handler=None)
    register_prompt_cache_middleware(strands_agent, agent=host, scope_secret=b"0" * 32)

    with caplog.at_level(logging.WARNING):
        strands_agent("Hello")
    assert model.rejected_ttls == ["1h"]
    assert model.observed_calls[0]["cache_config"] == CacheConfig(strategy="auto", ttl="5m")
    assert any("event=prompt_cache_ttl_rejected" in rec.getMessage() for rec in caplog.records)
    clear_rejected_extended_ttl_routes()

    # 2. Concurrent lanes sharing one base model get independent CacheConfig values
    shared_model = _CapturingMultiToolModel(
        model_id="claude-sonnet-4-5-20250929",
        emit_tool_call=False,
    )
    lane_a = Agent(model=shared_model, system_prompt="sys", callback_handler=None)
    lane_b = Agent(model=shared_model, system_prompt="sys", callback_handler=None)
    register_prompt_cache_middleware(lane_a, agent=host, scope_secret=b"1" * 32)
    register_prompt_cache_middleware(lane_b, agent=host, scope_secret=b"1" * 32)

    state_a = {
        PROMPT_CACHE_TURN_CONTEXT_KEY: {
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250929",
            "verified_person_id": "alice",
            "is_team_lead": True,
            "is_scheduled": False,
        }
    }
    state_b = {
        PROMPT_CACHE_TURN_CONTEXT_KEY: {
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250929",
            "verified_person_id": "bob",
            "is_team_lead": True,
            "is_scheduled": True,
        }
    }

    async def _run_both():
        await asyncio.gather(
            lane_a.invoke_async("from alice", invocation_state=state_a),
            lane_b.invoke_async("from bob", invocation_state=state_b),
        )

    asyncio.run(_run_both())
    observed_ttls = sorted(call["cache_config"].ttl for call in shared_model.observed_calls)
    assert observed_ttls == ["1h", "5m"]
    assert "cache_config" not in shared_model.config


def test_compute_cache_cost_telemetry_handles_reads_writes_unknown_and_stable_boundary():
    price_table = {
        "claude-sonnet-4-5-20250929": {
            "input_cost_per_token": 3e-06,
            "output_cost_per_token": 1.5e-05,
            "cache_read_input_token_cost": 3e-07,
            "cache_creation_input_token_cost": 3.75e-06,
            "cache_creation_input_token_cost_above_1hr": 6e-06,
        },
        "gpt-4o": {
            "input_cost_per_token": 2.5e-06,
            "output_cost_per_token": 1e-05,
            "cache_read_input_token_cost": 1.25e-06,
        },
    }

    # 1. Cache reads and writes (Anthropic): input(1200) = uncached(100) + read(900) + write(200)
    excl = compute_cache_cost_telemetry(
        provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        input_tokens=1200,
        output_tokens=50,
        cache_read_tokens=900,
        cache_write_tokens=200,
        cache_ttl="5m",
        stable_block_tokens=1000,
        dynamic_block_tokens=2000,
        model_calls=2,
        stable_boundary_applied=True,
        model_cost_map=price_table,
    )
    assert excl["uncached_input_tokens"] == 100
    assert excl["effective_input_tokens"] == 1200
    assert excl["cache_hit_ratio"] == 0.75
    assert excl["cached_cost_usd"] < excl["uncached_equivalent_cost_usd"]
    assert excl["estimated_cache_savings_usd"] == pytest.approx(
        excl["uncached_equivalent_cost_usd"] - excl["cached_cost_usd"], abs=1e-8
    )
    # Multi-call 5m stable boundary delta: +0.9 * 2000 - 1.15 * 1000 = +650 tokens
    assert excl["stable_boundary"]["estimated_net_delta_vs_end_of_message_tokens"] == 650.0
    assert excl["stable_boundary"]["estimated_net_delta_vs_end_of_message_usd"] == pytest.approx(
        650.0 * 3e-06, abs=1e-8
    )

    # 2. Single-call 1h TTL stable boundary savings: -1.9 * 1000 - 1.0 * 500 = -2400 tokens
    single_1h = compute_cache_cost_telemetry(
        provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        input_tokens=1100,
        output_tokens=50,
        cache_read_tokens=1000,
        cache_write_tokens=0,
        cache_ttl="1h",
        stable_block_tokens=1000,
        dynamic_block_tokens=500,
        model_calls=1,
        stable_boundary_applied=True,
        model_cost_map=price_table,
    )
    assert single_1h["stable_boundary"]["estimated_net_delta_vs_end_of_message_tokens"] == -2400.0

    # 3. Cache reads only (OpenAI/LiteLLM)
    incl = compute_cache_cost_telemetry(
        provider="openai",
        model_id="gpt-4o",
        input_tokens=1000,
        output_tokens=50,
        cache_read_tokens=800,
        cache_write_tokens=0,
        model_cost_map=price_table,
    )
    assert incl["uncached_input_tokens"] == 200
    assert incl["effective_input_tokens"] == 1000
    assert incl["cache_hit_ratio"] == 0.8
    assert incl["estimated_cache_savings_usd"] == pytest.approx(800 * (2.5e-06 - 1.25e-06), abs=1e-8)

    # 4. Unknown model pricing degrades gracefully to None USD fields with valid ratios
    unknown = compute_cache_cost_telemetry(
        provider="custom",
        model_id="my-private-model-v99",
        input_tokens=500,
        output_tokens=100,
        cache_read_tokens=250,
        cache_write_tokens=0,
        model_cost_map=price_table,
    )
    assert unknown["effective_input_tokens"] == 500
    assert unknown["cache_hit_ratio"] == 0.5
    assert unknown["cached_cost_usd"] is None
    assert unknown["uncached_equivalent_cost_usd"] is None
    assert unknown["estimated_cache_savings_usd"] is None

    # 5. Cache reads the provider did not report are unknown, not a miss; a reported zero is a miss.
    for cache_read, ratio, savings in ((None, None, None), (0, 0.0, 0.0)):
        result = compute_cache_cost_telemetry(
            provider="openai",
            model_id="gpt-4o",
            input_tokens=1000,
            output_tokens=50,
            cache_read_tokens=cache_read,
            cache_write_tokens=None,
            model_cost_map=price_table,
        )
        assert result["cache_hit_ratio"] == ratio
        assert result["estimated_cache_savings_usd"] == savings
        assert result["uncached_equivalent_cost_usd"] == pytest.approx(0.003)


def _anthropic_usage(cache_read: int, cache_write: int) -> dict[str, Any]:
    from strands.models.anthropic import _format_usage

    return dict(
        _format_usage(
            {
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_write,
            }
        )
    )


def _chunk_usage(module: str, model_class: str, method: str, data: dict[str, Any]) -> dict[str, Any]:
    """Usage as Strands' own provider model converts it."""
    model = object.__new__(getattr(importlib.import_module(module), model_class))
    chunk = getattr(model, method)({"chunk_type": "metadata", "data": SimpleNamespace(**data)})
    return dict(chunk["metadata"]["usage"])


def _openai_usage(cached: int | None, *, total: int = 1050) -> dict[str, Any]:
    details = None if cached is None else SimpleNamespace(cached_tokens=cached)
    data = {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": total, "prompt_tokens_details": details}
    return _chunk_usage("strands.models.litellm", "LiteLLMModel", "format_chunk", data)


def _responses_usage(cached: int) -> dict[str, Any]:
    data = {
        "input_tokens": 1000,
        "output_tokens": 50,
        "total_tokens": 1050,
        "input_tokens_details": SimpleNamespace(cached_tokens=cached),
    }
    return _chunk_usage("strands.models.openai_responses", "OpenAIResponsesModel", "_format_chunk", data)


def _gemini_usage(cached: int) -> dict[str, Any]:
    data = {
        "prompt_token_count": 1000,
        "tool_use_prompt_token_count": 0,
        "candidates_token_count": 50,
        "thoughts_token_count": 0,
        "total_token_count": 1050,
        "cached_content_token_count": cached,
    }
    return _chunk_usage("strands.models.gemini", "GeminiModel", "_format_chunk", data)


@pytest.mark.parametrize(
    ("provider", "make_usage", "input_tokens", "cache_read", "ratio"),
    [
        ("anthropic", lambda: _anthropic_usage(900, 0), 1000, 900, 0.9),
        ("anthropic", lambda: _anthropic_usage(900, 200), 1200, 900, 0.75),
        ("Anthropic", lambda: _anthropic_usage(0, 200), 300, 0, 0.0),
        ("anthropic", lambda: _anthropic_usage(0, 0), 100, 0, 0.0),
        # Bedrock passes the Converse API's usage through.
        (
            "bedrock",
            lambda: {
                "inputTokens": 100,
                "outputTokens": 50,
                "totalTokens": 1050,
                "cacheReadInputTokens": 900,
                "cacheWriteInputTokens": 0,
            },
            1000,
            900,
            0.9,
        ),
        ("gemini", lambda: _gemini_usage(900), 1000, 900, 0.9),
        ("gemini", lambda: _gemini_usage(0), 1000, 0, 0.0),
        ("openai", lambda: _responses_usage(900), 1000, 900, 0.9),
        ("openai-codex", lambda: _responses_usage(0), 1000, 0, 0.0),
        ("litellm", lambda: _openai_usage(900), 1000, 900, 0.9),
        ("litellm", lambda: _openai_usage(None), 1000, None, None),
        # Totals that also hold separately reported reasoning, or are missing, say nothing about caching.
        ("litellm", lambda: _openai_usage(900, total=1250), 1000, 900, 0.9),
        ("litellm", lambda: _openai_usage(900, total=0), 1000, 900, 0.9),
    ],
)
def test_recorded_usage_has_one_meaning_for_every_provider(provider, make_usage, input_tokens, cache_read, ratio):
    metrics = SimpleNamespace(accumulated_usage=make_usage(), accumulated_metrics={}, cycle_count=1, tool_metrics={})
    usage = extract_strands_turn_usage(SimpleNamespace(metrics=metrics), provider=provider)
    assert usage["input_tokens"] == input_tokens
    assert usage["cache_read_tokens"] == cache_read
    cost = compute_cache_cost_telemetry(
        provider=provider,
        model_id="any",
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        cache_read_tokens=usage["cache_read_tokens"],
        cache_write_tokens=usage["cache_write_tokens"],
    )
    assert cost["cache_hit_ratio"] == ratio


def test_gemini_behind_litellm_counts_a_missing_cache_read_as_a_miss():
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    reported = {"promptTokenCount": 1000, "candidatesTokenCount": 50, "totalTokenCount": 1050}
    chunk = object.__new__(LiteLLMModel).format_chunk(
        {"chunk_type": "metadata", "data": VertexGeminiConfig._calculate_usage({"usageMetadata": reported})}
    )
    strands_usage = chunk["metadata"]["usage"]
    assert "cacheReadInputTokens" not in strands_usage
    metrics = SimpleNamespace(accumulated_usage=strands_usage, accumulated_metrics={}, cycle_count=1, tool_metrics={})
    usage = extract_strands_turn_usage(
        SimpleNamespace(metrics=metrics), provider="litellm", model_id="gemini/gemini-2.5-pro"
    )
    assert usage["cache_read_tokens"] == 0


def test_cache_reads_stay_unknown_without_usage():
    usage = extract_strands_turn_usage(None, provider="anthropic")
    assert usage["input_tokens"] is None
    assert usage["cache_read_tokens"] is None


def test_build_context_manifest_and_log_with_degraded_sections(caplog):
    sections = [
        ContextSection(name="system_prompt", text="sys", priority=0, estimated_tokens=100, volatility="stable"),
        ContextSection(name="workspace_user_context", text="ws", priority=20, estimated_tokens=200, volatility="stable"),
        ContextSection(name="conversation_history", text="hist", priority=50, estimated_tokens=300, volatility="stable"),
        ContextSection(name="current_request", text="req", priority=110, estimated_tokens=150, volatility="turn"),
    ]
    manifest = build_context_manifest(
        assembly_token="tok123",
        context_epoch_id="ep-1",
        recovery_attempt=1,
        sections=sections,
        estimated_total_tokens=750,
        max_context_tokens=128000,
        soft_limit_tokens=90000,
        hard_limit_tokens=120000,
        stable_block_tokens=200,
        dynamic_block_tokens=450,
        omitted_count=2,
        degraded_sections=["team_view_context"],
        offloaded_count=1,
    )
    assert manifest.layer_tokens == {
        "agent_static": 100,
        "stable_context": 200,
        "history": 300,
        "dynamic_tail": 150,
    }
    assert manifest.degraded_count == 1
    assert manifest.degraded_sections == ("team_view_context",)
    with caplog.at_level(logging.INFO):
        log_context_manifest(manifest, agent_id="agent-x")
    assert any("event=context_manifest" in rec.getMessage() and "degraded_count=1" in rec.getMessage() for rec in caplog.records)


def test_turn_telemetry_attaches_cache_cost_and_manifest_metadata_without_private_content(caplog):
    from custom_agents.sdk.strands.turn import LLMTurnExecutor
    from custom_agents.telemetry_capture import TelemetryCaptureSettings
    from ua_kernel.telemetry_context import TelemetryContext

    emitted: list[dict[str, Any]] = []
    executor = object.__new__(LLMTurnExecutor)
    executor.logger = logging.getLogger("test_turn_telemetry_cache")
    settings = SimpleNamespace(
        id="lead-1",
        name="Lead",
        named_agent_type="TeamLead",
        team_id="team-alpha",
        model_provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
    )
    executor.read_settings = lambda: settings
    executor.effects = SimpleNamespace(
        telemetry_capture_settings=TelemetryCaptureSettings(),
        emit_telemetry_turn=emitted.append,
    )
    manifest = build_context_manifest(
        assembly_token="tok-turn-1",
        context_epoch_id="epoch-1",
        recovery_attempt=0,
        sections=[
            ContextSection(name="system_prompt", text="sys", priority=0, estimated_tokens=100, volatility="stable"),
            ContextSection(name="workspace_user_context", text="ws", priority=20, estimated_tokens=1000, volatility="stable"),
            ContextSection(name="current_request", text="req", priority=110, estimated_tokens=500, volatility="turn"),
        ],
        estimated_total_tokens=1600,
        max_context_tokens=128000,
        soft_limit_tokens=90000,
        hard_limit_tokens=120000,
        stable_block_tokens=1000,
        dynamic_block_tokens=500,
        omitted_count=1,
        degraded_sections=(),
        offloaded_count=0,
    )
    turn = SimpleNamespace(
        telemetry_context=TelemetryContext(
            visibility_scope="private_owned",
            owner_canonical_user_id="person_raw_secret_77",
            team_id="team-alpha",
            conversation_id="conv-1",
            top_level_task_id="task-1",
            task_id="task-1",
            parent_task_id=None,
            objective_id=None,
            schedule_id=None,
            agent_id="lead-1",
            agent_name="Lead",
            named_agent_type="TeamLead",
        ),
        assembly=SimpleNamespace(manifest=manifest),
        invoke_kwargs={
            "invocation_state": {
                "request_state": {
                    PROMPT_CACHE_CHECKS_STATE_KEY: [
                        {
                            "diverged_at": "none",
                            "cache_enabled": True,
                            "cache_ttl": "1h",
                            "dynamic_trailing_blocks": 1,
                        }
                    ],
                    "tool_result_budget_events": [
                        {"offload_kind": "ingestion_hygiene", "filter": "html_document"}
                    ],
                }
            }
        },
        failover_occurred=False,
        failover_from_model=None,
        failover_to_model=None,
        failover_reason=None,
    )
    metrics_source = SimpleNamespace(
        metrics=SimpleNamespace(
            accumulated_usage={
                "inputTokens": 500,
                "outputTokens": 100,
                "totalTokens": 1600,
                "cacheReadInputTokens": 1000,
                "cacheWriteInputTokens": 0,
            },
            accumulated_metrics={"latencyMs": 120},
            cycle_count=1,
            tool_metrics={},
        )
    )

    with caplog.at_level(logging.INFO):
        executor._emit_turn_telemetry(
            turn,
            turn_id="turn_diag_1",
            outcome="completed",
            metrics_source=metrics_source,
            elapsed_ms=120,
        )

    assert len(emitted) == 1
    record = emitted[0]
    # The stored row includes the 1000 cached tokens Anthropic reports beside its 500 input tokens.
    assert (record["input_tokens"], record["output_tokens"], record["total_tokens"]) == (1500, 100, 1600)
    prompt_cache_meta = record["metadata"]["prompt_cache"]
    assert prompt_cache_meta["effective_input_tokens"] == 1500
    assert prompt_cache_meta["cache_hit_ratio"] == pytest.approx(1000 / 1500, abs=1e-4)
    assert prompt_cache_meta["cached_cost_usd"] < prompt_cache_meta["uncached_equivalent_cost_usd"]
    assert prompt_cache_meta["estimated_cache_savings_usd"] > 0
    assert prompt_cache_meta["checks"]["diverged_at"] == ["none"]
    assert prompt_cache_meta["stable_boundary"]["applied"] is True
    assert prompt_cache_meta["stable_boundary"]["estimated_net_delta_vs_end_of_message_tokens"] == -2400.0
    assert record["metadata"]["context_manifest"]["offloaded_count"] == 1
    assert record["metadata"]["context_manifest"]["omitted_count"] == 1

    telemetry_logs = [
        rec.getMessage() for rec in caplog.records if "event=prompt_cache_turn_telemetry" in rec.getMessage()
    ]
    assert len(telemetry_logs) == 1
    assert "person_raw_secret_77" not in telemetry_logs[0]
    assert "offloaded_count=1" in telemetry_logs[0]


def test_same_person_concurrent_lanes_report_no_false_divergence():
    clear_rejected_extended_ttl_routes()
    host = SimpleNamespace(
        id="lead-concurrent-same-person",
        team_id="team-alpha",
        named_agent_type="TeamLead",
        is_team_lead=True,
        model_provider="openai",
        model_id="gpt-4o",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True, "strategy": "auto", "ttl": "auto", "upkeep_reasoning_effort": "low"},
    )

    class _InterleavingTwoCallModel(_CapturingMultiToolModel):
        def __init__(self) -> None:
            super().__init__(model_id="gpt-4o", emit_tool_call=True)
            self._call_counts_by_prompt: dict[str, int] = {}

        async def stream(
            self,
            messages,
            tool_specs=None,
            system_prompt=None,
            *,
            tool_choice=None,
            system_prompt_content=None,
            invocation_state=None,
            dynamic_trailing_blocks: int = 0,
            **kwargs,
        ):
            del tool_choice, system_prompt_content, invocation_state, kwargs
            first_text = ""
            if messages and isinstance(messages[0].get("content"), list):
                first_text = str(messages[0]["content"][0].get("text") or "")
            count = self._call_counts_by_prompt.get(first_text, 0) + 1
            self._call_counts_by_prompt[first_text] = count
            self.observed_calls.append(
                {
                    "first_text": first_text,
                    "call_index": count,
                    "cache_config": self.config.get("cache_config"),
                    "dynamic_trailing_blocks": dynamic_trailing_blocks,
                }
            )
            yield {"messageStart": {"role": "assistant"}}
            if count == 1:
                yield {"contentBlockStart": {"start": {"toolUse": {"name": "sync_tool", "toolUseId": f"call_{first_text}"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                yield {"metadata": {"usage": {"inputTokens": 120, "outputTokens": 15, "totalTokens": 135}, "metrics": {"latencyMs": 3}}}
                return
            yield {"contentBlockDelta": {"delta": {"text": "Finished."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 150, "outputTokens": 10, "totalTokens": 160}, "metrics": {"latencyMs": 3}}}

    async def _run_interleaved(
        *,
        extra_turn_ctx_a: dict[str, Any],
        extra_turn_ctx_b: dict[str, Any],
    ):
        both_started = asyncio.Event()
        arrivals = 0

        @tool
        async def sync_tool() -> str:
            """Wait until both concurrent lanes complete call 1 so their calls interleave."""
            nonlocal arrivals
            arrivals += 1
            if arrivals >= 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=5.0)
            return "synced"

        shared_model = _InterleavingTwoCallModel()
        lane_a = Agent(model=shared_model, tools=[sync_tool], system_prompt="sys", sort_tools=True, callback_handler=None)
        lane_b = Agent(model=shared_model, tools=[sync_tool], system_prompt="sys", sort_tools=True, callback_handler=None)
        register_prompt_cache_middleware(lane_a, agent=host, scope_secret=b"2" * 32)
        register_prompt_cache_middleware(lane_b, agent=host, scope_secret=b"2" * 32)

        state_a: dict[str, Any] = {
            PROMPT_CACHE_TURN_CONTEXT_KEY: {
                "provider": "openai",
                "model_id": "gpt-4o",
                "verified_person_id": "alice",
                "is_team_lead": True,
                **extra_turn_ctx_a,
            },
            "request_state": {},
        }
        state_b: dict[str, Any] = {
            PROMPT_CACHE_TURN_CONTEXT_KEY: {
                "provider": "openai",
                "model_id": "gpt-4o",
                "verified_person_id": "alice",
                "is_team_lead": True,
                **extra_turn_ctx_b,
            },
            "request_state": {},
        }

        await asyncio.gather(
            lane_a.invoke_async("Lane A request", invocation_state=state_a),
            lane_b.invoke_async("Lane B request", invocation_state=state_b),
        )
        return shared_model, state_a, state_b

    # 1. Two concurrent lanes for the same person with no task IDs
    model_1, state_a1, state_b1 = asyncio.run(
        _run_interleaved(extra_turn_ctx_a={}, extra_turn_ctx_b={})
    )
    checks_a1 = state_a1["request_state"][PROMPT_CACHE_CHECKS_STATE_KEY]
    checks_b1 = state_b1["request_state"][PROMPT_CACHE_CHECKS_STATE_KEY]
    assert [(c["first_call"], c["diverged_at"]) for c in checks_a1] == [(True, "none"), (False, "none")]
    assert [(c["first_call"], c["diverged_at"]) for c in checks_b1] == [(True, "none"), (False, "none")]
    # Provider cache key is identical across both lanes (lane key is never added to it)
    cache_keys_1 = {call["cache_config"].cache_key for call in model_1.observed_calls}
    assert len(cache_keys_1) == 1
    assert next(iter(cache_keys_1))

    # 2. Two concurrent lanes for the same person AND same conversation with distinct root tasks
    model_2, state_a2, state_b2 = asyncio.run(
        _run_interleaved(
            extra_turn_ctx_a={"conversation_id": "conv-shared", "top_level_task_id": "task-lane-a"},
            extra_turn_ctx_b={"conversation_id": "conv-shared", "top_level_task_id": "task-lane-b"},
        )
    )
    checks_a2 = state_a2["request_state"][PROMPT_CACHE_CHECKS_STATE_KEY]
    checks_b2 = state_b2["request_state"][PROMPT_CACHE_CHECKS_STATE_KEY]
    assert [(c["first_call"], c["diverged_at"]) for c in checks_a2] == [(True, "none"), (False, "none")]
    assert [(c["first_call"], c["diverged_at"]) for c in checks_b2] == [(True, "none"), (False, "none")]
    cache_keys_2 = {call["cache_config"].cache_key for call in model_2.observed_calls}
    assert cache_keys_2 == cache_keys_1


def test_middleware_preserves_higher_incoming_dynamic_trailing_blocks():
    from strands.middleware import InvokeModelStage

    clear_rejected_extended_ttl_routes()

    @tool
    def ping_tool() -> str:
        """Return pong."""
        return "pong"

    base_model = _CapturingMultiToolModel()
    host = SimpleNamespace(
        id="lead-trailing",
        team_id="team-alpha",
        named_agent_type="TeamLead",
        is_team_lead=True,
        model_provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True, "strategy": "auto", "ttl": "auto", "upkeep_reasoning_effort": "low"},
    )
    strands_agent = Agent(
        model=base_model,
        tools=[ping_tool],
        system_prompt="Lead system prompt.",
        sort_tools=True,
        callback_handler=None,
    )
    # Simulate an outer Strands middleware setting dynamic_trailing_blocks=2 before Wrap runs.
    strands_agent.add_middleware(
        InvokeModelStage.Input,
        lambda ctx: ctx.replace(dynamic_trailing_blocks=2),
    )
    register_prompt_cache_middleware(strands_agent, agent=host, scope_secret=b"3" * 32)

    stable_block = "Stable team context."
    invocation_state = {
        PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY: 1,
        PROMPT_CACHE_TURN_CONTEXT_KEY: {
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250929",
            "verified_person_id": "alice",
            "is_team_lead": True,
            "stable_prompt": stable_block,
        },
        "request_state": {},
    }
    strands_agent([{"text": stable_block}, {"text": "Dynamic prompt."}], invocation_state=invocation_state)

    assert len(base_model.observed_calls) == 2
    assert base_model.observed_calls[0]["dynamic_trailing_blocks"] == 2
    assert base_model.observed_calls[1]["dynamic_trailing_blocks"] == 2
    checks = invocation_state["request_state"][PROMPT_CACHE_CHECKS_STATE_KEY]
    assert [c["dynamic_trailing_blocks"] for c in checks] == [2, 2]
    assert [c["stable_boundary_applied"] for c in checks] == [True, False]


def test_middleware_updates_check_summary_ttl_on_first_call_fallback_and_summarizes_latest():
    """First-call 1h->5m and 5m->None fallbacks update check_summary['cache_ttl'] and summary uses latest check."""
    clear_rejected_extended_ttl_routes()

    class Fake400(Exception):
        status_code = 400

    class _FallbackModel(_CapturingMultiToolModel):
        def __init__(self, *, reject_ttls: set[str]) -> None:
            super().__init__(model_id="claude-sonnet-4-5-20250929", emit_tool_call=False)
            self._reject_ttls = reject_ttls

        async def stream(
            self,
            messages,
            tool_specs=None,
            system_prompt=None,
            *,
            tool_choice=None,
            system_prompt_content=None,
            invocation_state=None,
            dynamic_trailing_blocks: int = 0,
            **kwargs,
        ):
            cache_cfg = self.config.get("cache_config")
            ttl = cache_cfg.ttl if cache_cfg is not None else None
            self.observed_calls.append({"cache_ttl": ttl})
            if ttl in self._reject_ttls:
                raise Fake400(f"ValidationException: cache_control.ttl '{ttl}' unsupported")
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": "Done."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110}, "metrics": {"latencyMs": 3}}}

    host = SimpleNamespace(
        id="lead-fallback",
        team_id="team-alpha",
        named_agent_type="TeamLead",
        is_team_lead=True,
        model_provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True, "strategy": "auto", "ttl": "auto", "upkeep_reasoning_effort": "low"},
    )

    # 1. First-call 1h -> 5m fallback records cache_ttl='5m' (not rejected '1h').
    model_1h = _FallbackModel(reject_ttls={"1h"})
    agent_1h = Agent(model=model_1h, tools=[], system_prompt="sys", sort_tools=True, callback_handler=None)
    register_prompt_cache_middleware(agent_1h, agent=host, scope_secret=b"4" * 32)
    inv_state_1h: dict[str, Any] = {
        PROMPT_CACHE_TURN_CONTEXT_KEY: {
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250929",
            "is_team_lead": True,
        },
        "request_state": {},
    }
    agent_1h("Hello", invocation_state=inv_state_1h)
    assert [c["cache_ttl"] for c in model_1h.observed_calls] == ["1h", "5m"]
    summary_1h = summarize_prompt_cache_checks(inv_state_1h)
    assert summary_1h["cache_ttl"] == "5m"

    # 2. 5m -> None fallback records cache_ttl=None and summarize_prompt_cache_checks reports latest (None).
    model_5m = _FallbackModel(reject_ttls={"1h", "5m"})
    agent_5m = Agent(model=model_5m, tools=[], system_prompt="sys", sort_tools=True, callback_handler=None)
    register_prompt_cache_middleware(agent_5m, agent=host, scope_secret=b"4" * 32)
    inv_state_5m: dict[str, Any] = {
        PROMPT_CACHE_TURN_CONTEXT_KEY: {
            "provider": "anthropic",
            "model_id": "claude-sonnet-4-5-20250929",
            "is_team_lead": True,
        },
        "request_state": {},
    }
    agent_5m("Hello again", invocation_state=inv_state_5m)
    assert [c["cache_ttl"] for c in model_5m.observed_calls] == ["5m", None]
    assert summarize_prompt_cache_checks(inv_state_5m)["cache_ttl"] is None

    # 3. Direct check: summarize_prompt_cache_checks returns latest check's cache_ttl even when earlier checks had a TTL.
    mixed = summarize_prompt_cache_checks(
        {
            "request_state": {
                PROMPT_CACHE_CHECKS_STATE_KEY: [
                    {"diverged_at": "none", "cache_enabled": True, "cache_ttl": "5m"},
                    {"diverged_at": "none", "cache_enabled": True, "cache_ttl": None},
                ]
            }
        }
    )
    assert mixed["cache_ttl"] is None


def test_resolve_call_runtime_fields_reads_person_model_profile_and_guards_handling_finished():
    """Personal model resolves model_id/api_mode from bundle.profile, clears team reasoning_effort, and ignores finished work."""
    from custom_agents._ports import TURN_CONTEXT_PORT
    from custom_agents.context_cache_diagnostics import _resolve_call_runtime_fields
    from custom_agents.person_model_runtime import PersonModelBundle
    from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1
    from custom_messages.endpoints import EndpointKind

    profile = PersonModelProfileV1(
        kind=EndpointKind.OPENAI_COMPATIBLE,
        base_url="https://personal-proxy.example.invalid/v1",
        model_id="openai/gpt-5.4-personal",
        api_mode="responses",
        context_window_tokens=128000,
        tested_at_utc="2026-12-19T00:00:00Z",
    )
    bundle = PersonModelBundle(
        person_id="usr_personal_1",
        profile=profile,
        provider="litellm",
        model=object(),
        context_window_tokens=128000,
    )
    work_box: dict[str, Any] = {
        "work": SimpleNamespace(
            task_id="task_personal_1",
            request_task_id="task_personal_1",
            person_model=bundle,
            handling_finished=False,
        )
    }

    class _StubTurnContextPort:
        def current_task_work(self):
            return work_box["work"]

    host = SimpleNamespace(
        id="lead-person",
        team_id="team-alpha",
        named_agent_type="TeamLead",
        is_team_lead=True,
        model_provider="litellm",
        model_id="anthropic/claude-sonnet-4-5",
        litellm_api_mode="chat_completions",
        reasoning_effort="high",
        prompt_caching={"enabled": True, "strategy": "auto", "ttl": "auto", "upkeep_reasoning_effort": "low"},
    )
    ctx = SimpleNamespace(model=SimpleNamespace(config={"model_id": "anthropic/claude-sonnet-4-5"}))
    inv_state = {
        PROMPT_CACHE_TURN_CONTEXT_KEY: {
            "provider": "litellm",
            "model_id": "anthropic/claude-sonnet-4-5",
            "litellm_api_mode": "chat_completions",
            "reasoning_effort": "high",
            "verified_person_id": "usr_team_fallback",
        }
    }

    with TURN_CONTEXT_PORT.override(_StubTurnContextPort()):
        active = _resolve_call_runtime_fields(host, ctx, inv_state)
        assert active["provider"] == "litellm"
        assert active["model_id"] == "openai/gpt-5.4-personal"
        assert active["litellm_api_mode"] == "responses"
        assert active["verified_person_id"] == "usr_personal_1"
        assert active["reasoning_effort"] is None

        # Once handling_finished is True, stale work record is ignored and team fields apply.
        work_box["work"] = SimpleNamespace(
            task_id="task_personal_1",
            request_task_id="task_personal_1",
            person_model=bundle,
            handling_finished=True,
        )
        finished = _resolve_call_runtime_fields(host, ctx, inv_state)
        assert finished["model_id"] == "anthropic/claude-sonnet-4-5"
        assert finished["litellm_api_mode"] == "chat_completions"
        assert finished["reasoning_effort"] == "high"
        assert finished["verified_person_id"] == "usr_team_fallback"


def test_build_strands_parts_and_turn_executor_end_to_end_prompt_cache_and_retry_isolation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    """Real strands.Agent via build_strands_parts + LLMTurnExecutor._invoke_model shares request_state through invoke_with_tool_stop without leaking across retries."""
    from custom_agents.agent_runtime_state import (
        AgentProtocol1Collaborators,
        AgentStrandsRuntimeState,
        AgentTurnExecutionState,
    )
    from custom_agents.sdk.strands.turn import _TurnState
    from custom_agents.strands_agent_builder import build_strands_parts
    from custom_agents.telemetry_capture import TelemetryCaptureSettings
    from custom_tools.tool_stop import ToolStop
    from storage.config import resolve_storage_settings
    from tests.llm_turn_fixtures import turn_executor_for
    from ua_kernel.instance_layout import InstanceLayout
    from custom_transport.protocol1.prompt_cache_scope_key import ensure_prompt_cache_scope_key
    from ua_kernel.telemetry_context import TelemetryContext

    clear_rejected_extended_ttl_routes()
    layout = InstanceLayout.at(tmp_path / "e2e-cache-inst")
    layout.tool_results_dir.mkdir(parents=True, exist_ok=True)
    ensure_prompt_cache_scope_key(layout)

    @tool
    def fetch_page() -> str:
        """Return a large HTML page so ingestion hygiene offloads it."""
        return (
            "<!DOCTYPE html><html><head><title>Report</title></head><body>"
            + ("<div>metric row payload text</div>" * 220)
            + "</body></html>"
        )

    class _E2EModel(_CapturingMultiToolModel):
        def __init__(self) -> None:
            super().__init__(model_id="claude-sonnet-4-5-20250929", emit_tool_call=True)
            # Mutable dict survives shallow copy inside clone_model_with_cache_config.
            self._state = {"fail_once": False, "attempt_calls": 0}

        async def stream(
            self,
            messages,
            tool_specs=None,
            system_prompt=None,
            *,
            tool_choice=None,
            system_prompt_content=None,
            invocation_state=None,
            dynamic_trailing_blocks: int = 0,
            **kwargs,
        ):
            del tool_choice, system_prompt_content, invocation_state, kwargs
            self._state["attempt_calls"] += 1
            call_num = self._state["attempt_calls"]
            self.observed_calls.append(
                {
                    "cache_config": self.config.get("cache_config"),
                    "dynamic_trailing_blocks": dynamic_trailing_blocks,
                    "message_count": len(messages),
                }
            )
            if self._state["fail_once"]:
                self._state["fail_once"] = False
                raise RuntimeError("transient provider disconnect")
            yield {"messageStart": {"role": "assistant"}}
            if call_num == 1:
                yield {"contentBlockStart": {"start": {"toolUse": {"name": "fetch_page", "toolUseId": "fetch_1"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                yield {"metadata": {"usage": {"inputTokens": 300, "outputTokens": 25, "totalTokens": 325}, "metrics": {"latencyMs": 5}}}
                return
            yield {"contentBlockDelta": {"delta": {"text": "Finished summary."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {
                "metadata": {
                    "usage": {
                        "inputTokens": 80,
                        "outputTokens": 20,
                        "totalTokens": 400,
                        "cacheReadInputTokens": 300,
                    },
                    "metrics": {"latencyMs": 4},
                }
            }

    base_model = _E2EModel()
    emitted_telemetry: list[dict[str, Any]] = []
    engine = DefaultContextEngine(
        agent_id="lead-e2e",
        logger=logging.getLogger("test.e2e.context"),
        task_manager=_DummyTaskManager(),
        conversation_store=SimpleNamespace(
            get_latest_context_epoch=lambda _cid: {"context_epoch_id": "epoch-e2e"}
        ),
        conversation_compactor=None,
        system_prompt="Lead system prompt.",
        model=_ApproxCountingModel(),
        context_window_tokens=128000,
        reserved_output_tokens=2000,
        workspace_dir=str(layout.workspaces_dir),
        instance_root=str(layout.root),
        is_team_lead=True,
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "Request Time Context:\n- 2026-12-19T12:00:00Z",
            build_request_conversation_context=lambda _m, _t: "",
            build_team_routing_prompt_context=lambda: "Route specialist tasks clearly.",
            verified_person_of=lambda _m: "usr_alice",
            build_person_role_context=lambda _m: "Person you work for: Alice.",
        ),
    )
    tm = SimpleNamespace(
        set_owner_identity=lambda *args: None,
        add_task_terminal_callback=lambda cb: None,
        add_task_release_callback=lambda cb: None,
        storage_settings=resolve_storage_settings(
            None, sqlite_fallback_path=str(layout.root / "tasks.db")
        ),
        get_task_info=lambda tid: SimpleNamespace(
            task_id=tid,
            meta=SimpleNamespace(conversation_id="conv-e2e"),
        ),
        get_task_attachments=lambda _tid: [],
    )
    host = SimpleNamespace(
        id="lead-e2e",
        name="Lead E2E",
        team_id="team-e2e",
        named_agent_type="TeamLead",
        is_team_lead=True,
        model_provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={
            "enabled": True,
            "strategy": "auto",
            "ttl": "auto",
            "upkeep_reasoning_effort": "low",
        },
        authorization_config={"enabled": False},
        model_fields_set=set(),
        protocol1=AgentProtocol1Collaborators(worker_launch=None),
        task_manager=tm,
        stores=SimpleNamespace(artifact_repository=None),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(
            context_engine=engine,
            context_debug_dump_plugin=None,
            strands_model=base_model,
            strands_generation=1,
            strands_parts=None,
            strands_agent=None,
        ),
        logger=logging.getLogger("test.e2e.agent"),
        system_prompt="Lead system prompt.",
        structured_output_failure_threshold=2,
        max_tool_calls_per_task=10,
        max_tool_result_tokens_per_call=6250,
        tools=[fetch_page],
        plugins=[],
        instance_root=str(layout.root),
        workspace_dir=str(layout.workspaces_dir),
        instance_config_path=str(layout.root / "instance_config.yaml"),
        agent_definition_path=None,
        refresh_skills_plugins=lambda: None,
        configure_model=lambda: base_model,
        reset_llm_conversation=lambda: None,
        wait_for_steering_hold_before_commit=lambda *_a, **_kw: "proceed",
        emit_telemetry_turn=emitted_telemetry.append,
        _telemetry_capture_settings=TelemetryCaptureSettings(),
        otel_enabled=False,
        otel_enable_traces=False,
    )

    parts = build_strands_parts(host, agent_class=Agent, loaded=None)
    host.strands_runtime.strands_parts = parts
    host.strands_runtime.strands_agent = parts.agent

    req = _sample_request(problem_statement="Fetch the page and summarize.")
    assembly = engine.assemble(req)
    import dataclasses

    executor = turn_executor_for(host)
    executor.effects = dataclasses.replace(
        executor.effects,
        wait_for_steering_hold_before_commit=_async_return("proceed"),
        consume_pending_proactive_guidance_message=_async_return(None),
    )

    turn = _TurnState(
        msg_content=req.incoming_content,
        msg_header=req.incoming_header,
        msg_meta=req.incoming_meta,
        telemetry_context=TelemetryContext(
            visibility_scope="private_owned",
            owner_canonical_user_id="usr_alice",
            team_id="team-e2e",
            conversation_id="conv-e2e",
            top_level_task_id=req.execution_task_id,
            task_id=req.execution_task_id,
            parent_task_id=None,
            objective_id=None,
            schedule_id=None,
            agent_id="lead-e2e",
            agent_name="Lead E2E",
            named_agent_type="TeamLead",
        ),
        telemetry_turn_id="turn_e2e_1",
        tool_stop=ToolStop(agent_id="lead-e2e", task_id=req.execution_task_id),
    )
    turn.prompt_content = req.incoming_content
    turn.prompt_meta = req.incoming_meta
    turn.active_task_id = req.execution_task_id
    turn.context_request = req
    turn.assembly = assembly
    turn.full_prompt = assembly.prompt
    turn.invoke_kwargs = {"invocation_state": {}}
    turn.callback_handler = lambda **_kw: None
    turn.span_attributes = {}

    with caplog.at_level(logging.INFO):
        asyncio.run(executor._invoke_model(turn))
        assert "request_state" not in turn.invoke_kwargs["invocation_state"]
        assert isinstance(turn.last_call_invocation_state, dict)
        engine.post_invocation(
            req,
            assembly,
            invocation_state=turn.last_call_invocation_state,
        )

    assert len(base_model.observed_calls) == 2
    assert base_model.observed_calls[0]["cache_config"] == CacheConfig(strategy="auto", ttl="1h")
    assert base_model.observed_calls[0]["dynamic_trailing_blocks"] == 1
    assert base_model.observed_calls[1]["dynamic_trailing_blocks"] == 0

    # Per-call invocation_state reached telemetry and Context Manifest without leaking into turn.invoke_kwargs.
    assert len(emitted_telemetry) == 1
    meta = emitted_telemetry[0]["metadata"]
    assert meta["prompt_cache"]["checks"]["model_calls"] == 2
    assert meta["prompt_cache"]["checks"]["cache_ttl"] == "1h"
    assert meta["prompt_cache"]["checks"]["stable_boundary_applied"] is True
    assert meta["context_manifest"]["offloaded_count"] == 1
    assert assembly.manifest is not None
    assert assembly.manifest.offloaded_count == 1
    assert any(
        "event=prompt_cache_turn_telemetry" in rec.getMessage()
        and "model_calls=2" in rec.getMessage()
        and "offloaded_count=1" in rec.getMessage()
        for rec in caplog.records
    )
    assert any(
        "event=context_manifest" in rec.getMessage()
        and "offloaded_count=1" in rec.getMessage()
        for rec in caplog.records
    )

    # Inline retry isolation: a failed attempt's checks must not leak into the retry's request_state.
    parts_retry = build_strands_parts(host, agent_class=Agent, loaded=None)
    host.strands_runtime.strands_agent = parts_retry.agent
    base_model._state["fail_once"] = True
    base_model._state["attempt_calls"] = 1  # single end-turn response on retry

    async def _recover_once(turn_arg: Any, _exc: Exception) -> None:
        turn_arg.strands_invocation_attempt += 1

    executor._recover_invocation = _recover_once  # type: ignore[method-assign]
    emitted_telemetry.clear()
    asyncio.run(executor._invoke_model(turn))
    assert len(emitted_telemetry) == 2
    assert emitted_telemetry[0]["outcome"] == "failed"
    assert emitted_telemetry[0]["metadata"]["prompt_cache"]["checks"]["model_calls"] == 1
    assert emitted_telemetry[1]["outcome"] == "completed"
    assert emitted_telemetry[1]["metadata"]["prompt_cache"]["checks"]["model_calls"] == 1
    assert "request_state" not in turn.invoke_kwargs["invocation_state"]
    assert isinstance(turn.last_call_invocation_state, dict)
    assert len(turn.last_call_invocation_state["request_state"][PROMPT_CACHE_CHECKS_STATE_KEY]) == 1

    # Late-guidance rerun in _invoke_model also emits isolated per-call checks in telemetry.
    parts_guidance = build_strands_parts(host, agent_class=Agent, loaded=None)
    host.strands_runtime.strands_agent = parts_guidance.agent
    base_model._state["fail_once"] = False
    base_model._state["attempt_calls"] = 1  # one model call per invocation
    guidance_queue = ["Please double-check one detail.", None]

    async def _next_guidance(_task_id: Any) -> Any:
        return guidance_queue.pop(0) if guidance_queue else None

    executor.effects = dataclasses.replace(
        executor.effects,
        consume_pending_proactive_guidance_message=_next_guidance,
    )
    emitted_telemetry.clear()
    asyncio.run(executor._invoke_model(turn))
    assert len(emitted_telemetry) == 2
    assert emitted_telemetry[0]["metadata"]["prompt_cache"]["checks"]["model_calls"] == 1
    assert emitted_telemetry[1]["metadata"]["prompt_cache"]["checks"]["model_calls"] == 1
    assert "request_state" not in turn.invoke_kwargs["invocation_state"]


@pytest.mark.asyncio
async def test_resumed_turn_and_guidance_rerun_start_with_fresh_request_state(
    tmp_path: Path,
) -> None:
    """Paused call -> resumed call -> guidance rerun each start with an empty request_state."""
    from datetime import datetime, timezone
    from strands import Agent, tool
    from strands.hooks import AfterModelCallEvent, BeforeInvocationEvent, HookProvider, HookRegistry
    from custom_agents.agent_runtime_state import (
        AgentPendingWorkState,
        AgentProtocol1Collaborators,
        AgentRuntimeHousekeepingState,
        AgentStrandsRuntimeState,
        AgentTurnExecutionState,
        AgentWorkerPoolState,
    )
    from custom_agents.sdk.strands.turn_tool_stop import invoke_with_tool_stop
    from custom_agents.task_manager import TaskManager
    from custom_agents.task_steering_runtime import (
        StrandsInterruptedTurnSession,
        _call_until_guidance_read,
        apply_person_task_steer,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from custom_tools.runtime_context import task_work
    from custom_tools.tool_stop import ToolStop
    from tests.task_work_support import strands_parts

    task_id = "task_resume_fresh_state"
    seen_initial_request_states: list[dict[str, Any]] = []
    seen_request_state_ids: list[int] = []

    class _RequestStateProbeHook(HookProvider):
        def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
            registry.add_callback(BeforeInvocationEvent, self._before_invocation)
            registry.add_callback(AfterModelCallEvent, self._after_model_call)

        def _before_invocation(self, event: BeforeInvocationEvent) -> None:
            # Record whatever request_state exists at invocation entry before writing markers.
            existing = event.invocation_state.get("request_state")
            seen_initial_request_states.append(dict(existing) if isinstance(existing, dict) else {})

        def _after_model_call(self, event: AfterModelCallEvent) -> None:
            req_state = event.invocation_state.setdefault("request_state", {})
            seen_request_state_ids.append(id(req_state))
            req_state["guardrail_marker"] = req_state.get("guardrail_marker", 0) + 1
            req_state.setdefault(PROMPT_CACHE_CHECKS_STATE_KEY, []).append({"call": len(seen_request_state_ids)})

    @tool(context=True)
    def pause_once(tool_context: Any) -> str:
        """Pause on interrupt, then return the response."""
        answer = tool_context.interrupt("approval", reason={"kind": "test_approval"})
        return f"approved:{answer}"

    class _PauseResumeGuidanceModel(Model):
        def __init__(self) -> None:
            self.step = 0

        def update_config(self, **model_config: Any) -> None:
            pass

        def get_config(self) -> dict[str, Any]:
            return {"model_id": "scripted-resume"}

        async def structured_output(self, *args: Any, **kwargs: Any):
            raise AssertionError("not used")
            yield

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            self.step += 1
            yield {"messageStart": {"role": "assistant"}}
            if self.step == 1:
                yield {
                    "contentBlockStart": {
                        "start": {"toolUse": {"toolUseId": "pause-call-1", "name": "pause_once"}}
                    }
                }
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            text = "resumed answer" if self.step == 2 else "guidance rerun answer"
            yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": text}}}
            yield {"contentBlockStop": {"contentBlockIndex": 0}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    manager = TaskManager(db_path=str(tmp_path / "resume_state.db"))
    manager.set_owner_identity("lead", "Lead", "team", "TeamArchitect")
    now = datetime.now(timezone.utc).isoformat()
    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Check status.")
    manager.add_task(task, MessageHeader(), MessageMeta(), owner_person_id=None)
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, now)

    runtime_agent = SimpleNamespace(
        id="lead",
        name="Lead",
        team_id="team",
        paused=True,
        task_manager=manager,
        mid_turn_steering={"enabled": True},
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(
            pending_proactive_task_steering={},
            processed_task_steering_ids=set(),
        ),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        named_agent_type_queue_map={},
        logger=logging.getLogger("tests.resume_request_state"),
    )

    sdk = Agent(
        model=_PauseResumeGuidanceModel(),
        tools=[pause_once],
        hooks=[_RequestStateProbeHook()],
        callback_handler=None,
    )
    invoke_kwargs: dict[str, Any] = {"invocation_state": {"turn_value": "kept"}}
    with task_work(task_id):
        paused = await invoke_with_tool_stop(
            sdk,
            "Run pause_once.",
            tool_stop=ToolStop(agent_id="lead", task_id=task_id),
            invoke_kwargs=invoke_kwargs,
            callback_handler=lambda **_: None,
            logger=runtime_agent.logger,
        )
    assert paused.stop_reason == "interrupt"
    assert "request_state" not in invoke_kwargs["invocation_state"]

    # Queue proactive guidance while paused so _call_until_guidance_read runs a resumed call + one guidance rerun.
    manager.update_main_task_state(task_id, ProgressState.WAITING, now)

    async def _no_files(*_a: Any, **_kw: Any) -> list[Any]:
        return []

    await apply_person_task_steer(
        runtime_agent,
        task_info=manager.get_task_info(task_id),
        decoded=SimpleNamespace(
            steer_id="steer-fresh-state",
            guidance_text="Also include the summary.",
            attachments=(),
            replied_message=None,
        ),
        keep_files=_no_files,
    )
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, now)

    info = manager.get_task_info(task_id)
    session = StrandsInterruptedTurnSession(
        task_id=task_id,
        strands=strands_parts(sdk),
        invoke_kwargs=dict(invoke_kwargs),
        callback_handler=lambda **_: None,
        full_prompt="",
        msg_content=info.task,
        msg_header=info.header,
        msg_meta=info.meta,
        created_at=now,
        interrupts=[],
    )
    answers = [{"interruptResponse": {"interruptId": it.id, "response": "ok"}} for it in paused.interrupts]
    with task_work(task_id):
        final_result = await _call_until_guidance_read(
            runtime_agent,
            session,
            answers,
            ToolStop(agent_id="lead", task_id=task_id),
        )

    assert final_result.stop_reason == "end_turn"
    # Three invocations ran: paused call, resumed call, and guidance rerun.
    assert len(seen_initial_request_states) == 3
    assert seen_initial_request_states == [{}, {}, {}]
    # Every call received a distinct request_state dict and never leaked into session.invoke_kwargs.
    assert len(set(seen_request_state_ids)) == 3
    assert session.invoke_kwargs["invocation_state"] == {"turn_value": "kept"}
    assert "request_state" not in invoke_kwargs["invocation_state"]
    # Final call's result.state carries only that latest call's single check/marker.
    assert final_result.state["guardrail_marker"] == 1
    assert len(final_result.state[PROMPT_CACHE_CHECKS_STATE_KEY]) == 1


def _async_return(value: Any):
    async def _fn(*_args: Any, **_kwargs: Any) -> Any:
        return value

    return _fn


def test_register_prompt_cache_middleware_required_fails_loudly() -> None:
    """When required=True, missing or failing add_middleware raises RuntimeError instead of silently continuing."""
    from custom_agents.context_cache_diagnostics import (
        is_prompt_cache_middleware_registered,
        register_prompt_cache_middleware,
    )

    class _NoMiddlewareAgent:
        pass

    class _BrokenMiddlewareAgent:
        def add_middleware(self, *_args, **_kwargs):
            raise ValueError("broken middleware registry")

    dummy_ua = SimpleNamespace(id="lead_1", named_agent_type="TeamArchitect")
    with pytest.raises(RuntimeError, match="unavailable"):
        register_prompt_cache_middleware(_NoMiddlewareAgent(), agent=dummy_ua, required=True)
    with pytest.raises(RuntimeError, match="broken middleware registry"):
        register_prompt_cache_middleware(_BrokenMiddlewareAgent(), agent=dummy_ua, required=True)
    assert is_prompt_cache_middleware_registered(_NoMiddlewareAgent()) is False


@pytest.mark.asyncio
async def test_native_history_and_layer2_system_delivery_achieve_zero_prefix_divergence_across_turns(
    tmp_path: Path,
) -> None:
    """Three sequential turns deliver frozen Layer 2 in system_prompt without mutating shared state and report diverged_at='none'."""
    from strands import Agent
    from custom_agents.context_cache_diagnostics import (
        is_prompt_cache_middleware_registered,
        register_prompt_cache_middleware,
        summarize_prompt_cache_checks,
        tracker_for_agent,
    )
    from custom_agents.context_engine.native_history import (
        format_canonical_assistant_turn_text,
        format_canonical_user_turn_text,
    )
    from custom_agents.prompt_caching import PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY

    captured_calls: list[dict[str, Any]] = []

    class _RecordingModel:
        stateful = False

        def __init__(self) -> None:
            self.config = {"model_id": "claude-sonnet-4-6"}

        def get_config(self) -> dict[str, Any]:
            return dict(self.config)

        async def stream(
            self,
            messages,
            tool_specs=None,
            system_prompt=None,
            *,
            system_prompt_content=None,
            **kwargs,
        ):
            captured_calls.append(
                {
                    "system_prompt": system_prompt,
                    "system_prompt_content": system_prompt_content,
                    "messages": list(messages),
                    "dynamic_trailing_blocks": kwargs.get("dynamic_trailing_blocks"),
                }
            )
            reply_num = len(captured_calls)
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": f"Answer {reply_num}"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    sdk_agent = Agent(
        model=_RecordingModel(),
        system_prompt="Layer 1 Static Identity",
        callback_handler=None,
    )
    ua_agent = SimpleNamespace(
        id="lead_1",
        team_id="team_1",
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True},
        strands_runtime=SimpleNamespace(strands_agent=sdk_agent),
    )
    tracker = tracker_for_agent(ua_agent)
    assert register_prompt_cache_middleware(
        sdk_agent,
        agent=ua_agent,
        tracker=tracker,
        scope_secret=b"test-scope-secret-32-bytes-12345",
        required=True,
    ) is True
    assert is_prompt_cache_middleware_registered(sdk_agent) is True

    layer2_text = "## Core Memory\n- Rule 1: Stay accurate."
    u1_block = format_canonical_user_turn_text("First request", task_id="t1")
    a1_block = format_canonical_assistant_turn_text("Answer 1")
    u2_block = format_canonical_user_turn_text("Second request", task_id="t2")
    a2_block = format_canonical_assistant_turn_text("Answer 2")
    u3_block = format_canonical_user_turn_text("Third request", task_id="t3")

    turns_inputs = [
        (u1_block, [{"role": "user", "content": [{"text": u1_block}, {"text": "Dynamic Turn 1 (10:00)"}]}]),
        (
            u2_block,
            [
                {"role": "user", "content": [{"text": u1_block}]},
                {"role": "assistant", "content": [{"text": a1_block}]},
                {"role": "user", "content": [{"text": u2_block}, {"text": "Dynamic Turn 2 (10:05)"}]},
            ],
        ),
        (
            u3_block,
            [
                {"role": "user", "content": [{"text": u1_block}]},
                {"role": "assistant", "content": [{"text": a1_block}]},
                {"role": "user", "content": [{"text": u2_block}]},
                {"role": "assistant", "content": [{"text": a2_block}]},
                {"role": "user", "content": [{"text": u3_block}, {"text": "Dynamic Turn 3 (10:10)"}]},
            ],
        ),
    ]

    for idx, (first_block, prompt_messages) in enumerate(turns_inputs, start=1):
        # Reset Strands conversation messages between turns just like LLMTurnExecutor does.
        sdk_agent.messages.clear()
        inv_state = {
            PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY: 1,
            PROMPT_CACHE_TURN_CONTEXT_KEY: {
                "team_id": "team_1",
                "named_agent_type": "TeamArchitect",
                "is_team_lead": True,
                "verified_person_id": "usr_alice",
                "conversation_id": "conv_zero_div",
                "task_id": f"t{idx}",
                "provider": "anthropic",
                "model_id": "claude-sonnet-4-6",
                "litellm_api_mode": "chat_completions",
                "stable_prompt": layer2_text,
                "stable_first_block": first_block,
                "layer2_system_block": layer2_text,
            },
        }
        result = await sdk_agent.invoke_async(prompt_messages, invocation_state=inv_state)
        summary = summarize_prompt_cache_checks({"request_state": result.state})
        assert summary["diverged_at"] == ["none"], f"Turn {idx} diverged: {summary}"
        assert summary["stable_boundary_applied"] is True
        # Shared Strands agent system_prompt must NEVER be mutated by per-call Layer-2 injection.
        assert sdk_agent.system_prompt == "Layer 1 Static Identity"

    assert len(captured_calls) == 3
    for call in captured_calls:
        assert call["system_prompt_content"] == [
            {"text": "Layer 1 Static Identity"},
            {"text": layer2_text},
        ]
        assert call["dynamic_trailing_blocks"] == 1
    assert captured_calls[0]["messages"][0]["content"][0] == captured_calls[1]["messages"][0]["content"][0]
    assert captured_calls[1]["messages"][:2] == captured_calls[2]["messages"][:2]
    assert captured_calls[1]["messages"][2]["content"][0] == captured_calls[2]["messages"][2]["content"][0]


@pytest.mark.asyncio
async def test_real_engine_and_executor_tool_call_guidance_and_resume_keep_layer2_and_zero_divergence(
    tmp_path: Path,
) -> None:
    """Real DefaultContextEngine + LLMTurnExecutor across a tool-calling turn, Turn 2, late guidance, and paused resume keep [Layer 1, Layer 2] on every call and diverged_at='none'."""
    from datetime import datetime, timezone
    from strands import Agent, tool
    from custom_agents.agent_runtime_state import (
        AgentPendingWorkState,
        AgentProtocol1Collaborators,
        AgentRuntimeHousekeepingState,
        AgentStrandsRuntimeState,
        AgentTurnExecutionState,
        AgentWorkerPoolState,
    )
    from custom_agents.context_cache_diagnostics import (
        PrefixSnapshot,
        is_prompt_cache_middleware_registered,
        register_prompt_cache_middleware,
        summarize_prompt_cache_checks,
        tracker_for_agent,
    )
    from custom_agents.conversation_store import ConversationStore
    from custom_agents.prompt_caching import PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY
    from custom_agents.sdk.strands.turn import LLMTurnExecutor
    from custom_agents.sdk.strands.turn_tool_stop import invoke_with_tool_stop
    from custom_tools.runtime_context import task_work
    from tests.task_work_support import strands_parts
    from custom_agents.task_steering_runtime import (
        StrandsInterruptedTurnSession,
        _call_until_guidance_read,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
    from custom_agents.task_manager import TaskManager
    from custom_tools.tool_stop import ToolStop

    @tool
    def lookup_metric(name: str) -> str:
        """Return a deterministic metric string for testing."""
        return f"metric:{name}=42"

    @tool(context=True)
    def pause_for_approval(tool_context: Any) -> str:
        """Pause turn once for approval before completing."""
        tool_context.interrupt("approval", reason="approve")
        return "approved"

    captured_calls: list[dict[str, Any]] = []
    scripted_phase = {"mode": "turn1_call1"}

    class _ScriptedToolModel:
        stateful = False

        def __init__(self) -> None:
            self.config = {"model_id": "claude-sonnet-4-6"}

        def get_config(self) -> dict[str, Any]:
            return dict(self.config)

        async def stream(
            self,
            messages,
            tool_specs=None,
            system_prompt=None,
            *,
            system_prompt_content=None,
            **kwargs,
        ):
            captured_calls.append(
                {
                    "mode": scripted_phase["mode"],
                    "system_prompt_content": system_prompt_content,
                    "messages": [dict(m) for m in messages],
                    "dynamic_trailing_blocks": kwargs.get("dynamic_trailing_blocks"),
                }
            )
            mode = scripted_phase["mode"]
            if mode == "turn1_call1":
                scripted_phase["mode"] = "turn1_call2"
                yield {"messageStart": {"role": "assistant"}}
                yield {
                    "contentBlockStart": {
                        "start": {"toolUse": {"name": "lookup_metric", "toolUseId": "tu_1"}}
                    }
                }
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"name": "latency"}'}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            if mode == "pause_trigger":
                scripted_phase["mode"] = "paused_resume"
                yield {"messageStart": {"role": "assistant"}}
                yield {
                    "contentBlockStart": {
                        "start": {"toolUse": {"name": "pause_for_approval", "toolUseId": "tu_pause_1"}}
                    }
                }
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": f"Final reply for {mode}."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    sdk_agent = Agent(
        model=_ScriptedToolModel(),
        system_prompt="Layer 1 Static Identity",
        tools=[lookup_metric, pause_for_approval],
        callback_handler=None,
    )
    ua_agent = SimpleNamespace(
        id="lead_1",
        team_id="team_1",
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True},
        strands_runtime=SimpleNamespace(strands_agent=sdk_agent),
    )
    tracker = tracker_for_agent(ua_agent)
    assert register_prompt_cache_middleware(
        sdk_agent,
        agent=ua_agent,
        tracker=tracker,
        scope_secret=b"test-scope-secret-32-bytes-c47!!",
        required=True,
    ) is True
    assert is_prompt_cache_middleware_registered(sdk_agent) is True

    store = ConversationStore(db_path=str(tmp_path / "conv_c47.db"), artifacts_dir=tmp_path / "artifacts")
    conv_id = "conv_c47"
    store.ensure_thread(
        conversation_id=conv_id,
        team_id="team_1",
        owner_canonical_user_id="usr_alice",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alice",
        requester_id="usr_alice",
        root_task_id="t1",
    )

    time_label = {"value": "Request Time Context:\n- 2026-12-19T10:00:00Z"}
    engine = DefaultContextEngine(
        agent_id="lead_1",
        named_agent_type="TeamArchitect",
        team_id="team_1",
        system_prompt="Layer 1 Static Identity",
        logger=logging.getLogger("test.c47.engine"),
        model=_ApproxCountingModel(),
        task_manager=_DummyTaskManager(),
        conversation_store=store,
        conversation_compactor=None,
        context_window_tokens=16_000,
        reserved_output_tokens=1_000,
        adapters=ContextEngineAdapters(
            build_team_routing_prompt_context=lambda: "Route coding tasks to engineer.",
            build_person_role_context=lambda _meta: "Role: administrator.",
            build_request_time_context=lambda _meta: time_label["value"],
            build_request_conversation_context=lambda _meta, _text: "",
            verified_person_of=lambda _meta: "usr_alice",
        ),
    )

    executor = LLMTurnExecutor.__new__(LLMTurnExecutor)
    executor.read_settings = lambda: SimpleNamespace(
        id="lead_1",
        supports_image_input=False,
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
    )
    executor.logger = logging.getLogger("test.c47.exec")
    executor.context = lambda: engine

    def _run_turn_input(assembly, task):
        prompt_input = executor._build_strands_prompt_input(
            assembly.prompt,
            task,
            direct_images=([], []),
            assembly=assembly,
            layer2_in_system=True,
        )
        trailing = executor._dynamic_trailing_blocks_for_prompt_input(
            prompt_input,
            assembly,
            layer2_in_system=True,
        )
        inv_state = {
            PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY: trailing,
            PROMPT_CACHE_TURN_CONTEXT_KEY: {
                "team_id": "team_1",
                "named_agent_type": "TeamArchitect",
                "is_team_lead": True,
                "verified_person_id": "usr_alice",
                "conversation_id": conv_id,
                "task_id": task.task_id,
                "provider": "anthropic",
                "model_id": "claude-sonnet-4-6",
                "litellm_api_mode": "chat_completions",
                "stable_prompt": assembly.stable_prompt,
                "stable_first_block": assembly.current_user_block,
                "layer2_system_block": assembly.stable_prompt,
            },
        }
        return prompt_input, inv_state

    meta = MessageMeta(
        from_agent_name="Alice",
        conversation_id=conv_id,
        msg_correlation_id="corr_1",
        requester_type=RequesterType.USER_REQUESTER,
    )
    # 1. Turn 1: executes tool call (Call 1) -> toolResult follow-up (Call 2) -> final answer.
    task1 = Task(task_id="t1", task_type=MessageMetaType.REQUEST, problem_statement="Check latency metric.")
    assembly1 = engine.assemble(
        ContextAssemblyRequest(
            incoming_content=task1,
            incoming_header=MessageHeader(from_agent_id="gateway"),
            incoming_meta=meta,
            identity_meta=meta,
            execution_task_id="t1",
            incoming_message_json="{}",
        )
    )
    prompt1, inv1 = _run_turn_input(assembly1, task1)
    sdk_agent.messages.clear()
    res1 = await sdk_agent.invoke_async(prompt1, invocation_state=inv1)
    sum1 = summarize_prompt_cache_checks({"request_state": res1.state})
    assert sum1["model_calls"] == 2
    assert sum1["diverged_at"] == ["none", "none"]
    assert sdk_agent.system_prompt == "Layer 1 Static Identity"

    # Persist Turn 1 completion to SQL so Turn 2 projects native history from SQL.
    store.append_turn(
        conversation_id=conv_id,
        task_id="t1",
        followup_to_task_id=None,
        owner_agent_id="lead_1",
        requester_name="Alice",
        requester_id="usr_alice",
        correlation_id="corr_1",
        problem_text="Check latency metric.",
        task_status="completed",
    )
    store.update_turn_completion(
        task_id="t1",
        task_status="completed",
        final_answer_text="Latency is 42.",
        turn_summary_text="Checked latency.",
    )

    # 2. Turn 2 (after Turn 1 used a tool!): must still report diverged_at=['none'].
    scripted_phase["mode"] = "turn2"
    time_label["value"] = "Request Time Context:\n- 2026-12-19T10:05:00Z"
    task2 = Task(task_id="t2", task_type=MessageMetaType.REQUEST, problem_statement="Now compare with baseline.")
    assembly2 = engine.assemble(
        ContextAssemblyRequest(
            incoming_content=task2,
            incoming_header=MessageHeader(from_agent_id="gateway"),
            incoming_meta=meta,
            identity_meta=meta,
            execution_task_id="t2",
            incoming_message_json="{}",
        )
    )
    prompt2, inv2 = _run_turn_input(assembly2, task2)
    sdk_agent.messages.clear()
    res2 = await sdk_agent.invoke_async(prompt2, invocation_state=inv2)
    sum2 = summarize_prompt_cache_checks({"request_state": res2.state})
    assert sum2["diverged_at"] == ["none"], f"Turn 2 after tool call reported false divergence: {sum2}"

    # 3. Late-guidance rerun on Turn 2: fresh prompt with suffix still reports diverged_at=['none'] and keeps Layer 2.
    scripted_phase["mode"] = "turn2_guidance"
    assembly2_guided = executor._append_provider_prompt_suffix(
        assembly2,
        text="Runtime mid-turn requester steering:\nInclude p99.",
        name="late_requester_guidance",
        source="test",
    )
    prompt2_g, inv2_g = _run_turn_input(assembly2_guided, task2)
    sdk_agent.messages.clear()
    res2_g = await sdk_agent.invoke_async(prompt2_g, invocation_state=inv2_g)
    sum2_g = summarize_prompt_cache_checks({"request_state": res2_g.state})
    assert sum2_g["diverged_at"] == ["none"], f"Late guidance diverged: {sum2_g}"

    # 4. Real paused turn + resume via StrandsInterruptedTurnSession / _call_until_guidance_read keeps Layer 2 on pause & resume.
    scripted_phase["mode"] = "pause_trigger"
    tm = TaskManager(db_path=str(tmp_path / "tm_c47.db"))
    now = datetime.now(timezone.utc).isoformat()
    task3 = Task(task_id="t3", task_type=MessageMetaType.REQUEST, problem_statement="Request approval.")
    tm.add_task(task3, MessageHeader(from_agent_id="gateway"), meta, owner_person_id="usr_alice")
    tm.update_main_task_state("t3", ProgressState.IN_PROGRESS, now)
    info3 = tm.get_task_info("t3")
    assembly3 = engine.assemble(
        ContextAssemblyRequest(
            incoming_content=task3,
            incoming_header=MessageHeader(from_agent_id="gateway"),
            incoming_meta=meta,
            identity_meta=meta,
            execution_task_id="t3",
            incoming_message_json="{}",
        )
    )
    prompt3, inv3 = _run_turn_input(assembly3, task3)
    runtime_agent = SimpleNamespace(
        id="lead_1",
        name="Lead",
        team_id="team_1",
        paused=True,
        task_manager=tm,
        mid_turn_steering={"enabled": True},
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(
            pending_proactive_task_steering={},
            processed_task_steering_ids=set(),
        ),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        named_agent_type_queue_map={},
        logger=logging.getLogger("test.c47.resume"),
    )
    sdk_agent.messages.clear()
    with task_work("t3"):
        paused_res = await invoke_with_tool_stop(
            sdk_agent,
            prompt3,
            tool_stop=ToolStop(agent_id="lead_1", task_id="t3"),
            invoke_kwargs={"invocation_state": dict(inv3)},
            callback_handler=lambda **_: None,
            logger=runtime_agent.logger,
        )
    assert paused_res.stop_reason == "interrupt"
    session = StrandsInterruptedTurnSession(
        task_id="t3",
        strands=strands_parts(sdk_agent),
        invoke_kwargs={"invocation_state": dict(inv3)},
        callback_handler=lambda **_: None,
        full_prompt=assembly3.prompt,
        msg_content=info3.task,
        msg_header=info3.header,
        msg_meta=info3.meta,
        created_at=now,
        interrupts=[],
    )
    answers = [{"interruptResponse": {"interruptId": it.id, "response": "approved"}} for it in paused_res.interrupts]
    with task_work("t3"):
        res_resume = await _call_until_guidance_read(
            runtime_agent,
            session,
            answers,
            ToolStop(agent_id="lead_1", task_id="t3"),
        )
    sum_resume = summarize_prompt_cache_checks({"request_state": res_resume.state})
    assert sum_resume["diverged_at"] == ["none"], f"Resumed turn diverged: {sum_resume}"

    # Every single model call across Turn 1 (2 calls), Turn 2, Late Guidance, Pause, and Paused Resume
    # delivered BOTH Layer 1 and Layer 2 in system_prompt_content without mutating sdk_agent.system_prompt.
    assert len(captured_calls) == 6
    expected_sys = [
        {"text": "Layer 1 Static Identity"},
        {"text": assembly1.stable_prompt},
    ]
    for call in captured_calls:
        assert call["system_prompt_content"] == expected_sys, f"Missing Layer 2 on {call['mode']}"
    assert sdk_agent.system_prompt == "Layer 1 Static Identity"

    # 5. Strict within-turn check: mutating a cached message on a tool continuation STILL reports diverged_at='messages'.
    strict_tracker = PrefixDivergenceTracker()
    s1 = PrefixSnapshot(
        model_digest="m",
        tools_digest="t",
        system_digest="s",
        message_digests=("msg0_orig",),
        message_block_digests=(("b0", "b1_orig"),),
        tool_count=1,
        message_count=1,
        cached_last_message_prefix_blocks=1,
        turn_id="t_strict",
        is_tool_continuation=False,
    )
    s2_mutated = PrefixSnapshot(
        model_digest="m",
        tools_digest="t",
        system_digest="s",
        message_digests=("msg0_mutated", "a_tool", "u_tool_res"),
        message_block_digests=(("b0", "b1_mutated"), ("at",), ("ut",)),
        tool_count=1,
        message_count=3,
        cached_last_message_prefix_blocks=None,
        turn_id="t_strict",
        is_tool_continuation=True,
    )
    assert strict_tracker.record_and_compare("k", s1).diverged_at == "none"
    strict_div = strict_tracker.record_and_compare("k", s2_mutated)
    assert strict_div.diverged_at == "messages"
    assert strict_div.diverged_message_index == 0
    assert strict_div.diverged_block_index == 1


@pytest.mark.asyncio
async def test_turn_executor_records_included_task_ids_and_enables_warm_compaction(tmp_path) -> None:
    """Running a turn through LLMTurnExecutor records earlier + current task IDs for warm compaction."""
    import json
    from contextlib import nullcontext
    from strands import Agent
    from strands.models.model import Model

    from custom_agents.context_engine.base import ContextAssemblyRequest
    from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
    from custom_agents.conversation_compaction.base import ConversationCompactionConfig
    from custom_agents.conversation_compaction.llm_compactor import LLMSummarizingConversationCompactor
    from custom_agents.conversation_store import ConversationStore
    from custom_agents.prompt_caching import pop_warm_compaction_prefix
    from custom_agents.sdk.strands.turn import LLMTurnExecutor
    from custom_tools.tool_stop import ToolStop
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType
    from custom_agents._ports import RUNTIME_TRACING_PORT
    from custom_tools.runtime_context import task_work

    store = ConversationStore(db_path=str(tmp_path / "warm_wire.db"), artifacts_dir=tmp_path / "artifacts")
    conv_id = "conv_warm_wire_1"
    store.ensure_thread(
        conversation_id=conv_id,
        team_id="team_1",
        owner_canonical_user_id="usr_alice",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        owner_named_agent_type="TeamLead",
        requester_name="Alice",
        requester_id="usr_alice",
        root_task_id="t1",
    )
    for idx, (tid, req, ans) in enumerate(
        [
            ("t1", "Topic: billing-api\nCheck timeout settings.", "Timeout is 30s."),
            ("t2", "Topic: billing-api\nReview retry limits.", "Retries set to 3."),
        ],
        start=1,
    ):
        store.append_turn(
            conversation_id=conv_id,
            task_id=tid,
            followup_to_task_id=f"t{idx - 1}" if idx > 1 else None,
            owner_agent_id="lead_1",
            requester_name="Alice",
            requester_id="usr_alice",
            correlation_id=f"corr_{tid}",
            problem_text=req,
            task_status="completed",
        )
        store.update_turn_completion(
            task_id=tid,
            task_status="completed",
            final_answer_text=ans,
            turn_summary_text=ans,
        )

    stream_calls: list[str] = []

    class _FakeWarmCapableModel(Model):
        def __init__(self) -> None:
            self.config = {"model_id": "claude-sonnet-4-6"}

        def update_config(self, **model_config: Any) -> None:
            self.config.update(model_config)

        def get_config(self) -> dict[str, Any]:
            return dict(self.config)

        async def stream(
            self,
            messages,
            tool_specs=None,
            system_prompt=None,
            *,
            tool_choice=None,
            system_prompt_content=None,
            **kwargs,
        ):
            is_warm_compaction = bool(messages) and "COMPACTION REQUEST" in str(messages[-1])
            stream_calls.append("warm_compaction" if is_warm_compaction else "live_turn")
            if not is_warm_compaction:
                reply = "Verified billing-api metrics."
                usage = {"inputTokens": 300, "outputTokens": 20, "totalTokens": 320}
            else:
                reply = json.dumps(
                    {
                        "active_topic": "billing-api",
                        "topics": [
                            {
                                "topic_key": "billing-api",
                                "title": "billing-api",
                                "status": "active",
                                "constraints": ["Timeout is 30s", "Retries set to 3"],
                                "current_state": "Metrics verified.",
                                "last_turn_index": 3,
                            }
                        ],
                        "citations": {"turn_indexes": [1, 2, 3], "task_ids": ["t1", "t2", "t3"]},
                    }
                )
                usage = {
                    "inputTokens": 40,
                    "outputTokens": 60,
                    "totalTokens": 340,
                    "cacheReadInputTokens": 240,
                }
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}}
            yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": reply}}}
            yield {"contentBlockStop": {"contentBlockIndex": 0}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": usage, "metrics": {"latencyMs": 12}}}

        async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
            raise AssertionError("Warm compaction should not fall back to cold structured_output")

    fake_model = _FakeWarmCapableModel()
    sdk_agent = Agent(
        model=fake_model,
        system_prompt="Layer 1 Static Identity",
        tools=[],
        callback_handler=None,
    )
    ua_agent = SimpleNamespace(
        id="lead_1",
        team_id="team_1",
        named_agent_type="TeamLead",
        is_team_lead=True,
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        prompt_caching={"enabled": True},
        strands_runtime=SimpleNamespace(strands_agent=sdk_agent),
    )
    tracker = PrefixDivergenceTracker()
    assert register_prompt_cache_middleware(
        sdk_agent,
        agent=ua_agent,
        tracker=tracker,
        scope_secret=b"test-scope-secret-32-bytes-warm!",
        required=True,
    ) is True

    engine = DefaultContextEngine(
        agent_id="lead_1",
        named_agent_type="TeamLead",
        team_id="team_1",
        system_prompt="Layer 1 Static Identity",
        logger=logging.getLogger("test.warm.engine"),
        model=_ApproxCountingModel(),
        task_manager=_DummyTaskManager(),
        conversation_store=store,
        conversation_compactor=None,
        context_window_tokens=16_000,
        reserved_output_tokens=1_000,
        adapters=ContextEngineAdapters(
            build_team_routing_prompt_context=lambda: "Route coding tasks to engineer.",
            build_person_role_context=lambda _meta: "Role: administrator.",
            build_request_time_context=lambda _meta: "2026-12-20T10:00:00Z",
            build_request_conversation_context=lambda _meta, _text: "",
            verified_person_of=lambda _meta: "usr_alice",
        ),
    )

    meta = MessageMeta(
        from_agent_name="Alice",
        conversation_id=conv_id,
        msg_correlation_id="corr_t3",
        requester_type=RequesterType.USER_REQUESTER,
    )
    task3 = Task(task_id="t3", task_type=MessageMetaType.REQUEST, problem_statement="Topic: billing-api\nVerify metrics.")
    context_request = ContextAssemblyRequest(
        incoming_content=task3,
        incoming_header=MessageHeader(from_agent_id="gateway"),
        incoming_meta=meta,
        identity_meta=meta,
        execution_task_id="t3",
        incoming_message_json="{}",
    )
    assembly = engine.assemble(context_request)
    assert assembly.visible_history_task_ids == ("t1", "t2")

    async def _no_wait(*_args, **_kwargs):
        return "ready"

    async def _no_guidance(*_args, **_kwargs):
        return None

    executor = LLMTurnExecutor.__new__(LLMTurnExecutor)
    executor.read_settings = lambda: SimpleNamespace(
        id="lead_1",
        name="Lead",
        named_agent_type="TeamLead",
        is_team_lead=True,
        team_id="team_1",
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
        litellm_api_mode="chat_completions",
        reasoning_effort=None,
        supports_image_input=False,
        otel_enabled=False,
        otel_enable_traces=False,
    )
    executor.model = lambda: sdk_agent
    executor.context = lambda: engine
    executor.debug_dump = lambda: None
    executor.logger = logging.getLogger("test.warm.executor")
    executor.effects = SimpleNamespace(
        wait_for_steering_hold_before_commit=_no_wait,
        raise_if_stop_requested=lambda _tid: None,
        consume_pending_proactive_guidance_message=_no_guidance,
        telemetry_capture_settings=None,
        emit_telemetry_turn=lambda _rec: None,
    )

    async def _no_images(_turn):
        return ([], [])

    executor._direct_images_for_attempt = _no_images
    executor._write_strands_prompt_input_debug_dump = lambda **_kw: None
    executor._emit_turn_telemetry = lambda *_a, **_kw: None

    turn_state = SimpleNamespace(
        task_id="t3",
        active_task_id="t3",
        is_peer_answer_turn=False,
        telemetry_turn_id="turn_t3",
        telemetry_context=None,
        span_attributes={},
        context_request=context_request,
        assembly=assembly,
        full_prompt=assembly.prompt,
        prompt_content=task3,
        msg_meta=meta,
        invoke_kwargs={"invocation_state": {}},
        callback_handler=lambda **_: None,
        tool_stop=ToolStop(agent_id="lead_1", task_id="t3"),
        first_token_tracker=None,
        tool_call_limit_handler=None,
        result=None,
        last_call_invocation_state=None,
        pending_failed_call_telemetry=None,
        failover_occurred=False,
        failover_from_model=None,
        failover_to_model=None,
        failover_reason=None,
    )

    class _NoopTracing:
        def start_runtime_span(self, *_args, **_kwargs):
            return nullcontext()

    pop_warm_compaction_prefix("t3")
    with RUNTIME_TRACING_PORT.override(_NoopTracing()):
        with task_work("t3"):
            await executor._invoke_model(turn_state)

    warm_prefix = pop_warm_compaction_prefix("t3")
    assert warm_prefix is not None
    assert set(warm_prefix["included_task_ids"]) == {"t1", "t2", "t3"}

    # Persist t3 and verify LLMSummarizingConversationCompactor accepts the recorded prefix
    # and executes warm compaction over all three turns.
    store.append_turn(
        conversation_id=conv_id,
        task_id="t3",
        followup_to_task_id="t2",
        owner_agent_id="lead_1",
        requester_name="Alice",
        requester_id="usr_alice",
        correlation_id="corr_t3",
        problem_text=task3.problem_statement,
        task_status="completed",
    )
    store.update_turn_completion(
        task_id="t3",
        task_status="completed",
        final_answer_text="Verified billing-api metrics.",
        turn_summary_text="Verified billing-api metrics.",
    )
    compactor = LLMSummarizingConversationCompactor(
        config=ConversationCompactionConfig(
            default_model_provider="anthropic",
            default_model_id="claude-sonnet-4-6",
            reasoning_effort=None,
            max_recent_turns=0,
            min_batch_turns=1,
            max_active_history_tokens=60,
            target_active_history_tokens=20,
            warm_compaction_enabled=True,
        ),
        summarization_model=fake_model,
    )
    turns = store.get_recent_turns(conv_id, limit=10)
    assert compactor._is_warm_prefix_eligible(warm_prefix, turns=turns) is True
    compact_res = compactor.compact_if_needed(
        store=store,
        conversation_id=conv_id,
        force=True,
        warm_prefix=warm_prefix,
    )
    assert compact_res.compacted is True
    assert compact_res.warm_compaction_used is True
    assert stream_calls == ["live_turn", "warm_compaction"]

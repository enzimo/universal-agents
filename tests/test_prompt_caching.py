"""Deterministic tests for provider prompt caching policy, model scoping, and fallbacks."""

from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import pkgutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import warnings

import pytest
from strands.models.model import CacheConfig
from strands.types.exceptions import (
    ContextWindowOverflowException,
    ModelThrottledException,
)

from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.llm_compactor import (
    LLMSummarizingConversationCompactor,
)
from custom_agents.conversation_summary import (
    ConversationSummaryConfig,
    LLMTurnSummaryGenerator,
)
from custom_agents.person_model_runtime import new_summary_agent
from custom_agents.prompt_caching import (
    PromptCachingPolicy,
    STRANDS_LEARNED_MODEL_ATTRIBUTES,
    build_cache_config,
    clear_missing_scope_key_warnings,
    clear_prompt_cache_scope_key_cache,
    clear_rejected_extended_ttl_routes,
    clone_model_with_cache_config,
    clone_model_without_cache_config,
    compute_prompt_cache_key,
    is_cache_ttl_rejection_error,
    is_extended_ttl_rejected,
    resolve_cache_ttl,
    resolve_upkeep_reasoning_effort,
    stream_with_ttl_fallback,
    sync_learned_model_state,
)
from custom_agents.runtime_model_switch import probe_strands_model, probe_tool_capacity
from custom_agents.strands_model_factory import (
    StrandsModelFactoryConfig,
    build_strands_model,
)
from docker.message_hosts import prepare_message_host_trust
from tests.model_key_support import env_model_keys
from ua_kernel.instance_layout import InstanceLayout
from custom_transport.protocol1.prompt_cache_scope_key import (
    ensure_prompt_cache_scope_key,
    load_prompt_cache_scope_key,
)


SAMPLE_TOOL_SPECS = [
    {
        "name": "zeta_tool",
        "description": "Zeta tool.",
        "inputSchema": {"json": {"type": "object", "properties": {"q": {"type": "string"}}}},
    },
    {
        "name": "alpha_tool",
        "description": "Alpha tool.",
        "inputSchema": {"json": {"type": "object", "properties": {"id": {"type": "string"}}}},
    },
]

TWO_BLOCK_MESSAGES = [
    {
        "role": "user",
        "content": [
            {"text": "Stable team and person context block."},
            {"text": "Dynamic trailing turn block and current request."},
        ],
    }
]


@pytest.fixture(autouse=True)
def _reset_prompt_caching_globals() -> Any:
    clear_rejected_extended_ttl_routes()
    clear_missing_scope_key_warnings()
    clear_prompt_cache_scope_key_cache()
    yield
    clear_rejected_extended_ttl_routes()
    clear_missing_scope_key_warnings()
    clear_prompt_cache_scope_key_cache()


def test_resolve_cache_ttl_auto_explicit_and_one_shot() -> None:
    auto = PromptCachingPolicy(enabled=True, strategy="auto", ttl="auto")
    assert resolve_cache_ttl(auto, is_team_lead=True) == "1h"
    assert resolve_cache_ttl(auto, is_team_lead=True, is_scheduled=True) == "5m"
    assert resolve_cache_ttl(auto, is_team_lead=True, is_background_upkeep=True) == "5m"
    assert resolve_cache_ttl(auto, is_team_lead=False) == "5m"
    assert resolve_cache_ttl(auto, is_team_lead=True, is_one_shot=True) is None

    disabled = PromptCachingPolicy(enabled=False, strategy="auto", ttl="1h")
    assert resolve_cache_ttl(disabled, is_team_lead=True) is None

    explicit_5m = PromptCachingPolicy(enabled=True, strategy="anthropic", ttl="5m")
    assert resolve_cache_ttl(explicit_5m, is_team_lead=True) == "5m"


def test_resolve_upkeep_reasoning_effort_bounds_and_off() -> None:
    low_policy = PromptCachingPolicy(upkeep_reasoning_effort="low")
    medium_policy = PromptCachingPolicy(upkeep_reasoning_effort="medium")
    off_policy = PromptCachingPolicy(upkeep_reasoning_effort="off")

    assert resolve_upkeep_reasoning_effort(low_policy, "high", provider="openai", model_id="gpt-5") == "low"
    assert resolve_upkeep_reasoning_effort(low_policy, "max", provider="openai", model_id="gpt-5") == "low"
    assert resolve_upkeep_reasoning_effort(medium_policy, "high", provider="openai", model_id="gpt-5") == "medium"
    assert resolve_upkeep_reasoning_effort(medium_policy, "low", provider="openai", model_id="gpt-5") == "low"
    assert resolve_upkeep_reasoning_effort(off_policy, "high", provider="openai", model_id="gpt-5") == "high"

    # Unspecified effort only sets an upkeep default on reasoning-effort models.
    assert resolve_upkeep_reasoning_effort(low_policy, None, provider="openai", model_id="gpt-5") == "low"
    assert resolve_upkeep_reasoning_effort(low_policy, None, provider="openai", model_id="gpt-4o-mini") is None
    assert resolve_upkeep_reasoning_effort(off_policy, None, provider="openai", model_id="gpt-5") is None


def test_shared_models_leave_cache_config_unset_by_default() -> None:
    configs = [
        StrandsModelFactoryConfig(
            provider="anthropic",
            model_id="claude-sonnet-4-5-20250929",
            model_keys=env_model_keys("sk-ant-test"),
        ),
        StrandsModelFactoryConfig(
            provider="bedrock",
            model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        ),
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-5",
            model_keys=env_model_keys("sk-openai-test"),
        ),
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-4o",
            model_keys=env_model_keys("sk-openai-test"),
        ),
        StrandsModelFactoryConfig(
            provider="xai",
            model_id="grok-4.5",
            model_keys=env_model_keys("xai-test"),
        ),
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="anthropic/claude-sonnet-4-5-20250929",
        ),
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="openai/gpt-4o",
        ),
        StrandsModelFactoryConfig(
            provider="custom-openai-chat",
            model_id="gpt-4o",
            model_keys=env_model_keys("sk-openai-test"),
        ),
    ]
    for cfg in configs:
        model = build_strands_model(cfg)
        assert model.config.get("cache_config") is None


def test_per_builder_request_formatting_emits_zero_warnings() -> None:
    policy = PromptCachingPolicy(enabled=True, strategy="auto", ttl="auto")
    cache_key = compute_prompt_cache_key(
        team_id="team_alpha",
        verified_person_id="person-42",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        tool_specs=SAMPLE_TOOL_SPECS,
        system_prompt="System instructions.",
        scope_secret=b"test-scope-secret",
    )

    # 1. Anthropic: cache_control on tools, system, and first message block ahead of dynamic tail.
    anthropic_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="anthropic",
            model_id="claude-sonnet-4-5-20250929",
            model_keys=env_model_keys("sk-ant-test"),
        )
    )
    anthropic_cc = build_cache_config(
        provider="anthropic",
        model_id="claude-sonnet-4-5-20250929",
        policy=policy,
        ttl="1h",
        cache_key=cache_key,
        model=anthropic_model,
    )
    assert anthropic_cc == CacheConfig(strategy="auto", ttl="1h")
    from custom_agents.model_keys import _CALL_KEYS, KeySource, ResolvedKey
    from custom_messages.endpoints import EndpointKind
    from model_providers.endpoints import well_known_endpoint

    anthropic_endpoint = well_known_endpoint(EndpointKind.ANTHROPIC)
    token = _CALL_KEYS.set(
        {
            anthropic_endpoint.address: ResolvedKey(
                address=anthropic_endpoint.address,
                value="sk-ant-test",
                source=KeySource.ENVIRONMENT,
                env_var="ANTHROPIC_API_KEY",
            )
        }
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            req = clone_model_with_cache_config(anthropic_model, anthropic_cc).format_request(
                TWO_BLOCK_MESSAGES,
                tool_specs=SAMPLE_TOOL_SPECS,
                system_prompt="System instructions.",
                dynamic_trailing_blocks=1,
            )
    finally:
        _CALL_KEYS.reset(token)
    assert not caught
    assert anthropic_model.config.get("cache_config") is None
    assert req["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert req["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert req["messages"][0]["content"][0]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    assert "cache_control" not in req["messages"][0]["content"][1]

    # 2. Bedrock: cachePoint with ttl on tools, system, and ahead of trailing block.
    bedrock_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="bedrock",
            model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        )
    )
    bedrock_cc = build_cache_config(
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        policy=policy,
        ttl="5m",
        cache_key=cache_key,
        model=bedrock_model,
    )
    assert bedrock_cc == CacheConfig(strategy="auto", ttl="5m")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        req = clone_model_with_cache_config(bedrock_model, bedrock_cc).format_request(
            TWO_BLOCK_MESSAGES,
            tool_specs=SAMPLE_TOOL_SPECS,
            system_prompt="System instructions.",
            system_prompt_content=[{"text": "System instructions."}],
            dynamic_trailing_blocks=1,
        )
    assert not caught
    assert any("cachePoint" in block for block in req["system"])
    assert any("cachePoint" in tool for tool in req["toolConfig"]["tools"])
    user_blocks = req["messages"][0]["content"]
    assert user_blocks[1] == {"cachePoint": {"type": "default", "ttl": "5m"}}
    assert user_blocks[2]["text"].startswith("Dynamic trailing")

    # 3. OpenAI Responses (reasoning adapter and standard adapter) + xAI: cache_key only, ZERO warnings.
    for provider, model_id in [
        ("openai", "gpt-5"),
        ("openai", "gpt-4o"),
        ("xai", "grok-4.5"),
    ]:
        model = build_strands_model(
            StrandsModelFactoryConfig(
                provider=provider,
                model_id=model_id,
                model_keys=env_model_keys("sk-test"),
            )
        )
        cc = build_cache_config(
            provider=provider,
            model_id=model_id,
            policy=policy,
            ttl="1h",
            cache_key=cache_key,
            model=model,
        )
        assert cc == CacheConfig(cache_key=cache_key)
        assert cc.ttl is None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            req = clone_model_with_cache_config(model, cc)._format_request(
                TWO_BLOCK_MESSAGES,
                tool_specs=SAMPLE_TOOL_SPECS,
                system_prompt="System instructions.",
                dynamic_trailing_blocks=1,
            )
        assert not caught, f"Unexpected warnings for {provider}/{model_id}: {[str(w.message) for w in caught]}"
        assert req["prompt_cache_key"] == cache_key
        assert "prompt_cache_retention" not in req

    # 4. OpenAI Chat Completions fallback: cache_key only, ZERO warnings.
    chat_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="custom-openai-chat",
            model_id="gpt-4o",
            model_keys=env_model_keys("sk-test"),
        )
    )
    chat_cc = build_cache_config(
        provider="custom-openai-chat",
        model_id="gpt-4o",
        policy=policy,
        ttl="1h",
        cache_key=cache_key,
        model=chat_model,
    )
    assert chat_cc == CacheConfig(cache_key=cache_key)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        req = clone_model_with_cache_config(chat_model, chat_cc).format_request(
            TWO_BLOCK_MESSAGES,
            tool_specs=SAMPLE_TOOL_SPECS,
            system_prompt="System instructions.",
        )
    assert not caught
    assert req["prompt_cache_key"] == cache_key

    # 5. LiteLLM Claude route: cache_control on tools, system, and first message block, ZERO warnings.
    litellm_claude = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="anthropic/claude-sonnet-4-5-20250929",
        )
    )
    litellm_claude_cc = build_cache_config(
        provider="litellm",
        model_id="anthropic/claude-sonnet-4-5-20250929",
        policy=policy,
        ttl="1h",
        cache_key=cache_key,
        model=litellm_claude,
    )
    assert litellm_claude_cc == CacheConfig(strategy="auto", ttl="1h")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        req = clone_model_with_cache_config(litellm_claude, litellm_claude_cc).format_request(
            TWO_BLOCK_MESSAGES,
            tool_specs=SAMPLE_TOOL_SPECS,
            system_prompt="System instructions.",
            dynamic_trailing_blocks=1,
        )
    assert not caught
    assert req["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert req["messages"][0]["content"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    assert req["messages"][1]["content"][0]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }
    assert "cache_control" not in req["messages"][1]["content"][1]
    assert "prompt_cache_key" not in req

    # 6. LiteLLM OpenAI route: prompt_cache_key only, ZERO warnings.
    litellm_openai = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="openai/gpt-4o",
        )
    )
    litellm_openai_cc = build_cache_config(
        provider="litellm",
        model_id="openai/gpt-4o",
        policy=policy,
        ttl="1h",
        cache_key=cache_key,
        model=litellm_openai,
    )
    assert litellm_openai_cc == CacheConfig(cache_key=cache_key)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        req = clone_model_with_cache_config(litellm_openai, litellm_openai_cc).format_request(
            TWO_BLOCK_MESSAGES,
            tool_specs=SAMPLE_TOOL_SPECS,
            system_prompt="System instructions.",
        )
    assert not caught
    assert req["prompt_cache_key"] == cache_key

    # 7. LiteLLM Gemini route: None (no cache points or prompt_cache_key warning).
    litellm_gemini = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="gemini/gemini-2.5-pro",
        )
    )
    assert (
        build_cache_config(
            provider="litellm",
            model_id="gemini/gemini-2.5-pro",
            policy=policy,
            ttl="1h",
            cache_key=cache_key,
            model=litellm_gemini,
        )
        is None
    )


@pytest.mark.asyncio
async def test_concurrent_cloned_streams_isolate_cache_config_and_survive_cancellation() -> None:
    """Two concurrent lanes sharing one wrapped model see independent CacheConfigs with no mutation."""

    from custom_agents.model_keys import bind_model_keys
    from custom_agents.model_stream_watchdog import ModelStreamLimits, guard_model_stream
    from custom_messages.endpoints import EndpointKind
    from model_providers.endpoints import well_known_endpoint

    observed: list[tuple[str, CacheConfig | None]] = []
    started_both = asyncio.Event()
    started_count = 0

    class FakeModel:
        def __init__(self) -> None:
            self.config: dict[str, Any] = {"model_id": "fake-model"}

        def get_config(self) -> dict[str, Any]:
            return self.config

        async def stream(self, messages: Any, **kwargs: Any) -> Any:
            nonlocal started_count
            lane = str(messages[0]["content"][0]["text"])
            cc = self.config.get("cache_config")
            observed.append((f"{lane}:start", cc))
            started_count += 1
            if started_count == 2:
                started_both.set()
            await started_both.wait()
            yield {"contentBlockDelta": {"delta": {"text": f"{lane}:{getattr(cc, 'cache_key', None)}"}}}
            await asyncio.sleep(0.05)
            observed.append((f"{lane}:end", self.config.get("cache_config")))
            yield {"messageStop": {"stopReason": "end_turn"}}

    shared = guard_model_stream(
        bind_model_keys(
            FakeModel(),
            well_known_endpoint(EndpointKind.OPENAI),
            env_model_keys("sk-concurrent-test", env_var="OPENAI_API_KEY"),
            provider="openai",
            model_id="fake-model",
        ),
        ModelStreamLimits(idle_timeout_seconds=10.0, call_timeout_seconds=30.0),
    )
    assert shared.config.get("cache_config") is None

    cc_a = CacheConfig(cache_key="ua-lane-a")
    cc_b = CacheConfig(cache_key="ua-lane-b")

    async def run_lane_a() -> list[dict[str, Any]]:
        cloned = clone_model_with_cache_config(shared, cc_a)
        events = []
        async for event in cloned.stream([{"role": "user", "content": [{"text": "lane-a"}]}]):
            events.append(event)
        return events

    async def run_lane_b_then_cancel() -> None:
        cloned = clone_model_with_cache_config(shared, cc_b)
        stream = cloned.stream([{"role": "user", "content": [{"text": "lane-b"}]}])
        first = await anext(stream)
        assert first["contentBlockDelta"]["delta"]["text"] == "lane-b:ua-lane-b"
        await stream.aclose()

    events_a, _ = await asyncio.gather(run_lane_a(), run_lane_b_then_cancel())
    assert events_a[0]["contentBlockDelta"]["delta"]["text"] == "lane-a:ua-lane-a"
    assert shared.config.get("cache_config") is None
    assert ("lane-a:start", cc_a) in observed
    assert ("lane-a:end", cc_a) in observed
    assert ("lane-b:start", cc_b) in observed


def test_scope_key_file_generation_consistency_system_scope_and_missing_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    layout = InstanceLayout(tmp_path / "inst")
    prepare_message_host_trust(layout, partitions=4)

    scope_key_path = layout.trust_prompt_cache_scope_key_path
    assert scope_key_path.exists()
    assert stat.S_IMODE(scope_key_path.stat().st_mode) == 0o600
    assert scope_key_path != layout.trust_delivery_ref_key_path
    # Write-once: calling ensure again is a no-op and preserves key bytes.
    original_key = load_prompt_cache_scope_key(layout)
    assert original_key is not None
    assert ensure_prompt_cache_scope_key(layout) is False
    assert load_prompt_cache_scope_key(layout) == original_key

    # Two independent loads of the same key file yield identical keys; tool order does not change key.
    layout_second_load = InstanceLayout(tmp_path / "inst")
    key_1 = compute_prompt_cache_key(
        team_id="team_secret_name",
        verified_person_id="person-alice-123",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        tool_specs=SAMPLE_TOOL_SPECS,
        system_prompt="Prompt body",
        layout=layout,
    )
    key_2 = compute_prompt_cache_key(
        team_id="team_secret_name",
        verified_person_id="person-alice-123",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        tool_specs=list(reversed(SAMPLE_TOOL_SPECS)),
        system_prompt="Prompt body",
        layout=layout_second_load,
    )
    assert key_1 == key_2
    assert len(key_1) == 36
    assert key_1.startswith("ua-")
    assert "alice" not in key_1.lower()
    assert "team_secret_name" not in key_1

    # Explicit 'system' scope when verified_person_id is None differs from person scope (even literal 'system').
    system_key = compute_prompt_cache_key(
        team_id="team_secret_name",
        verified_person_id=None,
        agent_type="TeamArchitect",
        model_id="gpt-5",
        tool_specs=SAMPLE_TOOL_SPECS,
        system_prompt="Prompt body",
        layout=layout,
    )
    literal_system_person_key = compute_prompt_cache_key(
        team_id="team_secret_name",
        verified_person_id="system",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        tool_specs=SAMPLE_TOOL_SPECS,
        system_prompt="Prompt body",
        layout=layout,
    )
    assert system_key != key_1
    assert system_key != literal_system_person_key
    # Same prefix hash, different scope hash.
    assert system_key.split("-")[2] == key_1.split("-")[2]
    assert system_key.split("-")[1] != key_1.split("-")[1]

    # Missing key file logs event=prompt_cache_scope_key_missing once and omits person id.
    missing_layout = InstanceLayout(tmp_path / "no-key-inst")
    caplog.set_level(logging.WARNING)
    fallback_alice = compute_prompt_cache_key(
        team_id="team_x",
        verified_person_id="person-alice",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        tool_specs=SAMPLE_TOOL_SPECS,
        system_prompt="Prompt body",
        layout=missing_layout,
    )
    fallback_bob = compute_prompt_cache_key(
        team_id="team_x",
        verified_person_id="person-bob",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        tool_specs=SAMPLE_TOOL_SPECS,
        system_prompt="Prompt body",
        layout=missing_layout,
    )
    assert fallback_alice == fallback_bob
    warnings_logged = [
        rec for rec in caplog.records if "event=prompt_cache_scope_key_missing" in rec.getMessage()
    ]
    assert len(warnings_logged) == 1


@pytest.mark.asyncio
async def test_ttl_rejection_fallback_retries_once_and_memoizes_route(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FakeValidationError(Exception):
        status_code = 400

    seen_ttls: list[str | None] = []

    async def fake_stream(cc: CacheConfig | None) -> Any:
        seen_ttls.append(cc.ttl if cc is not None else None)
        if cc is not None and cc.ttl == "1h":
            raise FakeValidationError("ValidationException: cachePoint ttl '1h' is unsupported on this model")
        yield {"contentBlockDelta": {"delta": {"text": "ok"}}}

    caplog.set_level(logging.WARNING)
    events = [
        event
        async for event in stream_with_ttl_fallback(
            fake_stream,
            provider="bedrock",
            model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            cache_config=CacheConfig(strategy="auto", ttl="1h"),
        )
    ]
    assert events == [{"contentBlockDelta": {"delta": {"text": "ok"}}}]
    assert seen_ttls == ["1h", "5m"]
    assert is_extended_ttl_rejected("bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    assert any("event=prompt_cache_ttl_rejected" in rec.getMessage() for rec in caplog.records)

    # Subsequent calls immediately resolve to 5m without retrying 1h.
    policy = PromptCachingPolicy(enabled=True, strategy="auto", ttl="auto")
    assert (
        resolve_cache_ttl(
            policy,
            is_team_lead=True,
            provider="bedrock",
            model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        )
        == "5m"
    )
    assert build_cache_config(
        provider="bedrock",
        model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        policy=policy,
        ttl="1h",
    ) == CacheConfig(strategy="auto", ttl="5m")

    # Never retries after stream output has already started.
    async def fails_after_first_chunk(cc: CacheConfig | None) -> Any:
        yield {"contentBlockDelta": {"delta": {"text": "partial"}}}
        raise FakeValidationError("ValidationException: cachePoint ttl '1h' invalid")

    received = []
    with pytest.raises(FakeValidationError):
        async for event in stream_with_ttl_fallback(
            fails_after_first_chunk,
            provider="anthropic",
            model_id="claude-sonnet-4-5-20250929",
            cache_config=CacheConfig(strategy="auto", ttl="1h"),
        ):
            received.append(event)
    assert len(received) == 1
    assert not is_extended_ttl_rejected("anthropic", "claude-sonnet-4-5-20250929")


def test_one_shot_agents_strip_cache_config_and_upkeep_models_bound_reasoning() -> None:
    cached_model = clone_model_with_cache_config(
        build_strands_model(
            StrandsModelFactoryConfig(
                provider="anthropic",
                model_id="claude-sonnet-4-5-20250929",
                model_keys=env_model_keys("sk-ant-test"),
            )
        ),
        CacheConfig(strategy="auto", ttl="1h"),
    )
    assert cached_model.config.get("cache_config") is not None

    # Summary agent strips cache_config without mutating the input model.
    summary_agent = new_summary_agent(cached_model, system_prompt="Summarize.")
    assert summary_agent.model.config.get("cache_config") is None
    assert cached_model.config.get("cache_config") == CacheConfig(strategy="auto", ttl="1h")

    # clone_model_without_cache_config is idempotent on uncached models.
    uncached = clone_model_without_cache_config(cached_model)
    assert uncached.config.get("cache_config") is None
    assert clone_model_without_cache_config(uncached) is uncached

    # Compactor and turn-summary builders apply bounded upkeep reasoning effort and keep caching off.
    compactor = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            default_model_provider="openai",
            default_model_id="gpt-5",
            reasoning_effort="high",
            prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
        )
    )
    assert compactor._summarization_model is not None
    assert compactor._summarization_model.config.get("cache_config") is None
    assert compactor._summarization_model.config["params"]["reasoning"]["effort"] == "low"

    summarizer = LLMTurnSummaryGenerator(
        ConversationSummaryConfig(
            default_model_provider="openai",
            default_model_id="gpt-5",
            reasoning_effort="high",
            prompt_caching={"enabled": True, "upkeep_reasoning_effort": "medium"},
        )
    )
    assert summarizer._summarization_model is not None
    assert summarizer._summarization_model.config.get("cache_config") is None
    assert summarizer._summarization_model.config["params"]["reasoning"]["effort"] == "medium"

    # Probe helpers strip cache_config before streaming.
    seen_probe_cache_configs: list[Any] = []

    class FakeProbeModel:
        def __init__(self) -> None:
            self.config: dict[str, Any] = {
                "model_id": "fake-probe",
                "cache_config": CacheConfig(strategy="auto", ttl="1h"),
            }

        def get_config(self) -> dict[str, Any]:
            return dict(self.config)

        async def stream(self, messages: Any, **kwargs: Any) -> Any:
            seen_probe_cache_configs.append(self.config.get("cache_config"))
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": "OK"}}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    fake_probe = FakeProbeModel()
    probe_tool_capacity(fake_probe, tool_count=2, timeout_seconds=5.0)
    assert seen_probe_cache_configs == [None]
    assert fake_probe.config["cache_config"] == CacheConfig(strategy="auto", ttl="1h")

    # probe_strands_model also strips cache_config from a cached model.
    from strands.models.model import Model

    seen_model_probe_configs: list[Any] = []

    class FakeStructuredProbeModel(Model):
        def __init__(self) -> None:
            self.config: dict[str, Any] = {
                "model_id": "fake-structured-probe",
                "cache_config": CacheConfig(strategy="auto", ttl="1h"),
            }

        def update_config(self, **model_config: Any) -> None:
            self.config.update(model_config)

        def get_config(self) -> dict[str, Any]:
            return dict(self.config)

        async def stream(
            self,
            messages: Any,
            tool_specs: Any = None,
            system_prompt: Any = None,
            **kwargs: Any,
        ) -> Any:
            seen_model_probe_configs.append(self.config.get("cache_config"))
            tool_name = tool_specs[0]["name"] if tool_specs else "ModelSwitchProbeOutput"
            yield {"messageStart": {"role": "assistant"}}
            yield {
                "contentBlockStart": {
                    "start": {"toolUse": {"toolUseId": "t1", "name": tool_name}}
                }
            }
            yield {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '{"status": "ok"}'}}
                }
            }
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}

        async def structured_output(self, output_model: Any, prompt: Any, system_prompt: Any = None, **kwargs: Any) -> Any:
            seen_model_probe_configs.append(self.config.get("cache_config"))
            yield {"output": output_model(status="ok")}

    fake_structured_probe = FakeStructuredProbeModel()
    probe_result = probe_strands_model(fake_structured_probe, timeout_seconds=5.0)
    assert probe_result["status"] == "passed"
    assert seen_model_probe_configs == [None]
    assert fake_structured_probe.config["cache_config"] == CacheConfig(
        strategy="auto", ttl="1h"
    )


def test_skill_semantic_review_strips_cache_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """skill_semantic_review._invoke_model passes an uncached model copy to its one-shot Agent."""

    from custom_agents import skill_semantic_review

    captured_models: list[Any] = []

    class FakeAgent:
        def __init__(self, *, model: Any, **kwargs: Any) -> None:
            captured_models.append(model)

        async def invoke_async(self, prompt: str, **kwargs: Any) -> Any:
            return type(
                "Result",
                (),
                {
                    "stop_reason": "end_turn",
                    "structured_output": skill_semantic_review.SemanticDecision(
                        complete=True,
                        inspected_files=["SKILL.md"],
                        findings=[],
                        summary="Safe.",
                    ),
                },
            )()

    class FakeDispatch:
        def run_on_turn_loop(self, agent: Any, coro: Any, *, name: str) -> Any:
            return asyncio.run(coro)

    monkeypatch.setattr("strands.Agent", FakeAgent)
    monkeypatch.setattr(
        skill_semantic_review,
        "TURN_LOOP_DISPATCH_PORT",
        SimpleNamespace(require=lambda: FakeDispatch()),
    )

    cached_model = clone_model_with_cache_config(
        build_strands_model(
            StrandsModelFactoryConfig(
                provider="anthropic",
                model_id="claude-sonnet-4-5-20250929",
                model_keys=env_model_keys("sk-ant-test"),
            )
        ),
        CacheConfig(strategy="auto", ttl="1h"),
    )
    decision = skill_semantic_review._invoke_model(object(), cached_model, "{}")
    assert decision.complete is True
    assert len(captured_models) == 1
    assert captured_models[0].config.get("cache_config") is None
    assert cached_model.config.get("cache_config") == CacheConfig(strategy="auto", ttl="1h")


@pytest.mark.asyncio
async def test_openai_reasoning_responses_stream_forwards_agent_metadata_and_dynamic_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAIReasoningResponsesModel.stream forwards agent_metadata and dynamic_trailing_blocks."""

    from strands.agent.agent_metadata import AgentMetadata

    from custom_agents.openai_reasoning_responses_model import (
        OpenAIReasoningResponsesModel,
    )

    captured_requests: list[dict[str, Any]] = []

    class FakeResponses:
        async def create(self, **kwargs: Any) -> Any:
            captured_requests.append(dict(kwargs))

            async def _events() -> Any:
                yield type("Evt", (), {"type": "response.output_text.delta", "delta": "hi"})()
                yield type("Evt", (), {"type": "response.completed", "response": None})()

            return _events()

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = FakeResponses()

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

    monkeypatch.setattr("openai.AsyncOpenAI", FakeClient)

    model = OpenAIReasoningResponsesModel(
        client_args={"api_key": "sk-test"},
        model_id="gpt-5",
        stateful=False,
        use_native_token_count=False,
    )
    scoped = clone_model_with_cache_config(model, CacheConfig())
    events = [
        event
        async for event in scoped.stream(
            TWO_BLOCK_MESSAGES,
            system_prompt="System.",
            agent_metadata=AgentMetadata(session_id="sess-99"),
            dynamic_trailing_blocks=1,
        )
    ]
    assert events
    assert len(captured_requests) == 1
    assert captured_requests[0]["prompt_cache_key"] == "strands-sess-99"
    assert model.config.get("cache_config") is None


def test_universal_agent_configure_model_for_profile_bounds_mem_review_reasoning() -> None:
    """MemReviewAgent caps reasoning_effort via upkeep_reasoning_effort; interactive agents do not."""

    from custom_agents.model_runtime_profile import RuntimeLLMProfile
    from custom_agents.strands_agent import UniversalAgent

    request_settings = {
        "temperature": None,
        "max_output_tokens": None,
        "stream": None,
        "request_timeout_seconds": None,
        "stream_idle_timeout_seconds": 300.0,
        "model_call_timeout_seconds": 1800.0,
        "reasoning_trace_retention_messages": None,
        "litellm_api_base": None,
        "openai_codex": None,
        "xai_oauth": None,
    }
    profile = RuntimeLLMProfile(
        provider="openai",
        model_id="gpt-5",
        reasoning_effort="high",
        context_window_tokens=128000,
    )

    mem_review = SimpleNamespace(
        named_agent_type="MemReviewAgent",
        prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
    )
    capped_model = UniversalAgent.configure_model_for_profile(
        mem_review, profile, request_settings=request_settings
    )
    assert capped_model.config["params"]["reasoning"]["effort"] == "low"
    assert capped_model.config.get("cache_config") is None

    mem_review_off = SimpleNamespace(
        named_agent_type="MemReviewAgent",
        prompt_caching={"enabled": True, "upkeep_reasoning_effort": "off"},
    )
    uncapped_model = UniversalAgent.configure_model_for_profile(
        mem_review_off, profile, request_settings=request_settings
    )
    assert uncapped_model.config["params"]["reasoning"]["effort"] == "high"

    lead = SimpleNamespace(
        named_agent_type="TeamArchitect",
        prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
    )
    lead_model = UniversalAgent.configure_model_for_profile(
        lead, profile, request_settings=request_settings
    )
    assert lead_model.config["params"]["reasoning"]["effort"] == "high"


def test_upkeep_models_do_not_inherit_main_reasoning_effort_onto_different_models() -> None:
    """Separate compaction/summary models do not receive the main model's reasoning effort."""

    # Compactor: main openai/gpt-5 'high' with compaction model openai/gpt-4o-mini -> no reasoning param.
    compactor_non_reasoning = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            default_model_provider="openai",
            default_model_id="gpt-5",
            compaction_model_provider="openai",
            compaction_model_id="gpt-4o-mini",
            reasoning_effort="high",
            prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
        )
    )
    assert compactor_non_reasoning._summarization_model is not None
    non_reasoning_params = compactor_non_reasoning._summarization_model.config.get("params") or {}
    assert "reasoning" not in non_reasoning_params
    assert "reasoning_effort" not in non_reasoning_params

    # Compactor: main openai/gpt-5 'high' with compaction model openai/gpt-5-mini -> capped to 'low'.
    compactor_reasoning = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            default_model_provider="openai",
            default_model_id="gpt-5",
            compaction_model_provider="openai",
            compaction_model_id="gpt-5-mini",
            reasoning_effort="high",
            prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
        )
    )
    assert compactor_reasoning._summarization_model is not None
    assert compactor_reasoning._summarization_model.config["params"]["reasoning"]["effort"] == "low"

    # Turn summary: main openai/gpt-5 'high' with summary model openai/gpt-4o-mini -> no reasoning param.
    summary_non_reasoning = LLMTurnSummaryGenerator(
        ConversationSummaryConfig(
            default_model_provider="openai",
            default_model_id="gpt-5",
            summary_model_provider="openai",
            summary_model_id="gpt-4o-mini",
            reasoning_effort="high",
            prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
        )
    )
    assert summary_non_reasoning._summarization_model is not None
    summary_nr_params = summary_non_reasoning._summarization_model.config.get("params") or {}
    assert "reasoning" not in summary_nr_params
    assert "reasoning_effort" not in summary_nr_params

    # Turn summary: main openai/gpt-5 'high' with summary model openai/gpt-5-mini -> capped to 'low'.
    summary_reasoning = LLMTurnSummaryGenerator(
        ConversationSummaryConfig(
            default_model_provider="openai",
            default_model_id="gpt-5",
            summary_model_provider="openai",
            summary_model_id="gpt-5-mini",
            reasoning_effort="high",
            prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
        )
    )
    assert summary_reasoning._summarization_model is not None
    assert summary_reasoning._summarization_model.config["params"]["reasoning"]["effort"] == "low"

    # Turn summary: LiteLLM Claude summary model gets no reasoning_effort alongside temperature=0.0.
    summary_litellm_claude = LLMTurnSummaryGenerator(
        ConversationSummaryConfig(
            default_model_provider="openai",
            default_model_id="gpt-5",
            summary_model_provider="litellm",
            summary_model_id="anthropic/claude-haiku-4-5",
            reasoning_effort="medium",
            temperature=0.0,
            prompt_caching={"enabled": True, "upkeep_reasoning_effort": "low"},
        )
    )
    assert summary_litellm_claude._summarization_model is not None
    claude_params = summary_litellm_claude._summarization_model.config.get("params") or {}
    assert claude_params.get("temperature") == 0.0
    assert "reasoning_effort" not in claude_params
    assert "reasoning" not in claude_params


def test_strands_models_learned_attributes_guard() -> None:
    """Fail if a Strands upgrade adds a self._x assignment outside __init__ missing from sync list."""

    import strands.models
    from custom_agents import (
        openai_reasoning_responses_model,
        reasoning_litellm_model,
    )

    modules: list[Any] = [reasoning_litellm_model, openai_reasoning_responses_model]
    for modinfo in pkgutil.walk_packages(
        strands.models.__path__, strands.models.__name__ + "."
    ):
        try:
            modules.append(__import__(modinfo.name, fromlist=["*"]))
        except Exception:
            continue

    discovered: set[str] = set()
    for mod in modules:
        try:
            source = inspect.getsource(mod)
        except (OSError, TypeError):
            continue
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if (
                    isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name != "__init__"
                ):
                    for sub in ast.walk(item):
                        if isinstance(sub, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                            targets = (
                                sub.targets
                                if isinstance(sub, ast.Assign)
                                else [sub.target]
                            )
                            for target in targets:
                                if (
                                    isinstance(target, ast.Attribute)
                                    and isinstance(target.value, ast.Name)
                                    and target.value.id == "self"
                                    and target.attr.startswith("_")
                                ):
                                    discovered.add(target.attr)

    missing = discovered - set(STRANDS_LEARNED_MODEL_ATTRIBUTES)
    assert not missing, (
        "Add newly discovered Strands runtime-learned model attributes to "
        f"STRANDS_LEARNED_MODEL_ATTRIBUTES: {sorted(missing)}"
    )


@pytest.mark.asyncio
async def test_sync_learned_model_state_preserves_bedrock_streaming_fallback() -> None:
    """A Bedrock streaming-tool-use fallback learned on a scoped clone carries onto later clones."""

    from botocore.exceptions import ClientError

    shared_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="bedrock",
            model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        )
    )
    calls: list[str] = []

    class FakeBedrockClient:
        def converse_stream(self, **kwargs: Any) -> Any:
            calls.append("converse_stream")
            raise ClientError(
                {
                    "Error": {
                        "Code": "ValidationException",
                        "Message": "This model doesn't support tool use in streaming mode",
                    }
                },
                "ConverseStream",
            )

        def converse(self, **kwargs: Any) -> dict[str, Any]:
            calls.append("converse")
            return {
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12},
                "metrics": {"latencyMs": 1},
            }

    shared_model.client = FakeBedrockClient()
    cache_cfg = CacheConfig(strategy="auto", ttl="5m")

    # First scoped call discovers streaming tool use is unsupported and falls back to converse.
    clone_1 = clone_model_with_cache_config(shared_model, cache_cfg)
    try:
        events_1 = [
            ev
            async for ev in clone_1.stream(
                TWO_BLOCK_MESSAGES,
                tool_specs=SAMPLE_TOOL_SPECS,
                system_prompt="System.",
            )
        ]
    finally:
        sync_learned_model_state(clone_1, shared_model)

    assert events_1
    assert calls == ["converse_stream", "converse"]
    assert shared_model.config.get("cache_config") is None

    # Second scoped call on a fresh clone skips converse_stream and calls converse directly.
    clone_2 = clone_model_with_cache_config(shared_model, cache_cfg)
    try:
        events_2 = [
            ev
            async for ev in clone_2.stream(
                TWO_BLOCK_MESSAGES,
                tool_specs=SAMPLE_TOOL_SPECS,
                system_prompt="System.",
            )
        ]
    finally:
        sync_learned_model_state(clone_2, shared_model)

    assert events_2
    assert calls == ["converse_stream", "converse", "converse"]


def test_docker_message_hosts_import_does_not_load_strands() -> None:
    """Importing the launcher's message-host helper does not pull in strands, boto3, or the model factory."""

    probe = (
        "import sys, docker.message_hosts; "
        "loaded = [m for m in ('strands', 'boto3', 'custom_agents.strands_model_factory') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_scope_key_load_caches_loaded_and_missing_state_and_enforces_private_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Scope keys cache loaded/missing state, tighten trust dir to 0700, reject symlinks/0644, and repair damaged files."""
    import custom_transport.protocol1.prompt_cache_scope_key as scope_key_mod
    from custom_transport.protocol1.private_files import TEMPORARY_PREFIX

    layout = InstanceLayout(tmp_path / "cached-key-inst")
    key_path = layout.trust_prompt_cache_scope_key_path
    real_read_private = scope_key_mod.read_private_file
    read_count = 0

    def counting_read_private(path: Path) -> bytes:
        nonlocal read_count
        if path == key_path:
            read_count += 1
        return real_read_private(path)

    monkeypatch.setattr(scope_key_mod, "read_private_file", counting_read_private)

    # While missing, disk is probed once and the missing state is cached across calls.
    fallback_1 = compute_prompt_cache_key(
        team_id="team_alpha",
        verified_person_id="person-1",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        layout=layout,
    )
    fallback_2 = compute_prompt_cache_key(
        team_id="team_alpha",
        verified_person_id="person-1",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        layout=layout,
    )
    assert fallback_1 == fallback_2
    assert read_count == 1

    # Creating the key tightens an overly open trust dir to 0700; clearing cache reloads it once.
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.chmod(0o755)
    assert ensure_prompt_cache_scope_key(layout) is True
    assert stat.S_IMODE(key_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
    assert not [name for name in key_path.parent.iterdir() if name.name.startswith(TEMPORARY_PREFIX)]

    clear_prompt_cache_scope_key_cache()
    first = compute_prompt_cache_key(
        team_id="team_alpha",
        verified_person_id="person-1",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        layout=layout,
    )
    second = compute_prompt_cache_key(
        team_id="team_alpha",
        verified_person_id="person-1",
        agent_type="TeamArchitect",
        model_id="gpt-5",
        layout=layout,
    )
    assert first == second
    assert first != fallback_1
    assert read_count == 2  # one read while missing, one read after cache clear

    # Permissive file mode (0644) is refused by load_prompt_cache_scope_key.
    clear_prompt_cache_scope_key_cache()
    key_path.chmod(0o644)
    with caplog.at_level(logging.WARNING):
        assert load_prompt_cache_scope_key(layout) is None
    assert "event=prompt_cache_scope_key_unsafe_path" in caplog.text

    # Damaged/truncated regular file is replaced atomically by ensure_prompt_cache_scope_key.
    clear_prompt_cache_scope_key_cache()
    key_path.chmod(0o600)
    key_path.write_text("{truncated", encoding="utf-8")
    assert load_prompt_cache_scope_key(layout) is None
    with caplog.at_level(logging.WARNING):
        assert ensure_prompt_cache_scope_key(layout) is True
    assert "event=prompt_cache_scope_key_damaged_replaced" in caplog.text
    repaired = load_prompt_cache_scope_key(layout)
    assert repaired is not None and len(repaired) >= 16
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600

    # Symlink key file is never followed or overwritten.
    symlink_layout = InstanceLayout(tmp_path / "symlink-key-inst")
    symlink_layout.trust_prompt_cache_scope_key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    outside_target = tmp_path / "outside_secret.json"
    outside_target.write_text('{"version":1,"key":"outside-do-not-read"}\n', encoding="utf-8")
    outside_target.chmod(0o600)
    symlink_layout.trust_prompt_cache_scope_key_path.symlink_to(outside_target)
    assert load_prompt_cache_scope_key(symlink_layout) is None
    assert ensure_prompt_cache_scope_key(symlink_layout) is False
    assert outside_target.read_text(encoding="utf-8") == '{"version":1,"key":"outside-do-not-read"}\n'


def test_ttl_rejection_error_excludes_throttles_overflows_and_unrelated_substrings() -> None:
    """Throttle/overflow exceptions and words merely containing 'ttl' are never treated as TTL rejections."""

    class Fake400(Exception):
        status_code = 400

    assert not is_cache_ttl_rejection_error(
        ModelThrottledException("Request throttled: unexpected burst, please retry")
    )
    assert not is_cache_ttl_rejection_error(
        ContextWindowOverflowException("Context window ttl validation error: invalid input")
    )
    assert not is_cache_ttl_rejection_error(
        Fake400("Bad request: title field is a little too long and not allowed")
    )
    assert is_cache_ttl_rejection_error(
        Fake400("ValidationException: cache_control.ttl '1h' is not supported")
    )
    assert is_cache_ttl_rejection_error(
        Fake400("ValidationException: invalid cachePoint ttl")
    )


def test_deepseek_gateway_routes_excluded_from_cache_points_and_skip_cache_point_blocks() -> None:
    """Gateway-aliased DeepSeek routes never get cache-point configs and defensively skip cachePoint blocks."""
    from custom_agents.prompt_caching import PromptCachingPolicy
    from custom_agents.reasoning_litellm_model import ReasoningAwareLiteLLMModel

    policy = PromptCachingPolicy(enabled=True, strategy="anthropic", ttl="5m")
    for model_id in ("openrouter/deepseek-r1", "litellm_proxy/deepseek-reasoner"):
        model = ReasoningAwareLiteLLMModel(model_id=model_id)
        cfg = build_cache_config(
            provider="litellm",
            model_id=model_id,
            policy=policy,
            ttl="5m",
            cache_key="ua-scope1234567890-prefix1234567890",
            model=model,
        )
        assert cfg is None or (cfg.strategy != "anthropic" and cfg.ttl is None)

        # Even if a caller manually passes cachePoint blocks alongside reasoningContent, formatting succeeds.
        formatted = model.format_request_messages(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"text": "Solve this."},
                        {"cachePoint": {"type": "default"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"reasoningContent": {"reasoningText": {"text": "Thinking step."}}},
                        {"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {}}},
                        {"cachePoint": {"type": "default"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"toolResult": {"toolUseId": "t1", "status": "success", "content": [{"text": "ok"}]}},
                        {"cachePoint": {"type": "default"}},
                    ],
                },
            ],
            system_prompt="System prompt.",
        )
        assistant_msgs = [m for m in formatted if m.get("role") == "assistant"]
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0]["reasoning_content"] == "Thinking step."
        assert assistant_msgs[0]["tool_calls"][0]["id"] == "t1"


def test_litellm_responses_mode_cache_config_and_non_deepseek_reasoning_plus_cache_point() -> None:
    """Direct assertions for litellm responses CacheConfig and non-DeepSeek reasoningContent+cachePoint formatting."""
    from custom_agents.prompt_caching import PromptCachingPolicy
    from custom_agents.reasoning_litellm_model import ReasoningAwareLiteLLMModel
    from custom_agents.strands_model_factory import build_strands_model

    # 1. LiteLLM responses mode receives cache_key only (no Claude TTL/strategy) and wires prompt_cache_key.
    cache_key = "ua-0123456789abcdef-fedcba9876543210"
    cfg = build_cache_config(
        provider="litellm",
        model_id="openai/gpt-5.4",
        litellm_api_mode="responses",
        policy=PromptCachingPolicy(enabled=True, strategy="anthropic", ttl="1h"),
        ttl="1h",
        cache_key=cache_key,
    )
    assert cfg == CacheConfig(cache_key=cache_key)
    assert cfg.ttl is None
    assert cfg.cache_key == cache_key

    responses_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="gpt-5.4",
            litellm_api_mode="responses",
            litellm_api_base="https://proxy.example.invalid/v1",
            model_keys=env_model_keys("sk-litellm-test"),
        )
    )
    assert responses_model.config.get("cache_config") is None
    scoped = clone_model_with_cache_config(responses_model, cfg)
    req = scoped._format_request(
        messages=[{"role": "user", "content": [{"text": "Hello"}]}],
        system_prompt="System.",
    )
    assert req.get("prompt_cache_key") == cache_key

    # 2. Non-DeepSeek LiteLLM model strips reasoningContent and preserves cachePoint as cache_control.
    claude_litellm = ReasoningAwareLiteLLMModel(
        model_id="openrouter/anthropic/claude-sonnet-4-5"
    )
    formatted = claude_litellm.format_request_messages(
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "Hidden thought"}}},
                    {"text": "Visible answer"},
                    {"cachePoint": {"type": "default"}},
                ],
            }
        ],
        system_prompt="System.",
    )
    assistant = next(m for m in formatted if m.get("role") == "assistant")
    assert "reasoning_content" not in assistant
    assert isinstance(assistant["content"], list)
    assert any(
        isinstance(part, dict)
        and part.get("text") == "Visible answer"
        and part.get("cache_control") == {"type": "ephemeral"}
        for part in assistant["content"]
    )


def test_stream_with_ttl_fallback_steps_down_1h_to_5m_to_none_and_remembers_5m_rejection() -> None:
    """Routes rejecting both 1h and 5m step down to ttl=None and remember the 5m rejection across calls."""
    from custom_agents.prompt_caching import PromptCachingPolicy, is_ttl_rejected

    clear_rejected_extended_ttl_routes()

    class Fake400(Exception):
        status_code = 400

    seen_ttls: list[str | None] = []

    async def rejects_all_ttls(active_cfg: CacheConfig | None):
        seen_ttls.append(active_cfg.ttl if active_cfg is not None else None)
        if active_cfg is not None and active_cfg.ttl in ("1h", "5m"):
            raise Fake400(f"Invalid cache_control.ttl '{active_cfg.ttl}': unsupported")
        yield {"contentBlockDelta": {"delta": {"text": "ok"}}}

    async def _run() -> list[dict[str, Any]]:
        return [
            ev
            async for ev in stream_with_ttl_fallback(
                rejects_all_ttls,
                provider="bedrock",
                model_id="us.anthropic.claude-haiku-4-5",
                cache_config=CacheConfig(strategy="auto", ttl="1h"),
            )
        ]

    events = asyncio.run(_run())
    assert len(events) == 1
    assert seen_ttls == ["1h", "5m", None]
    assert is_extended_ttl_rejected("bedrock", "us.anthropic.claude-haiku-4-5") is True
    assert is_ttl_rejected("bedrock", "us.anthropic.claude-haiku-4-5", "5m") is True

    # Subsequent calls immediately omit ttl (None) instead of retrying 5m and triggering another 400.
    policy = PromptCachingPolicy(enabled=True, strategy="auto", ttl="auto")
    assert (
        resolve_cache_ttl(
            policy,
            is_team_lead=True,
            provider="bedrock",
            model_id="us.anthropic.claude-haiku-4-5",
        )
        is None
    )
    assert (
        resolve_cache_ttl(
            policy,
            is_team_lead=False,
            provider="bedrock",
            model_id="us.anthropic.claude-haiku-4-5",
        )
        is None
    )
    next_cfg = build_cache_config(
        provider="bedrock",
        model_id="us.anthropic.claude-haiku-4-5",
        policy=policy,
        ttl="5m",
    )
    assert next_cfg == CacheConfig(strategy="auto", ttl=None)


def test_openai_interactive_lead_24h_retention_and_rejection_fallback() -> None:
    """Interactive OpenAI leads resolve 24h prompt_cache_retention with zero warnings and fall back cleanly on rejection."""
    from custom_agents.prompt_caching import (
        fallback_cache_config_for_rejected_ttl,
        is_ttl_rejected,
    )

    auto = PromptCachingPolicy(enabled=True, strategy="auto", ttl="auto")
    explicit_5m = PromptCachingPolicy(enabled=True, strategy="auto", ttl="5m")
    explicit_1h = PromptCachingPolicy(enabled=True, strategy="auto", ttl="1h")
    cache_key = "ua-0123456789abcdef-fedcba9876543210"

    # Interactive non-scheduled, non-upkeep team leads on public OpenAI get "24h" under ttl="auto".
    assert resolve_cache_ttl(auto, is_team_lead=True, provider="openai", model_id="gpt-5") == "24h"
    assert resolve_cache_ttl(auto, is_team_lead=False, provider="openai", model_id="gpt-5") is None
    assert resolve_cache_ttl(auto, is_team_lead=True, is_scheduled=True, provider="openai", model_id="gpt-5") is None
    assert resolve_cache_ttl(auto, is_team_lead=True, is_background_upkeep=True, provider="openai", model_id="gpt-5") is None
    assert resolve_cache_ttl(auto, is_team_lead=True, is_one_shot=True, provider="openai", model_id="gpt-5") is None
    assert resolve_cache_ttl(explicit_5m, is_team_lead=True, provider="openai", model_id="gpt-5") is None
    assert resolve_cache_ttl(explicit_1h, is_team_lead=True, provider="openai", model_id="gpt-5") is None

    # Claude routes keep existing 1h / 5m behavior unchanged.
    assert resolve_cache_ttl(auto, is_team_lead=True, provider="anthropic", model_id="claude-sonnet-4-6") == "1h"
    assert resolve_cache_ttl(auto, is_team_lead=False, provider="anthropic", model_id="claude-sonnet-4-6") == "5m"

    # Public OpenAI models emit prompt_cache_retention="24h" with zero Strands warnings.
    for model_id in ("gpt-5", "gpt-4o", "gpt-5.6-luna", "gpt-6.2-astra"):
        model = build_strands_model(
            StrandsModelFactoryConfig(
                provider="openai",
                model_id=model_id,
                model_keys=env_model_keys("sk-test"),
            )
        )
        cc = build_cache_config(
            provider="openai",
            model_id=model_id,
            policy=auto,
            ttl="24h",
            cache_key=cache_key,
            model=model,
        )
        assert cc == CacheConfig(cache_key=cache_key, ttl="24h")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            req = clone_model_with_cache_config(model, cc)._format_request(  # noqa: SLF001
                TWO_BLOCK_MESSAGES,
                tool_specs=SAMPLE_TOOL_SPECS,
                system_prompt="System instructions.",
            )
        assert not caught, f"Unexpected warnings for openai/{model_id}: {[str(w.message) for w in caught]}"
        assert req["prompt_cache_key"] == cache_key
        assert req["prompt_cache_retention"] == "24h"

    # Non-public-OpenAI Responses routes never attach ttl="24h".
    for provider, model_id, mode in (
        ("xai", "grok-4.5", "chat_completions"),
        ("xai-oauth", "grok-4.5", "chat_completions"),
        ("openai-codex", "gpt-5.4", "chat_completions"),
        ("litellm", "openai/gpt-5.4", "responses"),
    ):
        cc = build_cache_config(
            provider=provider,
            model_id=model_id,
            litellm_api_mode=mode,
            policy=auto,
            ttl="24h",
            cache_key=cache_key,
        )
        assert cc == CacheConfig(cache_key=cache_key)
        assert cc.ttl is None

    # Rejection detection and 24h -> None step-down + memoization.
    class Fake400(Exception):
        status_code = 400

    class Fake500(Exception):
        status_code = 500

    assert is_cache_ttl_rejection_error(
        Fake400("Unsupported parameter: 'prompt_cache_retention' is not supported with this model.")
    )
    assert is_cache_ttl_rejection_error(
        Fake400("Invalid value '24h' for prompt_cache_retention")
    )
    assert not is_cache_ttl_rejection_error(
        Fake500("Internal server error mentioning prompt_cache_retention")
    )
    assert fallback_cache_config_for_rejected_ttl(
        CacheConfig(cache_key=cache_key, ttl="24h")
    ) == CacheConfig(cache_key=cache_key, ttl=None)

    seen_ttls: list[str | None] = []

    async def rejects_24h(active_cfg: CacheConfig | None):
        seen_ttls.append(active_cfg.ttl if active_cfg is not None else None)
        if active_cfg is not None and active_cfg.ttl == "24h":
            raise Fake400("Unsupported parameter: 'prompt_cache_retention' is not supported with this model.")
        yield {"contentBlockDelta": {"delta": {"text": "ok"}}}

    events = asyncio.run(
        _collect_async_gen(
            stream_with_ttl_fallback(
                rejects_24h,
                provider="openai",
                model_id="gpt-4o-mini",
                cache_config=CacheConfig(cache_key=cache_key, ttl="24h"),
            )
        )
    )
    assert len(events) == 1
    assert seen_ttls == ["24h", None]
    assert is_ttl_rejected("openai", "gpt-4o-mini", "24h") is True
    assert resolve_cache_ttl(auto, is_team_lead=True, provider="openai", model_id="gpt-4o-mini") is None
    assert build_cache_config(
        provider="openai",
        model_id="gpt-4o-mini",
        policy=auto,
        ttl="24h",
        cache_key=cache_key,
    ) == CacheConfig(cache_key=cache_key, ttl=None)


async def _collect_async_gen(gen: Any) -> list[Any]:
    return [item async for item in gen]


def test_warm_compaction_cache_config_keeps_prefix_reads_without_trailing_message_write() -> None:
    """warm_compaction_cache_config keeps tools+system cache points while disabling message cache writes."""
    from custom_agents.model_keys import KeySource, ResolvedKey, _CALL_KEYS
    from custom_agents.prompt_caching import warm_compaction_cache_config
    from custom_messages.endpoints import EndpointKind
    from model_providers.endpoints import well_known_endpoint

    assert warm_compaction_cache_config(None) is None

    # 1. Anthropic: system & tools keep cache_control, throwaway compaction user message has NO cache_control.
    anthropic_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="anthropic",
            model_id="claude-sonnet-4-6",
            model_keys=env_model_keys("sk-ant-test"),
        )
    )
    live_cc = CacheConfig(strategy="auto", ttl="1h")
    warm_cc = warm_compaction_cache_config(live_cc, model=anthropic_model)
    assert warm_cc == CacheConfig(strategy="auto", ttl="1h", messages_ttl=False)
    assert live_cc.messages_ttl is None

    compaction_messages = [
        {"role": "user", "content": [{"text": "Turn 1 request."}]},
        {"role": "assistant", "content": [{"text": "Turn 1 answer."}]},
        {"role": "user", "content": [{"text": "COMPACTION REQUEST — DO NOT CALL ANY TOOL."}]},
    ]
    anthropic_endpoint = well_known_endpoint(EndpointKind.ANTHROPIC)
    token = _CALL_KEYS.set(
        {
            anthropic_endpoint.address: ResolvedKey(
                address=anthropic_endpoint.address,
                value="sk-ant-test",
                source=KeySource.ENVIRONMENT,
                env_var="ANTHROPIC_API_KEY",
            )
        }
    )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            req = clone_model_with_cache_config(anthropic_model, warm_cc).format_request(
                compaction_messages,
                tool_specs=SAMPLE_TOOL_SPECS,
                system_prompt="Layer 1 + Layer 2 system instructions.",
            )
    finally:
        _CALL_KEYS.reset(token)

    assert not caught
    assert req["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert req["system"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    for msg in req["messages"]:
        for block in msg["content"]:
            assert "cache_control" not in block

    # 2. Bedrock & LiteLLM Claude: tools+system cached, no message cache points, zero warnings.
    bedrock_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="bedrock",
            model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        )
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        breq = clone_model_with_cache_config(
            bedrock_model, warm_compaction_cache_config(live_cc, model=bedrock_model)
        ).format_request(
            compaction_messages,
            tool_specs=SAMPLE_TOOL_SPECS,
            system_prompt_content=[{"text": "System instructions."}],
        )
    assert not caught
    assert any("cachePoint" in tool for tool in breq["toolConfig"]["tools"])
    assert any("cachePoint" in block for block in breq["system"])
    for msg in breq["messages"]:
        assert all("cachePoint" not in block for block in msg["content"])

    # 3. OpenAI routing-key-only model (gpt-5) preserves cache_key+ttl without setting messages_ttl (zero warnings).
    openai_gpt5 = build_strands_model(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-5",
            model_keys=env_model_keys("sk-test"),
        )
    )
    openai_cc = CacheConfig(cache_key="ua-0123456789abcdef-fedcba9876543210", ttl="24h")
    warm_gpt5_cc = warm_compaction_cache_config(openai_cc, model=openai_gpt5)
    assert warm_gpt5_cc == openai_cc
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        oreq = clone_model_with_cache_config(openai_gpt5, warm_gpt5_cc)._format_request(  # noqa: SLF001
            compaction_messages,
            tool_specs=SAMPLE_TOOL_SPECS,
            system_prompt="System.",
        )
    assert not caught
    assert oreq["prompt_cache_key"] == openai_cc.cache_key
    assert oreq["prompt_cache_retention"] == "24h"

    # 4. OpenAI cache-point model (gpt-6.2-astra) sets messages_ttl=False with zero warnings.
    openai_astra = build_strands_model(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-6.2-astra",
            model_keys=env_model_keys("sk-test"),
        )
    )
    warm_astra_cc = warm_compaction_cache_config(openai_cc, model=openai_astra)
    assert warm_astra_cc == CacheConfig(
        cache_key=openai_cc.cache_key, ttl="24h", messages_ttl=False
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        areq = clone_model_with_cache_config(openai_astra, warm_astra_cc)._format_request(  # noqa: SLF001
            compaction_messages,
            tool_specs=SAMPLE_TOOL_SPECS,
            system_prompt="System.",
        )
    assert not caught
    assert areq["prompt_cache_retention"] == "24h"
    assert "prompt_cache_options" not in areq

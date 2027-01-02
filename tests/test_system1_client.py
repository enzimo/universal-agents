"""Tests for optional llm.system1 settings, schema upgrades, non-reasoning client, and /auth model me isolation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Mapping

import pytest
from pydantic import BaseModel, ConfigDict

from access_control.person_settings import PersonSettings
from custom_agents import person_model_runtime, system1_client
from custom_agents._ports import PERSON_MODEL_BUNDLE_PORT
from custom_agents.agent_runtime_state import AgentStrandsRuntimeState
from custom_agents.model_keys import (
    ModelKeyNotAllowedError,
    ModelKeys,
    bind_model_keys,
)
from custom_agents.strands_model_factory import (
    StrandsModelFactoryConfig,
    _build_anthropic_model,
    _build_gemini_model,
    _chat_model_params,
    _openai_codex_model_params,
    _openai_responses_model_params,
    is_mandatory_reasoning_model,
)
from custom_agents.system1_client import (
    invoke_system1_json_async,
    is_permanent_non_reasoning_rejection,
    is_system1_available,
    resolve_system1_target,
    select_system1_model,
)
from custom_messages.contracts.model_key_errors import BrokerUnreachable
from custom_messages.contracts.model_keys_v1 import (
    ConnectionPurposeV1,
    ModelKeyReplyV1,
    StoredKeyState,
)
from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1
from custom_messages.endpoints import EndpointKind
from model_providers.endpoints import well_known_endpoint
from runtime_settings.environment import _apply_env_overrides
from runtime_settings.models import InstanceLLMSettings, System1Settings
from runtime_settings.projection import _project_model
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings

TEAM = "team_sys1_test"


class _SampleDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    score: int


class _FakeStreamModel:
    def __init__(
        self,
        *,
        text: str = '{"label": "ok", "score": 1}',
        delay_seconds: float = 0.0,
        emit_tool_use: bool = False,
        raise_error: Exception | None = None,
        cache_config: Any = {"strategy": "auto"},
    ) -> None:
        self.text = text
        self.delay_seconds = delay_seconds
        self.emit_tool_use = emit_tool_use
        self.raise_error = raise_error
        self.config: dict[str, Any] = {"model_id": "gpt-4o-mini", "cache_config": cache_config}
        self.calls: list[dict[str, Any]] = []

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    async def stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tool_specs: Any = None,
        system_prompt: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        self.calls.append(
            {
                "messages": messages,
                "tool_specs": tool_specs,
                "system_prompt": system_prompt,
                "cache_config": self.config.get("cache_config"),
            }
        )
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.raise_error is not None:
            raise self.raise_error
        if self.emit_tool_use:
            yield {"contentBlockStart": {"start": {"toolUse": {"name": "shell"}}}}
            return
        yield {"contentBlockDelta": {"delta": {"text": self.text}}}
        yield {"messageStop": {"stopReason": "end_turn"}}


def _signed_ctx(person_id: str) -> dict[str, Any]:
    return {"canonical_user_id": person_id, "task_context": {"subject_id": person_id}}


def _make_agent(
    tmp_path: Path | None = None,
    *,
    system1: dict[str, Any] | None = None,
    with_storage: bool = True,
) -> SimpleNamespace:
    storage = (
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "sys1.db")}})
        if tmp_path is not None and with_storage
        else None
    )
    return SimpleNamespace(
        id="lead_sys1",
        team_id=TEAM,
        model_provider="openai",
        model_id="gpt-4.1",
        litellm_api_base=None,
        litellm_api_mode="chat_completions",
        openai_codex=None,
        xai_oauth=None,
        instance_root=str(tmp_path) if tmp_path is not None else None,
        system1=system1
        if system1 is not None
        else {
            "enabled": "auto",
            "provider": "openai",
            "model_id": "gpt-4o-mini",
            "timeout_ms": 500,
            "worker_compression_timeout_ms": 2500,
        },
        task_manager=SimpleNamespace(storage_settings=storage) if storage is not None else None,
        strands_runtime=AgentStrandsRuntimeState(strands_generation=1),
    )


def test_system1_settings_validation_env_overrides_and_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = System1Settings()
    assert defaults.enabled == "auto"
    assert defaults.provider is None
    assert defaults.model_id is None
    assert defaults.timeout_ms == 500
    assert defaults.worker_compression_timeout_ms == 2500
    assert not hasattr(system1_client, "invoke_system1_json_sync")

    parsed = InstanceLLMSettings.model_validate(
        {
            "provider": "openai",
            "model_id": "gpt-4.1",
            "system1": {
                "enabled": "ON",
                "provider": "  openai ",
                "model_id": " gpt-4o-mini ",
                "timeout_ms": "750",
                "worker_compression_timeout_ms": "3000",
            },
        }
    )
    assert parsed.system1.enabled == "on"
    assert parsed.system1.provider == "openai"
    assert parsed.system1.model_id == "gpt-4o-mini"
    assert parsed.system1.timeout_ms == 750
    assert parsed.system1.worker_compression_timeout_ms == 3000

    with pytest.raises(ValueError, match="timeout_ms"):
        System1Settings(timeout_ms=10)
    with pytest.raises(ValueError, match="worker_compression_timeout_ms"):
        System1Settings(worker_compression_timeout_ms=50)
    with pytest.raises(ValueError):
        System1Settings(enabled="invalid")  # type: ignore[arg-type]

    monkeypatch.setenv("LLM_SYSTEM1_ENABLED", "on")
    monkeypatch.setenv("LLM_SYSTEM1_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_SYSTEM1_MODEL_ID", "claude-haiku-4-5")
    monkeypatch.setenv("LLM_SYSTEM1_TIMEOUT_MS", "600")
    monkeypatch.setenv("LLM_SYSTEM1_WORKER_COMPRESSION_TIMEOUT_MS", "2800")

    raw_cfg: dict[str, Any] = {
        "transport": {},
        "llm": {},
        "embedding": {},
        "agent": {},
        "security_layer": {},
        "workspace": {},
        "otel": {},
    }
    _apply_env_overrides(raw_cfg, ignore_nats_env=True)
    projected = _project_model(
        llm_cfg=raw_cfg["llm"],
        llm_failover={},
        resolved_llm_override_path=Path("/tmp/overrides.yaml"),
    )
    assert projected["system1"] == {
        "enabled": "on",
        "provider": "anthropic",
        "model_id": "claude-haiku-4-5",
        "timeout_ms": 600,
        "post_turn_timeout_ms": 2500,
        "worker_compression_timeout_ms": 2800,
    }


def test_forward_only_config_onboarding_and_team_transfer_upgrades_preserve_system1(tmp_path: Path) -> None:
    import yaml

    from assistant_gateway.onboarding_engine import (
        _apply_template_llm,
        load_base_onboarding_template,
    )
    from config_loader import CONFIG_SCHEMA_VERSION, _migrate_config_dict
    from runtime_settings.instance_config import (
        INSTANCE_CONFIG_SCHEMA_VERSION,
        GatewayInstanceConfig,
        _migrate_instance_config_dict,
    )
    from team_transfer.sections import SECTION_UPGRADES
    from team_transfer.settings import SettingsSection

    cfg_v19, cfg_steps = _migrate_config_dict(
        {"schema_version": 19, "llm": {"provider": "openai", "model_id": "gpt-4.1"}},
        source_path=tmp_path / "config.yaml",
    )
    assert cfg_v19["schema_version"] == CONFIG_SCHEMA_VERSION
    assert any("19 -> 20" in step for step in cfg_steps)

    inst_v21, inst_steps = _migrate_instance_config_dict(
        {"schema_version": 21, "llm": {"provider": "openai", "model_id": "gpt-4.1"}},
        source_path=tmp_path / "instance_config.yaml",
    )
    assert inst_v21["schema_version"] == INSTANCE_CONFIG_SCHEMA_VERSION
    assert any("21 -> 22" in step for step in inst_steps)

    upgrade_fn = SECTION_UPGRADES[(SettingsSection.name, 40, SettingsSection.schema_version)]
    upgraded = upgrade_fn([{"path": ["llm", "provider"], "value": "openai"}])
    assert upgraded == [{"path": ["llm", "provider"], "value": "openai"}]

    # Onboarding carries explicit llm.system1 settings (including enabled='off') from base config.yaml.
    base_cfg_path = tmp_path / "base_config.yaml"
    base_cfg_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": CONFIG_SCHEMA_VERSION,
                "llm": {
                    "provider": "openai",
                    "model_id": "gpt-4.1",
                    "system1": {
                        "enabled": "off",
                        "provider": "openai",
                        "model_id": "gpt-4o-mini",
                        "timeout_ms": 900,
                        "worker_compression_timeout_ms": 3100,
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    template = load_base_onboarding_template(str(base_cfg_path))
    assert template.llm_system1 == {
        "enabled": "off",
        "provider": "openai",
        "model_id": "gpt-4o-mini",
        "timeout_ms": 900,
        "post_turn_timeout_ms": 2500,
        "worker_compression_timeout_ms": 3100,
    }
    inst = GatewayInstanceConfig.create(
        instance_name="onboard-sys1",
        instance_root=str(tmp_path / "inst"),
        team_id="team_onb",
        timezone="UTC",
    )
    _apply_template_llm(inst, template)
    assert inst.llm.system1.model_dump(mode="json") == template.llm_system1


def test_provider_non_reasoning_parameters_anthropic_compat_and_rejection_detection() -> None:
    # Mandatory-reasoning models (including first-gen gpt-5 / gpt-5-mini, gemini-2.5-pro, gemini-3-pro/flash).
    for unsupported in (
        "o3-mini",
        "openai/o1",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "gemini-2.5-pro",
        "gemini-3-pro",
        "gemini-3-flash",
        "deepseek-r1-distill",
        "grok-4",
        "grok-4-0709",
        "grok-4-latest",
        "grok-4.20-reasoning",
        "grok-4.7",
        "grok-4.7-latest",
        "custom-thinking",
    ):
        assert is_mandatory_reasoning_model(unsupported) is True, unsupported

    for supported in (
        "gpt-4o-mini",
        "gpt-4.1-mini",
        "gpt-5.1",
        "gpt-5.1-mini",
        "gpt-6",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "claude-haiku-4-5",
        "grok-4.20-non-reasoning",
    ):
        assert is_mandatory_reasoning_model(supported) is False, supported

    # OpenAI Responses GPT-5.1+ explicitly sends reasoning.effort='none'; gpt-4o-mini omits it.
    openai_51 = _openai_responses_model_params(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-5.1-mini",
            max_output_tokens=300,
            disable_reasoning=True,
        )
    )
    assert openai_51["reasoning"] == {"effort": "none"}

    openai_4o = _openai_responses_model_params(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-4o-mini",
            max_output_tokens=300,
            disable_reasoning=True,
        )
    )
    assert "reasoning" not in openai_4o

    # OpenAI Codex GPT-5.1+ explicitly sends reasoning.effort='none'.
    codex_params = _openai_codex_model_params(
        StrandsModelFactoryConfig(
            provider="openai-codex",
            model_id="gpt-5.1",
            disable_reasoning=True,
        )
    )
    assert codex_params["reasoning"] == {"effort": "none"}

    # LiteLLM chat_completions sends reasoning_effort='none' for GPT-5.1+ / Gemini 2.5 Flash.
    litellm_gpt51 = _chat_model_params(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="openai/gpt-5.1-mini",
            disable_reasoning=True,
        ),
        provider="litellm",
    )
    assert litellm_gpt51["reasoning_effort"] == "none"

    litellm_gemini = _chat_model_params(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="google/gemini-2.5-flash-lite",
            disable_reasoning=True,
        ),
        provider="litellm",
    )
    assert litellm_gemini["reasoning_effort"] == "none"

    # Gemini native sets thinking_config.thinking_budget=0 for Gemini 2.5 Flash / Flash-Lite.
    keys = ModelKeys(None, env_lookup={"GEMINI_API_KEY": "AIzaSyTestKey0000000000000000000000000"}.get)
    gemini_model = _build_gemini_model(
        StrandsModelFactoryConfig(
            provider="gemini",
            model_id="gemini-2.5-flash-lite",
            disable_reasoning=True,
            model_keys=keys,
        ),
        "gemini",
        "chat_completions",
        {"context_window_limit": 128000},
    )
    assert gemini_model.get_config()["params"]["thinking_config"] == {"thinking_budget": 0}

    # Ordinary native Anthropic models do not receive thinking overrides, and
    # max_output_tokens above a known lower model cap is clamped to that cap (8192).
    anth_keys = ModelKeys(None, env_lookup={"ANTHROPIC_API_KEY": "sk-ant-test-0000000000000000"}.get)
    ordinary_anth = _build_anthropic_model(
        StrandsModelFactoryConfig(
            provider="anthropic",
            model_id="claude-3-5-haiku-20241022",
            max_output_tokens=55296,
            disable_reasoning=False,
            model_keys=anth_keys,
        ),
        "anthropic",
        "chat_completions",
        {"context_window_limit": 200000},
    )
    assert ordinary_anth.get_config().get("max_tokens") == 8192
    assert ordinary_anth.get_config().get("params") is None

    # System 1 native Anthropic sets thinking.type='disabled' and bounded max_tokens.
    sys1_anth = _build_anthropic_model(
        StrandsModelFactoryConfig(
            provider="anthropic",
            model_id="claude-haiku-4-5",
            max_output_tokens=320,
            disable_reasoning=True,
            model_keys=anth_keys,
        ),
        "anthropic",
        "chat_completions",
        {"context_window_limit": 200000},
    )
    assert sys1_anth.get_config()["params"] == {"thinking": {"type": "disabled"}}
    assert sys1_anth.get_config()["max_tokens"] == 320

    # Mandatory reasoning models on llm.system1 are disabled fail-open at resolve time.
    for blocked_model in (
        "o3-mini",
        "gpt-5-mini",
        "gemini-2.5-pro",
        "gemini-3-pro",
        "grok-4-0709",
        "grok-4-latest",
        "grok-4.7-latest",
    ):
        agent = _make_agent(
            system1={"enabled": "on", "provider": "openai", "model_id": blocked_model}
        )
        assert resolve_system1_target(agent) is None

    # Unknown model families log once that non-reasoning mode could not be confirmed statically.
    unknown_agent = _make_agent(
        system1={"enabled": "on", "provider": "gemini", "model_id": "gemini-flash-latest"}
    )
    assert resolve_system1_target(unknown_agent) is not None
    assert (
        "unconfirmed_non_reasoning:gemini:gemini-flash-latest"
        in unknown_agent.strands_runtime.system1_diagnostics.get("warned_keys", set())
    )

    # Realistic provider 400 error strings are recognised as permanent non-reasoning rejections,
    # while 429/500/404/context-length errors (even naming '-non-reasoning' models) are NOT.
    err_openai = RuntimeError("Error code: 400 - Unsupported value: 'none' is not supported with the 'gpt-5-mini' model.")
    err_gemini = RuntimeError("400 INVALID_ARGUMENT: Budget 0 is invalid. This model only works in thinking mode.")
    err_transient = RuntimeError("503 Service Unavailable")

    class _StatusError(RuntimeError):
        def __init__(self, msg: str, status_code: int) -> None:
            super().__init__(msg)
            self.status_code = status_code

    err_429_grok = _StatusError(
        "Too many requests for model grok-4.20-non-reasoning. Rate limit: 400000 TPM", 429
    )
    err_500_grok = _StatusError(
        "Internal server error on grok-4.20-non-reasoning (400ms timeout)", 500
    )
    err_404 = _StatusError("404 model grok-4.20-non-reasoning not found", 404)
    err_400_ctx = _StatusError(
        "400 Bad Request: maximum context length exceeded for grok-4.20-non-reasoning", 400
    )
    err_429_gpt51 = _StatusError(
        "429 rate limit exceeded: reasoning tokens quota reached for gpt-5.1", 429
    )
    assert is_permanent_non_reasoning_rejection(err_openai, model_id="gpt-5-mini") is True
    assert is_permanent_non_reasoning_rejection(err_gemini, model_id="gemini-2.5-pro") is True
    assert is_permanent_non_reasoning_rejection(err_transient) is False
    assert is_permanent_non_reasoning_rejection(err_429_grok, model_id="grok-4.20-non-reasoning") is False
    assert is_permanent_non_reasoning_rejection(err_500_grok, model_id="grok-4.20-non-reasoning") is False
    assert is_permanent_non_reasoning_rejection(err_404, model_id="grok-4.20-non-reasoning") is False
    assert is_permanent_non_reasoning_rejection(err_400_ctx, model_id="grok-4.20-non-reasoning") is False
    assert is_permanent_non_reasoning_rejection(err_429_gpt51, model_id="gpt-5.1") is False


@pytest.mark.asyncio
async def test_system1_client_fail_open_cache_free_timeout_strict_json_and_log_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)

    # Unconfigured auto/on fails open cleanly.
    unconfigured = _make_agent(tmp_path, system1={"enabled": "auto"})
    assert resolve_system1_target(unconfigured) is None
    assert (
        await invoke_system1_json_async(
            unconfigured,
            purpose="test",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            person_id="bob",
            key_context=_signed_ctx("bob"),
        )
        is None
    )

    on_missing = _make_agent(tmp_path, system1={"enabled": "on"})
    assert resolve_system1_target(on_missing) is None

    off_agent = _make_agent(
        tmp_path,
        system1={"enabled": "off", "provider": "openai", "model_id": "gpt-4o-mini"},
    )
    assert resolve_system1_target(off_agent) is None

    agent = _make_agent(tmp_path)
    # Happy path strips cache_config and validates strict JSON.
    good_model = _FakeStreamModel(text='{"label": "resume", "score": 7}')
    result = await invoke_system1_json_async(
        agent,
        purpose="routing",
        system_prompt="Return JSON",
        user_prompt="continue it",
        schema=_SampleDecision,
        person_id="bob",
        key_context=_signed_ctx("bob"),
        model_override=good_model,
    )
    assert result == _SampleDecision(label="resume", score=7)
    assert good_model.calls[0]["cache_config"] is None
    assert good_model.calls[0]["tool_specs"] is None

    # ValidationError never writes rejected private input values or model-invented extra field names to logs.
    secret_value = "my salary is 90000"
    bad_val_model = _FakeStreamModel(text=f'{{"label": "ok", "score": "{secret_value}"}}')
    with caplog.at_level(logging.WARNING, logger="custom_agents.system1_client"):
        caplog.clear()
        res = await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            person_id="bob",
            key_context=_signed_ctx("bob"),
            model_override=bad_val_model,
        )
    assert res is None
    assert "event=system1_invalid_output" in caplog.text
    assert secret_value not in caplog.text

    extra_secret_model = _FakeStreamModel(
        text=f'{{"label": "ok", "score": 1, "{secret_value}": true}}'
    )
    with caplog.at_level(logging.WARNING, logger="custom_agents.system1_client"):
        caplog.clear()
        res2 = await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            person_id="bob",
            key_context=_signed_ctx("bob"),
            model_override=extra_secret_model,
        )
    assert res2 is None
    assert "event=system1_invalid_output" in caplog.text
    assert "<unknown>" in caplog.text
    assert secret_value not in caplog.text

    # Extra field fails strict extra=forbid schema -> fail-open None.
    extra_model = _FakeStreamModel(text='{"label": "ok", "score": 1, "extra": true}')
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            person_id="bob",
            key_context=_signed_ctx("bob"),
            model_override=extra_model,
        )
        is None
    )

    # Tool-use attempt aborts immediately -> fail-open None.
    tool_model = _FakeStreamModel(emit_tool_use=True)
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            person_id="bob",
            key_context=_signed_ctx("bob"),
            model_override=tool_model,
        )
        is None
    )

    # Hard timeout -> fail-open None without raising.
    slow_model = _FakeStreamModel(delay_seconds=0.5)
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            timeout_ms=60,
            person_id="bob",
            key_context=_signed_ctx("bob"),
            model_override=slow_model,
        )
        is None
    )


@pytest.mark.asyncio
async def test_system1_broker_unreachable_and_slow_respect_timeout_without_stalling_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unreachable or slow broker stays near timeout_ms and never freezes the event loop."""

    agent = _make_agent(tmp_path)
    stub_model = _FakeStreamModel()

    class _UnreachableBroker:
        def __init__(self) -> None:
            self.calls = 0

        def lookup(
            self,
            address: str,
            context: Mapping[str, Any] | None = None,
            *,
            purpose: ConnectionPurposeV1 = ConnectionPurposeV1.CHAT,
        ) -> ModelKeyReplyV1:
            del address, context, purpose
            self.calls += 1
            raise BrokerUnreachable("connection refused")

        def report(self, _report: Any) -> None:
            return None

    unreachable_broker = _UnreachableBroker()
    keys_down = ModelKeys(unreachable_broker, env_lookup={}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: keys_down)

    ticks = 0
    stop_ticker = asyncio.Event()

    async def _ticker() -> None:
        nonlocal ticks
        while not stop_ticker.is_set():
            ticks += 1
            await asyncio.sleep(0.02)

    ticker_task = asyncio.create_task(_ticker())
    try:
        started = time.monotonic()
        result = await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            timeout_ms=250,
            person_id="bob",
            key_context=_signed_ctx("bob"),
            model_override=stub_model,
        )
        elapsed = time.monotonic() - started
    finally:
        stop_ticker.set()
        await ticker_task

    assert result is None
    assert stub_model.calls == []
    # Single no-wait attempt (not 1+2+4+8s retries) and well under 1s.
    assert unreachable_broker.calls == 1
    assert elapsed < 0.5

    # Slow broker hanging inside blocking lookup is bounded by timeout_ms and does not stall loop ticker.
    class _SlowBroker:
        def lookup(
            self,
            address: str,
            context: Mapping[str, Any] | None = None,
            *,
            purpose: ConnectionPurposeV1 = ConnectionPurposeV1.CHAT,
        ) -> ModelKeyReplyV1:
            del address, context, purpose
            time.sleep(0.8)
            raise BrokerUnreachable("slow timeout")

        def report(self, _report: Any) -> None:
            return None

    keys_slow = ModelKeys(_SlowBroker(), env_lookup={}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: keys_slow)

    slow_ticks = 0
    stop_slow = asyncio.Event()

    async def _slow_ticker() -> None:
        nonlocal slow_ticks
        while not stop_slow.is_set():
            slow_ticks += 1
            await asyncio.sleep(0.02)

    ticker_task2 = asyncio.create_task(_slow_ticker())
    try:
        started2 = time.monotonic()
        result2 = await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            timeout_ms=150,
            person_id="bob",
            key_context=_signed_ctx("bob"),
            model_override=stub_model,
        )
        elapsed2 = time.monotonic() - started2
    finally:
        stop_slow.set()
        await ticker_task2

    assert result2 is None
    assert stub_model.calls == []
    assert elapsed2 < 0.45
    assert slow_ticks >= 3


@pytest.mark.asyncio
async def test_system1_personal_model_and_key_isolation_blocks_team_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify fail-closed isolation on missing/mismatched context, personal keys, and call-time refusal."""

    from custom_agents.model_keys import with_key_context

    person_model_runtime.forget_cached_profiles()
    agent = _make_agent(tmp_path)
    access = AccessRepository(agent.task_manager.storage_settings)
    person_settings = PersonSettings(access, TEAM)

    # 1. Clean team-key person WITH signed context is allowed.
    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)
    assert is_system1_available(agent, person_id="bob", key_context=_signed_ctx("bob")) is True

    # 2. Missing person_id with no bound task fails closed unless explicitly ownerless system work.
    stub_model = _FakeStreamModel()
    assert is_system1_available(agent, person_id=None) is False
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="post_turn",
            system_prompt="Return JSON",
            user_prompt="unverified identity data",
            schema=_SampleDecision,
            person_id=None,
            model_override=stub_model,
        )
        is None
    )
    assert stub_model.calls == []
    assert is_system1_available(agent, person_id=None, allow_ownerless_system_work=True) is True

    # 3. Broker with StoredKeyState.STORED; positive control (bob) allowed,
    #    dave (personal key) blocked with exact event, mismatched/bound bob context for dave blocked!
    class _PersonalKeyBroker:
        def __init__(self, *, refuse_second: bool = False) -> None:
            self.refuse_second = refuse_second
            self.calls = 0

        def lookup(
            self,
            address: str,
            context: Mapping[str, Any] | None = None,
            *,
            purpose: ConnectionPurposeV1 = ConnectionPurposeV1.CHAT,
        ) -> ModelKeyReplyV1:
            del purpose
            self.calls += 1
            person = (context or {}).get("canonical_user_id")
            if person == "dave":
                return ModelKeyReplyV1(
                    address=address,
                    state=StoredKeyState.STORED,
                    key="sk-dave-personal-key-0000000000",
                    owner="person",
                    team_keys_allowed=True,
                )
            if person == "frank" and self.refuse_second and self.calls >= 2:
                return ModelKeyReplyV1(
                    address=address,
                    state=StoredKeyState.MISSING,
                    key="",
                    owner="team",
                    team_keys_allowed=False,
                )
            return ModelKeyReplyV1(
                address=address,
                state=StoredKeyState.STORED,
                key="sk-team-stored-key-0000000000",
                owner="team",
                team_keys_allowed=True,
            )

        def report(self, _report: Any) -> None:
            return None

    broker_keys = ModelKeys(_PersonalKeyBroker(), env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: broker_keys)

    # Positive control: ordinary person (bob) served by the same fake broker is allowed!
    assert is_system1_available(agent, person_id="bob", key_context=_signed_ctx("bob")) is True

    # Without key_context: fails closed with exact event (no isolation crash)!
    with caplog.at_level(logging.DEBUG):
        caplog.clear()
        assert is_system1_available(agent, person_id="dave", key_context=None) is False
        assert "event=system1_skipped_missing_signed_context" in caplog.text
        assert "system1_isolation_check_failed" not in caplog.text

    # Probe 1: dave with bob's signed context is refused (context person mismatch).
    with caplog.at_level(logging.DEBUG):
        caplog.clear()
        assert (
            await invoke_system1_json_async(
                agent,
                purpose="post_turn",
                system_prompt="Return JSON",
                user_prompt="dave prompt under bob ctx",
                schema=_SampleDecision,
                person_id="dave",
                key_context=_signed_ctx("bob"),
                model_override=stub_model,
            )
            is None
        )
        assert stub_model.calls == []
        assert "event=system1_skipped_context_person_mismatch" in caplog.text
        assert "system1_isolation_check_failed" not in caplog.text

    # Probe 2: dave with key_context=None while bob's context is bound is refused.
    with caplog.at_level(logging.DEBUG), with_key_context(_signed_ctx("bob")):
        caplog.clear()
        assert is_system1_available(agent, person_id="dave", key_context=None) is False
        assert "event=system1_skipped_context_person_mismatch" in caplog.text
        assert "system1_isolation_check_failed" not in caplog.text

    # With dave's own key_context: broker returns StoredKeyState.STORED + owner="person" -> exact event!
    with caplog.at_level(logging.DEBUG):
        caplog.clear()
        assert is_system1_available(agent, person_id="dave", key_context=_signed_ctx("dave")) is False
        assert "event=system1_skipped_personal_key_active" in caplog.text
        assert "system1_isolation_check_failed" not in caplog.text

    # 4. Call-time refusal off-path under bind_model_keys; broker asked twice, exact event logged.
    refusing_broker = _PersonalKeyBroker(refuse_second=True)
    call_time_keys = ModelKeys(refusing_broker, env_lookup={}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: call_time_keys)
    bound_stub = bind_model_keys(
        _FakeStreamModel(),
        well_known_endpoint(EndpointKind.OPENAI),
        call_time_keys,
        provider="openai",
        model_id="gpt-4o-mini",
    )
    orig_select = system1_client.select_system1_model

    def _select_and_clear_cache(*args: Any, **kwargs: Any) -> Any:
        selected = orig_select(*args, **kwargs)
        call_time_keys._cache.clear()  # noqa: SLF001 - simulate expiry between pre-check and provider call
        return selected

    monkeypatch.setattr(system1_client, "select_system1_model", _select_and_clear_cache)
    with caplog.at_level(logging.DEBUG):
        caplog.clear()
        res_frank = await invoke_system1_json_async(
            agent,
            purpose="post_turn",
            system_prompt="Return JSON",
            user_prompt="private frank off-path",
            schema=_SampleDecision,
            person_id="frank",
            key_context=_signed_ctx("frank"),
            model_override=bound_stub,
        )
    assert res_frank is None
    assert bound_stub.calls == []
    assert refusing_broker.calls == 2
    assert "event=model_key_team_keys_refused" in caplog.text
    assert "system1_isolation_check_failed" not in caplog.text
    monkeypatch.setattr(system1_client, "select_system1_model", orig_select)

    # 5. Person with may_use_team_keys=False and NO own_model, even with OPENAI_API_KEY env override set.
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)
    person_settings.set_team_keys("carol", False, by="admin")
    assert person_settings.own_model("carol") is None
    assert is_system1_available(agent, person_id="carol", key_context=_signed_ctx("carol")) is False

    # 6. Settings store missing or raising fails closed.
    no_store_agent = _make_agent(tmp_path, with_storage=False)
    assert is_system1_available(no_store_agent, person_id="bob", key_context=_signed_ctx("bob")) is False

    def _broken_access(_storage: Any) -> Any:
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr("custom_agents.person_model_runtime._access_store", _broken_access)
    assert is_system1_available(agent, person_id="bob", key_context=_signed_ctx("bob")) is False
    monkeypatch.undo()
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)

    # 7. own_model saved between enqueue and execution blocks execution on re-check.
    assert is_system1_available(agent, person_id="erin", key_context=_signed_ctx("erin")) is True
    person_settings.set_own_model(
        "erin",
        PersonModelProfileV1(
            kind=EndpointKind.OPENAI,
            base_url="https://api.openai.com/v1",
            model_id="gpt-4.1",
            supports_images=True,
            context_window_tokens=128_000,
            tested_at_utc=datetime.now(timezone.utc),
        ),
        by="erin",
    )
    assert is_system1_available(agent, person_id="erin", key_context=_signed_ctx("erin")) is False

    # 8. Active personal bundle via PERSON_MODEL_BUNDLE_PORT blocks team System 1 immediately.
    fake_personal_port = SimpleNamespace(
        active_bundle=lambda _agent: SimpleNamespace(model=stub_model),
        model_without_cache_config=lambda m: m,
        team_system1_allowed=lambda *_a, **_kw: False,
    )
    with PERSON_MODEL_BUNDLE_PORT.override(fake_personal_port):
        assert (
            select_system1_model(
                agent, person_id="bob", key_context=_signed_ctx("bob"), model_override=stub_model
            )
            is None
        )

    # 9. ModelKeyNotAllowedError during an in-turn call fails open to None.
    not_allowed_model = _FakeStreamModel(
        raise_error=ModelKeyNotAllowedError(well_known_endpoint(EndpointKind.OPENAI))
    )
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
            person_id="bob",
            key_context=_signed_ctx("bob"),
            model_override=not_allowed_model,
        )
        is None
    )


def test_system1_model_cache_reuses_entries_across_alternating_purposes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify alternating routing/tagging/compression purposes cache per purpose without thrashing."""

    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)
    built_count = 0

    def _fake_build(cfg: Any) -> Any:
        nonlocal built_count
        built_count += 1
        return SimpleNamespace(
            tag=f"built_{built_count}",
            config={"model_id": cfg.model_id, "max_output_tokens": cfg.max_output_tokens},
            get_config=lambda: {"model_id": cfg.model_id},
        )

    monkeypatch.setattr(system1_client, "build_strands_model", _fake_build)
    agent = _make_agent(tmp_path)
    purposes = [(350, 500), (450, 1500), (700, 2500)]
    seen = []
    for _round in range(3):
        for max_tok, timeout_ms in purposes:
            m = select_system1_model(
                agent,
                person_id="bob",
                key_context=_signed_ctx("bob"),
                max_output_tokens=max_tok,
                timeout_ms=timeout_ms,
            )
            assert m is not None
            seen.append(m)

    assert built_count == 3
    assert seen[0] is seen[3] is seen[6]
    assert seen[1] is seen[4] is seen[7]
    assert seen[2] is seen[5] is seen[8]

    # Bumping strands_generation invalidates stale entries cleanly.
    agent.strands_runtime.strands_generation = 2
    rebuilt = select_system1_model(
        agent,
        person_id="bob",
        key_context=_signed_ctx("bob"),
        max_output_tokens=350,
        timeout_ms=500,
    )
    assert rebuilt is not seen[0]
    assert built_count == 4


@pytest.mark.asyncio
async def test_real_secure_tool_broker_service_accepts_system1_person_key_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uncached person System 1 key lookups succeed through a real SecureToolBrokerService with signed identity."""
    from datetime import datetime, timezone
    from aiohttp.test_utils import TestClient, TestServer
    from custom_messages.contracts.model_keys_v1 import EndpointKind
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.enums import RequesterType
    from custom_agents.model_keys import HttpModelKeyBroker
    from custom_agents.person_model_runtime import broker_key_context_from_meta, team_system1_allowed
    from secure_tool_broker.model_key_page import team_model_key_store
    from secure_tool_broker.model_keys import StoredModelKey
    from secure_tool_broker.service import SecureToolBrokerService
    from tests.broker_access_support import (
        BROKER_ROOT,
        TEST_TEAM,
        access_store,
        caller_token,
        linked_gate,
        signed_task_context,
    )

    person_model_runtime.forget_cached_profiles()
    team_model_key_store.cache_clear()
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "files")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(tmp_path / "broker_credentials"))

    store = access_store(tmp_path / "sys1.db")
    endpoint = well_known_endpoint(EndpointKind.OPENAI)
    team_model_key_store(TEST_TEAM).save(
        StoredModelKey(
            address=endpoint.address,
            kind=EndpointKind.OPENAI,
            key="sk-team-live-broker-key-0123456789",
            saved_at=datetime.now(timezone.utc),
            saved_by_person_id="admin-1",
            tested_model_id="gpt-4o-mini",
        )
    )

    app = SecureToolBrokerService(token=BROKER_ROOT, access_gate=linked_gate(store)).build_app()
    async with TestClient(TestServer(app)) as broker:
        broker_url = str(broker.make_url("/")).rstrip("/")
        monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", broker_url)
        monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", caller_token())
        http_broker = HttpModelKeyBroker()
        live_keys = ModelKeys(http_broker, env_lookup=lambda _name: None)
        monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: live_keys)

        agent = _make_agent(tmp_path)
        agent.id = "lead_broker_test"
        agent.named_agent_type = "TeamArchitect"
        agent.team_id = TEST_TEAM

        raw_signed_ctx = signed_task_context(person_id="alice")
        meta = MessageMeta(
            msg_correlation_id="corr_broker",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                canonical_user_id="alice",
                task_context=raw_signed_ctx,
            ),
        )
        ctx = broker_key_context_from_meta(meta, person_id="alice", agent=agent)
        assert ctx is not None
        assert ctx["agent_id"] == "lead_broker_test"
        assert ctx["named_agent_type"] == "TeamArchitect"
        assert ctx["team_id"] == TEST_TEAM

        # Uncached lookup through real SecureToolBrokerService succeeds!
        allowed = await asyncio.to_thread(
            team_system1_allowed,
            agent,
            person_id="alice",
            key_context=ctx,
            system1_provider="openai",
        )
        assert allowed is True

        # Verify the broker would indeed reject a context missing agent_id / named_agent_type.
        bad_ctx = {k: v for k, v in ctx.items() if k not in {"agent_id", "named_agent_type"}}
        resp = await broker.post(
            "/v1/model-keys/lookup",
            headers={"Authorization": f"Bearer {caller_token()}"},
            json={"address": endpoint.address, "context": bad_ctx, "purpose": "chat"},
        )
        assert resp.status == 403
        body = await resp.text()
        assert "does not name the agent" in body


@pytest.mark.asyncio
async def test_gemini_direct_provider_uses_max_output_tokens_and_separates_request_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Direct provider='gemini' emits max_output_tokens for GenerateContentConfig and separates local request ValidationError from output schema errors."""
    from strands.models.gemini import GeminiModel
    from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model

    team_keys = ModelKeys(None, env_lookup={"GEMINI_API_KEY": "AIzaSyTestKey01234567890123456789012"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)

    cfg = StrandsModelFactoryConfig(
        provider="gemini",
        model_id="gemini-2.5-flash",
        temperature=0.0,
        max_output_tokens=300,
        disable_reasoning=True,
    )
    model = build_strands_model(cfg)
    assert isinstance(model, GeminiModel)
    params = model.config.get("params") or {}
    assert params.get("max_output_tokens") == 300
    assert "max_tokens" not in params
    assert params.get("thinking_config") == {"thinking_budget": 0}

    # Exercise real GeminiModel._format_request_config -> google.genai.types.GenerateContentConfig!
    gen_cfg = model._format_request_config(
        tool_specs=None,
        system_prompt="Return JSON",
        params=params,
    )
    assert gen_cfg.max_output_tokens == 300
    assert gen_cfg.thinking_config is not None
    assert gen_cfg.thinking_config.thinking_budget == 0

    # Local request-construction ValidationError inside stream() must log system1_request_config_error, NOT system1_invalid_output.
    class _RequestValidationBoomModel:
        config = {"model_id": "gemini-2.5-flash"}

        def get_config(self) -> dict[str, Any]:
            return dict(self.config)

        async def stream(self, **_kwargs: Any):
            if False:
                yield {}
            _SampleDecision.model_validate({"label": 123, "unexpected_param": True})

    agent = _make_agent(tmp_path, system1={"enabled": "on", "provider": "gemini", "model_id": "gemini-2.5-flash"})
    caplog.set_level(logging.WARNING)
    res = await invoke_system1_json_async(
        agent,
        purpose="routing",
        system_prompt="Return JSON",
        user_prompt="hi",
        schema=_SampleDecision,
        person_id="bob",
        key_context=_signed_ctx("bob"),
        model_override=_RequestValidationBoomModel(),
    )
    assert res is None
    assert any("event=system1_request_config_error" in rec.message for rec in caplog.records)
    assert not any("event=system1_invalid_output" in rec.message for rec in caplog.records)


def test_personal_key_removal_reenables_system1_after_ttl_without_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing a personal key re-enables System 1 once the key-cache TTL elapses without process restart."""
    from custom_messages.contracts.model_keys_v1 import ModelKeyReplyV1, StoredKeyState
    from custom_agents.model_keys import RECHECK_SECONDS
    from custom_agents.person_model_runtime import team_system1_allowed

    now = [1000.0]
    alice_has_personal_anthropic = [True]

    class _FakeBroker:
        def lookup(self, address: str, context: Any, *, purpose: Any = None, **_kw: Any) -> ModelKeyReplyV1:
            if "anthropic" in address and alice_has_personal_anthropic[0]:
                return ModelKeyReplyV1(
                    address=address,
                    state=StoredKeyState.STORED,
                    key="sk-ant-personal-01234567890123456",
                    owner="person",
                    team_keys_allowed=True,
                )
            return ModelKeyReplyV1(
                address=address,
                state=StoredKeyState.STORED,
                key="sk-team-openai-01234567890123456",
                owner="team",
                team_keys_allowed=True,
            )

        def report(self, _report: Any) -> None:
            return None

    keys = ModelKeys(_FakeBroker(), env_lookup=lambda _name: None, clock=lambda: now[0])
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: keys)
    person_model_runtime.forget_cached_profiles()

    agent = _make_agent(tmp_path)
    ctx = _signed_ctx("alice")

    # Alice resolves a personal Anthropic key -> both _cache and _held store it -> System 1 blocked.
    resolved = keys.resolve(well_known_endpoint(EndpointKind.ANTHROPIC), ctx, no_wait=True)
    assert resolved.source.value == "personal"
    assert keys.has_personal_key_for("alice") is True
    assert team_system1_allowed(agent, person_id="alice", key_context=ctx, system1_provider="openai") is False

    # Alice removes her personal key and cache TTL elapses -> _held still retains old value for log
    # scrubbing, but has_personal_key_for and team_system1_allowed re-enable without restart!
    alice_has_personal_anthropic[0] = False
    now[0] += RECHECK_SECONDS + 5.0
    assert keys.has_personal_key_for("alice") is False
    assert team_system1_allowed(agent, person_id="alice", key_context=ctx, system1_provider="openai") is True


def test_documented_non_reasoning_models_and_grok_non_reasoning_classify_without_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every documented recommended model, grok-4.20-0309-non-reasoning, gpt-4o-mini, and Bedrock Haiku IDs resolve cleanly without warnings."""
    from custom_agents.strands_model_factory import (
        is_confirmed_non_reasoning_model,
        is_mandatory_reasoning_model,
    )

    recommended = [
        ("openai", "gpt-4o-mini"),
        ("openai", "gpt-4.1-mini"),
        ("anthropic", "claude-haiku-4-5"),
        ("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("bedrock", "global.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("gemini", "gemini-2.5-flash-lite"),
        ("gemini", "gemini-2.5-flash"),
        ("litellm", "xai/grok-4.20-0309-non-reasoning"),
        ("xai", "grok-4.20-0309-non-reasoning"),
    ]
    caplog.set_level(logging.WARNING)
    for provider, model_id in recommended:
        assert is_mandatory_reasoning_model(model_id) is False, f"unexpected mandatory reasoning: {model_id}"
        assert is_confirmed_non_reasoning_model(model_id) is True, f"not confirmed non-reasoning: {model_id}"
        agent = _make_agent(
            tmp_path,
            system1={"enabled": "on", "provider": provider, "model_id": model_id},
        )
        target = resolve_system1_target(agent)
        assert target is not None
        assert target.post_turn_timeout_ms == 2500

    assert not any("event=system1_non_reasoning_unconfirmed" in rec.message for rec in caplog.records)
    # Reasoning grok-4 dated/reasoning variants remain blocked.
    assert is_mandatory_reasoning_model("grok-4.20-0309-reasoning") is True
    assert is_mandatory_reasoning_model("grok-4-0709") is True


@pytest.mark.asyncio
async def test_reasoning_content_stream_chunks_are_rejected_and_route_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unrecognized model emitting reasoningContent chunks is rejected and its route disabled fail-open."""

    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)
    person_model_runtime.forget_cached_profiles()

    class _ReasoningStreamModel:
        config = {"model_id": "custom-hidden-thinker"}

        def __init__(self) -> None:
            self.calls = 0

        def get_config(self) -> dict[str, Any]:
            return dict(self.config)

        async def stream(self, **_kwargs: Any):
            self.calls += 1
            yield {
                "contentBlockDelta": {
                    "delta": {"reasoningContent": {"reasoningText": {"text": "internal chain of thought"}}}
                }
            }
            yield {"contentBlockDelta": {"delta": {"text": '{"label": "ok"}'}}}

    agent = _make_agent(
        tmp_path,
        system1={"enabled": "on", "provider": "openai", "model_id": "custom-hidden-thinker"},
    )
    model = _ReasoningStreamModel()
    caplog.set_level(logging.WARNING)
    res1 = await invoke_system1_json_async(
        agent,
        purpose="routing",
        system_prompt="Return JSON",
        user_prompt="hi",
        schema=_SampleDecision,
        person_id="bob",
        key_context=_signed_ctx("bob"),
        model_override=model,
    )
    assert res1 is None
    assert model.calls == 1
    assert any("event=system1_reasoning_content_rejected" in rec.message for rec in caplog.records)
    # Route is now marked unsupported fail-open for subsequent calls.
    assert resolve_system1_target(agent) is None


@pytest.mark.asyncio
async def test_post_turn_timeout_setting_team_forwarding_and_isolation_defense_in_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify post_turn_timeout_ms settings/env, strands_team system1 forwarding, and defense-in-depth isolation checks."""
    from access_control.person_settings import PersonSettings
    from custom_agents import strands_agent
    from custom_agents.person_model_runtime import team_system1_allowed
    from custom_agents.strands_team import create_strands_agent
    from runtime_settings.models import System1Settings
    from tests.broker_access_support import access_store

    # 1. post_turn_timeout_ms default, validation, and env override.
    default_s1 = System1Settings()
    assert default_s1.post_turn_timeout_ms == 2500
    with pytest.raises(Exception):
        System1Settings(post_turn_timeout_ms=50)

    monkeypatch.setenv("LLM_SYSTEM1_POST_TURN_TIMEOUT_MS", "4200")
    cfg_dict: dict[str, Any] = {
        "transport": {},
        "llm": {},
        "embedding": {},
        "agent": {},
        "security_layer": {},
        "workspace": {},
        "otel": {},
    }
    _apply_env_overrides(cfg_dict, ignore_nats_env=True)
    assert cfg_dict["llm"]["system1"]["post_turn_timeout_ms"] == 4200

    # 2. Direct regression test for strands_team.create_strands_agent forwarding system1 config into UniversalAgent.
    s1_cfg = {
        "enabled": "on",
        "provider": "openai",
        "model_id": "gpt-4o-mini",
        "timeout_ms": 600,
        "post_turn_timeout_ms": 3100,
        "worker_compression_timeout_ms": 2800,
    }
    captured_agent_kwargs: dict[str, Any] = {}

    class _CapturingUniversalAgent:
        def __init__(self, **kwargs: Any) -> None:
            captured_agent_kwargs.update(kwargs)

    monkeypatch.setattr(strands_agent, "UniversalAgent", _CapturingUniversalAgent)
    create_strands_agent(
        {
            "team_id": "team_s1",
            "named_agent_type": "TeamArchitect",
            "is_team_lead": True,
            "instance_root": str(tmp_path / "inst_s1"),
            "storage_sqlite_path": str(tmp_path / "inst_s1" / "task_history.db"),
            "system1": s1_cfg,
            "tools": [],
        }
    )
    assert captured_agent_kwargs["system1"] == s1_cfg

    # 3. Defense-in-depth isolation checks: may_use_team_keys=False and last_call_used_personal_key().
    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)
    person_model_runtime.forget_cached_profiles()

    agent = _make_agent(tmp_path)
    access_repo = access_store(tmp_path / "sys1.db")
    PersonSettings(access_repo, TEAM).set_team_keys("carol", False, by="admin-1")
    assert (
        team_system1_allowed(
            agent,
            person_id="carol",
            key_context=_signed_ctx("carol"),
            system1_provider="openai",
        )
        is False
    )

    # Even if a model call runs, if last_call_used_personal_key() becomes True during streaming, output is discarded!
    monkeypatch.setattr(system1_client, "last_call_used_personal_key", lambda: True)
    ok_model = _FakeStreamModel(text='{"label": "should_be_discarded"}')
    discarded = await invoke_system1_json_async(
        agent,
        purpose="routing",
        system_prompt="Return JSON",
        user_prompt="hi",
        schema=_SampleDecision,
        person_id="bob",
        key_context=_signed_ctx("bob"),
        model_override=ok_model,
    )
    assert discarded is None

"""Tests for optional llm.system1 settings, schema upgrades, non-reasoning client, and /auth model me isolation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Mapping

import pytest
from pydantic import BaseModel, ConfigDict

from access_control.person_settings import PersonSettings
from custom_agents import person_model_runtime
from custom_agents._ports import PERSON_MODEL_BUNDLE_PORT
from custom_agents.agent_runtime_state import AgentStrandsRuntimeState
from custom_agents.model_keys import ModelKeyNotAllowedError, ModelKeys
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
    is_system1_available,
    resolve_system1_target,
    select_system1_model,
)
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
        "worker_compression_timeout_ms": 2800,
    }


def test_forward_only_config_and_team_transfer_upgrades_inherit_system1_defaults(tmp_path: Path) -> None:
    from config_loader import CONFIG_SCHEMA_VERSION, _migrate_config_dict
    from runtime_settings.instance_config import (
        INSTANCE_CONFIG_SCHEMA_VERSION,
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


def test_provider_non_reasoning_parameters_and_mandatory_reasoning_rejection() -> None:
    assert is_mandatory_reasoning_model("o3-mini") is True
    assert is_mandatory_reasoning_model("openai/o1") is True
    assert is_mandatory_reasoning_model("deepseek-r1-distill") is True
    assert is_mandatory_reasoning_model("gpt-4o-mini") is False
    assert is_mandatory_reasoning_model("gpt-5-mini") is False

    # OpenAI Responses GPT-5 explicitly sends reasoning.effort='none'.
    openai_params = _openai_responses_model_params(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-5-mini",
            max_output_tokens=300,
            disable_reasoning=True,
        )
    )
    assert openai_params["reasoning"] == {"effort": "none"}

    # OpenAI Codex GPT-5 explicitly sends reasoning.effort='none'.
    codex_params = _openai_codex_model_params(
        StrandsModelFactoryConfig(
            provider="openai-codex",
            model_id="gpt-5-mini",
            disable_reasoning=True,
        )
    )
    assert codex_params["reasoning"] == {"effort": "none"}

    # LiteLLM chat_completions sends reasoning_effort='none' for GPT-5 / Gemini 2.5+.
    litellm_gpt5 = _chat_model_params(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="openai/gpt-5-mini",
            disable_reasoning=True,
        ),
        provider="litellm",
    )
    assert litellm_gpt5["reasoning_effort"] == "none"

    litellm_gemini = _chat_model_params(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="google/gemini-2.5-flash-lite",
            disable_reasoning=True,
        ),
        provider="litellm",
    )
    assert litellm_gemini["reasoning_effort"] == "none"

    # Gemini native sets thinking_config.thinking_budget=0 for Gemini 2.5+.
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

    # Anthropic native sets thinking.type='disabled' and max_tokens.
    anth_keys = ModelKeys(None, env_lookup={"ANTHROPIC_API_KEY": "sk-ant-test-0000000000000000"}.get)
    anth_model = _build_anthropic_model(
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
    assert anth_model.get_config()["params"] == {"thinking": {"type": "disabled"}}
    assert anth_model.get_config()["max_tokens"] == 320

    # Mandatory reasoning model on llm.system1 is disabled fail-open with a warning.
    agent = _make_agent(
        system1={"enabled": "on", "provider": "openai", "model_id": "o3-mini"}
    )
    assert resolve_system1_target(agent) is None


@pytest.mark.asyncio
async def test_system1_client_fail_open_cache_free_timeout_and_strict_json(tmp_path: Path) -> None:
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
        model_override=good_model,
    )
    assert result == _SampleDecision(label="resume", score=7)
    assert good_model.calls[0]["cache_config"] is None
    assert good_model.calls[0]["tool_specs"] is None

    # Extra field fails strict extra=forbid schema -> fail-open None.
    extra_model = _FakeStreamModel(text='{"label": "ok", "score": 1, "extra": true}')
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="routing",
            system_prompt="Return JSON",
            user_prompt="hi",
            schema=_SampleDecision,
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
            model_override=slow_model,
        )
        is None
    )


@pytest.mark.asyncio
async def test_system1_personal_model_and_key_isolation_blocks_team_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify C01: personal model, personal key, refused team keys + env key, store errors, and post-enqueue changes."""

    person_model_runtime.forget_cached_profiles()
    agent = _make_agent(tmp_path)
    access = AccessRepository(agent.task_manager.storage_settings)
    person_settings = PersonSettings(access, TEAM)

    # 1. Clean team-key person (bob) is allowed.
    team_keys = ModelKeys(None, env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)
    assert is_system1_available(agent, person_id="bob") is True

    # 2. Person with may_use_team_keys=False and NO own_model, even with OPENAI_API_KEY env override set!
    person_settings.set_team_keys("carol", False, by="admin")
    assert person_settings.own_model("carol") is None
    stub_model = _FakeStreamModel()
    assert is_system1_available(agent, person_id="carol") is False
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="post_turn",
            system_prompt="Return JSON",
            user_prompt="private carol data",
            schema=_SampleDecision,
            person_id="carol",
            model_override=stub_model,
        )
        is None
    )
    assert stub_model.calls == []

    # 3. Person allowed team keys, NO own_model, but saved a personal key on the broker for the endpoint!
    class _PersonalKeyBroker:
        def lookup(
            self,
            address: str,
            context: Mapping[str, Any] | None = None,
            *,
            purpose: ConnectionPurposeV1 = ConnectionPurposeV1.CHAT,
        ) -> ModelKeyReplyV1:
            del purpose
            if (context or {}).get("canonical_user_id") == "dave":
                return ModelKeyReplyV1(
                    address=address,
                    state=StoredKeyState.PRESENT,
                    key="sk-dave-personal-key-0000000000",
                    owner="person",
                    team_keys_allowed=True,
                )
            return ModelKeyReplyV1(
                address=address,
                state=StoredKeyState.PRESENT,
                key="sk-team-stored-key-0000000000",
                owner="team",
                team_keys_allowed=True,
            )

        def report(self, _report: Any) -> None:
            return None

    broker_keys = ModelKeys(_PersonalKeyBroker(), env_lookup={"OPENAI_API_KEY": "sk-team-env-key-0000000000000"}.get)
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: broker_keys)
    signed_ctx = {"canonical_user_id": "dave", "task_context": {"subject_id": "dave"}}
    assert is_system1_available(agent, person_id="dave", key_context=signed_ctx) is False
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="worker_compression",
            system_prompt="Return JSON",
            user_prompt="private dave worker answer",
            schema=_SampleDecision,
            person_id="dave",
            key_context=signed_ctx,
            model_override=stub_model,
        )
        is None
    )
    assert stub_model.calls == []

    # 4. Settings store missing or raising fails closed (returns False, never calls team System 1).
    no_store_agent = _make_agent(tmp_path, with_storage=False)
    assert is_system1_available(no_store_agent, person_id="bob") is False

    def _broken_access(_storage: Any) -> Any:
        raise RuntimeError("sqlite busy")

    monkeypatch.setattr("custom_agents.person_model_runtime._access_store", _broken_access)
    assert is_system1_available(agent, person_id="bob") is False
    monkeypatch.undo()
    monkeypatch.setattr("custom_agents.model_keys.process_model_keys", lambda: team_keys)

    # 5. own_model saved between enqueue and execution blocks execution on re-check.
    assert is_system1_available(agent, person_id="erin") is True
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
    assert is_system1_available(agent, person_id="erin") is False
    assert (
        await invoke_system1_json_async(
            agent,
            purpose="post_turn",
            system_prompt="Return JSON",
            user_prompt="private erin turn",
            schema=_SampleDecision,
            person_id="erin",
            model_override=stub_model,
        )
        is None
    )
    assert stub_model.calls == []

    # 6. Active personal bundle via PERSON_MODEL_BUNDLE_PORT blocks team System 1 immediately.
    fake_personal_port = SimpleNamespace(
        active_bundle=lambda _agent: SimpleNamespace(model=stub_model),
        model_without_cache_config=lambda m: m,
        team_system1_allowed=lambda *_a, **_kw: False,
    )
    with PERSON_MODEL_BUNDLE_PORT.override(fake_personal_port):
        assert select_system1_model(agent, person_id="bob", model_override=stub_model) is None

    # 7. ModelKeyNotAllowedError during an in-turn call fails open to None without failing the turn.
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
            model_override=not_allowed_model,
        )
        is None
    )

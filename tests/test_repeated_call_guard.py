"""Tests for ``agent.repeated_call_guard`` settings, schema, normalization, and runtime guard."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml
from pydantic import BaseModel, ValidationError
from strands import Agent, tool
from strands.hooks import (
    AfterInvocationEvent,
    AfterToolCallEvent,
    BeforeToolCallEvent,
    HookRegistry,
)
from strands.models.model import Model as _StrandsModel
from strands.types.tools import ToolContext

from access_catalog.catalog import load_catalog
from assistant_gateway.onboarding_engine import AGENT_RUNTIME_TEMPLATE_KEYS
from config_loader import (
    build_runtime_config_from_instance_config,
    load_config,
    resolve_agent_type_settings,
)
from custom_agents.repeated_call_guard import (
    ACTION_SCOPED_STATUS_CHECK_EXEMPT_TOOLS,
    ACTION_SCOPED_WAIT_EXEMPT_TOOLS,
    REPEATED_CALL_GUARD_AFTER_RECORD_ORDER,
    REPEATED_CALL_GUARD_AFTER_WARN_ORDER,
    REPEATED_CALL_GUARD_BEFORE_TOOL_ORDER,
    STATUS_CHECK_EXEMPT_TOOLS,
    WAIT_EXEMPT_TOOLS,
    RepeatedCallGuardPlugin,
    compute_result_hash,
)
from custom_agents.runtime_guardrails import WARNING_STAGE_TOOL_CALL_BUDGET_PRESSURE
from custom_agents.runtime_setting_registry import RUNTIME_SETTING_REGISTRY
from custom_agents.runtime_settings_summary import SETTING_WORDS
from custom_agents.sdk.strands.paused_tool_calls import INTERRUPT_STOP_REASON
from custom_messages.contracts.access_v2 import AccessLevel
from runtime_settings.agents import (
    AgentRuntimeDefaultsSettings,
    AgentRuntimeOverrideSettings,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_settings.repeated_call_guard_contract import (
    DEFAULT_REPEATED_CALL_GUARD,
    REPEATED_CALL_GUARD_ENFORCE,
    REPEATED_CALL_GUARD_MODES,
    REPEATED_CALL_GUARD_OBSERVE,
    REPEATED_CALL_GUARD_OFF,
)
from team_transfer.sections import upgrade_records
from team_transfer.settings import SettingsSection
from ua_kernel.transfer.format import SectionDocumentV1


# ---------------------------------------------------------------------------
# Helpers for exercising RepeatedCallGuardPlugin through a real HookRegistry
# ---------------------------------------------------------------------------


def _run_hook_cycle(
    registry: HookRegistry,
    *,
    tool_name: str,
    tool_input: dict[str, Any],
    result: dict[str, Any],
    tool_use_id: str,
    task_id: str = "task_1",
    selected_tool: Any = None,
    pre_cancel_tool: str | None = None,
) -> tuple[BeforeToolCallEvent, AfterToolCallEvent, bool]:
    """Run BeforeToolCallEvent and AfterToolCallEvent through ``registry`` in Strands hook order."""

    tool_use: dict[str, Any] = {
        "toolUseId": tool_use_id,
        "name": tool_name,
        "input": dict(tool_input),
    }
    invocation_state: dict[str, Any] = {
        "turn_decision_structured_output_context": {"task_id": task_id}
    }
    before = BeforeToolCallEvent(
        agent=cast(Any, SimpleNamespace()),
        selected_tool=selected_tool,
        tool_use=cast(Any, tool_use),
        invocation_state=invocation_state,
        cancel_tool=pre_cancel_tool or False,
    )
    for cb in registry.get_callbacks_for(before):
        cb(before)

    cancelled = bool(before.cancel_tool)
    if cancelled:
        cancel_msg = (
            before.cancel_tool
            if isinstance(before.cancel_tool, str)
            else "tool cancelled"
        )
        effective_result: dict[str, Any] = {
            "toolUseId": tool_use_id,
            "status": "error",
            "content": [{"text": cancel_msg}],
        }
    else:
        cancel_msg = None
        effective_result = dict(result)
        effective_result.setdefault("toolUseId", tool_use_id)

    after = AfterToolCallEvent(
        agent=cast(Any, SimpleNamespace()),
        selected_tool=selected_tool,
        tool_use=cast(Any, tool_use),
        invocation_state=invocation_state,
        result=cast(Any, effective_result),
        exception=None,
        cancel_message=cancel_msg,
    )
    for cb in registry.get_callbacks_for(after):
        cb(after)
    return before, after, (not cancelled)


def _end_invocation(registry: HookRegistry, *, paused: bool = False) -> None:
    result = SimpleNamespace(stop_reason=INTERRUPT_STOP_REASON if paused else "end_turn")
    event = AfterInvocationEvent(agent=cast(Any, SimpleNamespace()), result=cast(Any, result))
    for cb in registry.get_callbacks_for(event):
        cb(event)


def _text_result(text: str, *, status: str = "success") -> dict[str, Any]:
    return {"status": status, "content": [{"text": text}]}


def _json_result(payload: Any, *, status: str = "success") -> dict[str, Any]:
    return {"status": status, "content": [{"json": payload}]}


# ---------------------------------------------------------------------------
# Settings, YAML unquoted off, schema, projection & agent wiring
# ---------------------------------------------------------------------------


def test_repeated_call_guard_default_and_allowed_modes() -> None:
    assert DEFAULT_REPEATED_CALL_GUARD == REPEATED_CALL_GUARD_OBSERVE
    assert REPEATED_CALL_GUARD_MODES == (
        REPEATED_CALL_GUARD_OFF,
        REPEATED_CALL_GUARD_OBSERVE,
        REPEATED_CALL_GUARD_ENFORCE,
    )

    defaults = AgentRuntimeDefaultsSettings()
    assert defaults.repeated_call_guard == REPEATED_CALL_GUARD_OBSERVE

    for mode in REPEATED_CALL_GUARD_MODES:
        assert AgentRuntimeDefaultsSettings(repeated_call_guard=mode).repeated_call_guard == mode
        assert AgentRuntimeOverrideSettings(repeated_call_guard=mode).repeated_call_guard == mode

    assert AgentRuntimeOverrideSettings().repeated_call_guard is None

    # Boolean False (YAML 1.1 unquoted `off`) normalizes to "off"; True is refused with allowed modes.
    assert AgentRuntimeDefaultsSettings(repeated_call_guard=False).repeated_call_guard == REPEATED_CALL_GUARD_OFF
    assert AgentRuntimeOverrideSettings(repeated_call_guard=False).repeated_call_guard == REPEATED_CALL_GUARD_OFF

    with pytest.raises(ValidationError, match="off, observe, enforce"):
        AgentRuntimeDefaultsSettings(repeated_call_guard=True)

    with pytest.raises(ValidationError, match="off, observe, enforce"):
        AgentRuntimeOverrideSettings(repeated_call_guard=True)

    with pytest.raises(ValidationError, match="agent.repeated_call_guard"):
        AgentRuntimeDefaultsSettings(repeated_call_guard="strict")

    with pytest.raises(ValidationError, match="agent.repeated_call_guard"):
        AgentRuntimeOverrideSettings(repeated_call_guard="strict")


def test_repeated_call_guard_unquoted_yaml_off_loads_in_both_config_files(tmp_path: Path) -> None:
    """Unquoted ``repeated_call_guard: off`` loads cleanly in instance_config.yaml and config.yaml."""

    base = GatewayInstanceConfig.create(
        instance_name="yaml-off-test",
        instance_root=str(tmp_path),
        team_id="team_yaml_off",
        timezone="UTC",
    )
    raw_yaml = yaml.safe_dump(base.to_yaml_dict(), sort_keys=False)
    # Write unquoted `off` at both top-level agent and per-type override.
    instance_yaml = raw_yaml.replace(
        "repeated_call_guard: observe",
        "repeated_call_guard: off",
    )
    instance_yaml += "\nagent_types:\n  Researcher:\n    agent:\n      repeated_call_guard: off\n"
    instance_path = tmp_path / "instance_config.yaml"
    instance_path.write_text(instance_yaml, encoding="utf-8")

    loaded_instance = GatewayInstanceConfig.load(instance_path)
    assert loaded_instance.agent.repeated_call_guard == REPEATED_CALL_GUARD_OFF
    assert loaded_instance.agent_types["Researcher"].agent.repeated_call_guard == REPEATED_CALL_GUARD_OFF

    # Also test top-level and per-type unquoted off via config.yaml (load_config + resolve).
    config_yaml = (
        "schema_version: 20\n"
        "agent:\n"
        "  repeated_call_guard: off\n"
        "agent_types:\n"
        "  Researcher:\n"
        "    agent:\n"
        "      repeated_call_guard: off\n"
        "  TeamLead:\n"
        "    agent:\n"
        "      repeated_call_guard: enforce\n"
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_yaml, encoding="utf-8")
    loaded_cfg = load_config(str(config_path), search_default_paths=False, ignore_nats_env=True)
    assert resolve_agent_type_settings(loaded_cfg, "DefaultWorker")["repeated_call_guard"] == REPEATED_CALL_GUARD_OFF
    assert resolve_agent_type_settings(loaded_cfg, "Researcher")["repeated_call_guard"] == REPEATED_CALL_GUARD_OFF
    assert resolve_agent_type_settings(loaded_cfg, "TeamLead")["repeated_call_guard"] == REPEATED_CALL_GUARD_ENFORCE

    # Unquoted `on` (YAML boolean True) is refused with the allowed mode names in both loaders.
    bad_instance = raw_yaml.replace("repeated_call_guard: observe", "repeated_call_guard: on")
    bad_instance_path = tmp_path / "bad_instance_config.yaml"
    bad_instance_path.write_text(bad_instance, encoding="utf-8")
    with pytest.raises(ValidationError, match="off, observe, enforce"):
        GatewayInstanceConfig.load(bad_instance_path)

    bad_path = tmp_path / "bad_config.yaml"
    bad_path.write_text("schema_version: 20\nagent:\n  repeated_call_guard: on\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="off, observe, enforce"):
        cfg_bad = load_config(str(bad_path), search_default_paths=False, ignore_nats_env=True)
        resolve_agent_type_settings(cfg_bad, "Researcher")


def test_repeated_call_guard_projection_override_and_upgrade_compatibility(tmp_path: Path) -> None:
    config = GatewayInstanceConfig.create(
        instance_name="guard-test",
        instance_root=str(tmp_path),
        team_id="team_guard",
        timezone="UTC",
    )
    assert config.agent.repeated_call_guard == REPEATED_CALL_GUARD_OBSERVE

    # Simulate an existing 0.10.x / earlier 0.11.x instance_config.yaml without the new field.
    raw = config.to_yaml_dict()
    raw["agent"].pop("repeated_call_guard", None)
    cfg_path = tmp_path / "instance_config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    loaded = GatewayInstanceConfig.load(cfg_path)
    assert loaded.agent.repeated_call_guard == REPEATED_CALL_GUARD_OBSERVE

    runtime_cfg = build_runtime_config_from_instance_config(loaded)
    projected_default = resolve_agent_type_settings(runtime_cfg, "Researcher")
    assert projected_default["repeated_call_guard"] == REPEATED_CALL_GUARD_OBSERVE

    override_raw = loaded.to_yaml_dict()
    override_raw["agent"]["repeated_call_guard"] = REPEATED_CALL_GUARD_ENFORCE
    override_raw.setdefault("agent_types", {})["Researcher"] = {
        "agent": {"repeated_call_guard": REPEATED_CALL_GUARD_OFF}
    }
    loaded_again = GatewayInstanceConfig.model_validate(override_raw)
    runtime_cfg_override = build_runtime_config_from_instance_config(loaded_again)
    assert (
        resolve_agent_type_settings(runtime_cfg_override, "TeamLead")["repeated_call_guard"]
        == REPEATED_CALL_GUARD_ENFORCE
    )
    assert (
        resolve_agent_type_settings(runtime_cfg_override, "Researcher")["repeated_call_guard"]
        == REPEATED_CALL_GUARD_OFF
    )


def test_repeated_call_guard_mode_reaches_created_agent_and_installed_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured mode flows through projection -> create_strands_agent -> build_strands_parts."""

    from custom_agents import strands_team
    from custom_agents.strands_agent_builder import build_strands_parts

    cfg = GatewayInstanceConfig.create(
        instance_name="guard-wire",
        instance_root=str(tmp_path / "inst"),
        team_id="team_wire",
        timezone="UTC",
    )
    raw_cfg = cfg.model_dump(mode="python")
    raw_cfg["agent"]["repeated_call_guard"] = REPEATED_CALL_GUARD_ENFORCE
    projected = resolve_agent_type_settings(
        cast(Any, SimpleNamespace(to_dict=lambda: raw_cfg)),
        "TeamArchitect",
    )
    projected["id"] = "worker_guard"
    projected["name"] = "Worker Guard"
    projected["named_agent_type"] = "TeamArchitect"
    projected["team_id"] = "team_wire"
    projected["workspace_dir"] = str(tmp_path)
    projected["instance_root"] = str(tmp_path)
    projected["task_history_db_path"] = str(tmp_path / "task_history.db")
    projected["storage_sqlite_path"] = str(tmp_path / "state.db")
    projected["agent_type_config"] = {"prompt_template": "Test"}

    monkeypatch.chdir(tmp_path)
    created = strands_team.create_strands_agent(projected)
    assert created.repeated_call_guard == REPEATED_CALL_GUARD_ENFORCE

    captured_hooks: list[Any] = []

    class _CapturingStrandsAgent:
        def __init__(self, *, hooks: list[Any] | None = None, **_: Any) -> None:
            captured_hooks.extend(hooks or [])

    created.strands_runtime.strands_model = object()
    created.strands_runtime.context_engine = None
    created.strands_runtime.context_debug_dump_plugin = None
    monkeypatch.setattr(type(created), "refresh_skills_plugins", lambda self: None)
    monkeypatch.setattr("custom_agents.tool_sync.startup_tools", lambda _agent, tools: list(tools))
    monkeypatch.setattr("custom_agents.tool_sync.install_tool_sync", lambda _agent, _tools, _parts: object())
    monkeypatch.setattr("custom_agents.tool_presentation.index_enabled", lambda _agent: False)
    monkeypatch.setattr("custom_agents.tool_loading.loadable_tools_text", lambda _agent, _cat: "")
    monkeypatch.setattr(
        "custom_agents.access_runtime.runtime_access",
        lambda _agent: SimpleNamespace(catalog=load_catalog()),
    )
    monkeypatch.setattr("custom_agents.model_failover_runtime.retry_strategy_config", lambda _agent: None)
    monkeypatch.setattr("custom_agents.strands_agent_builder.register_prompt_cache_middleware", lambda *a, **k: None)

    build_strands_parts(created, agent_class=_CapturingStrandsAgent)
    guard_hooks = [hook for hook in captured_hooks if isinstance(hook, RepeatedCallGuardPlugin)]
    assert len(guard_hooks) == 1
    assert guard_hooks[0].mode == REPEATED_CALL_GUARD_ENFORCE


def test_repeated_call_guard_schema_transfer_onboarding_and_registry() -> None:
    assert "repeated_call_guard" in AGENT_RUNTIME_TEMPLATE_KEYS
    assert "agent.repeated_call_guard" in SETTING_WORDS

    defn = RUNTIME_SETTING_REGISTRY.get("agent.repeated_call_guard")
    assert defn is not None
    assert defn.value_type == "str"
    assert defn.choices == REPEATED_CALL_GUARD_MODES

    assert SettingsSection.schema_version >= 42
    doc_v41 = SectionDocumentV1(
        section=SettingsSection.name,
        schema_version=41,
        records=[{"path": ["agent", "max_tool_calls_per_task"], "value": 80}],
    )
    upgraded = upgrade_records(doc_v41, SettingsSection.schema_version)
    assert upgraded == [{"path": ["agent", "max_tool_calls_per_task"], "value": 80}]

    schema_path = Path("data/schemas/team-transfer/v1/GatewayInstanceConfig.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    agent_props = schema["$defs"]["AgentRuntimeDefaultsSettings"]["properties"]
    override_props = schema["$defs"]["AgentRuntimeOverrideSettings"]["properties"]
    assert agent_props["repeated_call_guard"]["default"] == REPEATED_CALL_GUARD_OBSERVE
    assert "repeated_call_guard" in override_props

    example = yaml.safe_load(Path("config.example.yaml").read_text(encoding="utf-8"))
    assert example["agent"]["repeated_call_guard"] == REPEATED_CALL_GUARD_OBSERVE


# ---------------------------------------------------------------------------
# Exemption catalog integrity
# ---------------------------------------------------------------------------


def test_exempt_tools_resolve_in_access_catalog_with_expected_levels() -> None:
    catalog = load_catalog()
    for name in sorted(STATUS_CHECK_EXEMPT_TOOLS):
        assert name in catalog.functions, f"Status-check exempt tool {name!r} missing from catalog"
        res = catalog.resolve_function(name, {})
        assert res.level == AccessLevel.READ, f"{name} resolved to {res.level}, expected READ"

    for name, (arg_name, values) in sorted(ACTION_SCOPED_STATUS_CHECK_EXEMPT_TOOLS.items()):
        assert name in catalog.functions, f"Action-scoped exempt tool {name!r} missing from catalog"
        for value in sorted(values):
            res = catalog.resolve_function(name, {arg_name: value})
            assert res.level == AccessLevel.READ, f"{name}({arg_name}={value!r}) resolved to {res.level}"

    for name in sorted(WAIT_EXEMPT_TOOLS):
        assert name in catalog.functions, f"Wait exempt tool {name!r} missing from catalog"
        assert catalog.pauses_task(name, {}) is True

    for name, (arg_name, values) in sorted(ACTION_SCOPED_WAIT_EXEMPT_TOOLS.items()):
        assert name in catalog.functions, f"Action-scoped wait tool {name!r} missing from catalog"
        for value in sorted(values):
            assert catalog.pauses_task(name, {arg_name: value}) is True


# ---------------------------------------------------------------------------
# Core warn/refuse behavior, resets, modes, and exact logging
# ---------------------------------------------------------------------------


def test_enforce_warns_on_third_and_refuses_fourth_and_fifth_with_exact_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log_name = "test.repeated_call_guard.enforce_streak"
    guard = RepeatedCallGuardPlugin(
        agent=SimpleNamespace(id="agent_1"),
        mode=REPEATED_CALL_GUARD_ENFORCE,
        logger_=logging.getLogger(log_name),
    )
    registry = HookRegistry()
    guard.register_hooks(registry)

    caplog.set_level(logging.INFO, logger=log_name)
    secret_arg = "super_secret_argument_value_xyz"
    ran_flags: list[bool] = []
    after_results: list[dict[str, Any]] = []
    before_cancels: list[Any] = []

    for i in range(1, 6):
        before, after, ran = _run_hook_cycle(
            registry,
            tool_name="read_file",
            tool_input={"path": "notes.md", "query": secret_arg},
            result=_text_result("line 1\nline 2"),
            tool_use_id=f"u{i}",
            task_id="task_enforce_5",
        )
        ran_flags.append(ran)
        after_results.append(cast(dict[str, Any], after.result))
        before_cancels.append(before.cancel_tool)

    # Calls 1, 2, 3 ran; calls 4 and 5 were refused before running.
    assert ran_flags == [True, True, True, False, False]
    assert len(after_results[0]["content"]) == 1
    assert len(after_results[1]["content"]) == 1
    assert len(after_results[2]["content"]) == 2
    warning_text = after_results[2]["content"][1]["text"]
    assert "read_file" in warning_text
    assert "3 times in a row" in warning_text
    assert secret_arg not in warning_text

    for refused_msg in before_cancels[3:]:
        assert isinstance(refused_msg, str)
        assert "read_file" in refused_msg
        assert "Change the arguments" in refused_msg
        assert secret_arg not in refused_msg

    # Exact log sequence: 1 warning (count=3) + 2 refusals (count=4, count=5); never argument text.
    messages = [rec.getMessage() for rec in caplog.records if rec.name == log_name]
    assert len(messages) == 3
    assert "event=repeated_call_guard_warning" in messages[0]
    assert "task_id=task_enforce_5" in messages[0]
    assert "tool_name=read_file" in messages[0]
    assert "repeat_count=3" in messages[0]
    assert "event=repeated_call_guard_refused" in messages[1]
    assert "repeat_count=4" in messages[1]
    assert "event=repeated_call_guard_refused" in messages[2]
    assert "repeat_count=5" in messages[2]
    assert all(secret_arg not in msg for msg in messages)


def test_observe_logs_once_for_warn_and_each_later_refusal_without_changing_results(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Streak of 5 in observe logs 1 would_warn (3) and 2 would_refuse (4, 5), zero model changes."""

    log_name = "test.repeated_call_guard.observe_streak"
    guard = RepeatedCallGuardPlugin(
        agent=SimpleNamespace(id="agent_obs"),
        mode=REPEATED_CALL_GUARD_OBSERVE,
        logger_=logging.getLogger(log_name),
    )
    registry = HookRegistry()
    guard.register_hooks(registry)
    caplog.set_level(logging.INFO, logger=log_name)

    secret_arg = "private_token_abc_999"
    for i in range(1, 6):
        before, after, ran = _run_hook_cycle(
            registry,
            tool_name="search_web",
            tool_input={"query": secret_arg},
            result=_text_result("same result"),
            tool_use_id=f"obs_{i}",
            task_id="task_obs_5",
        )
        assert ran is True
        assert not before.cancel_tool
        assert after.result["content"] == [{"text": "same result"}]

    messages = [rec.getMessage() for rec in caplog.records if rec.name == log_name]
    assert len(messages) == 3
    assert "event=repeated_call_guard_would_warn" in messages[0]
    assert "tool_name=search_web" in messages[0]
    assert "task_id=task_obs_5" in messages[0]
    assert "repeat_count=3" in messages[0]
    assert "event=repeated_call_guard_would_refuse" in messages[1]
    assert "repeat_count=4" in messages[1]
    assert "event=repeated_call_guard_would_refuse" in messages[2]
    assert "repeat_count=5" in messages[2]
    assert all(secret_arg not in msg for msg in messages)


def test_off_mode_is_a_complete_noop(caplog: pytest.LogCaptureFixture) -> None:
    log_name = "test.repeated_call_guard.off"
    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_OFF, logger_=logging.getLogger(log_name))
    registry = HookRegistry()
    guard.register_hooks(registry)
    caplog.set_level(logging.DEBUG, logger=log_name)

    for i in range(1, 6):
        before, after, ran = _run_hook_cycle(
            registry,
            tool_name="read_file",
            tool_input={"path": "a.txt"},
            result=_text_result("same"),
            tool_use_id=f"off_{i}",
        )
        assert ran is True
        assert not before.cancel_tool
        assert len(after.result["content"]) == 1

    assert [rec for rec in caplog.records if rec.name == log_name] == []


def test_resets_on_changed_result_changed_args_state_change_and_wait_but_not_cancelled_call() -> None:
    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    registry = HookRegistry()
    guard.register_hooks(registry)

    # 1. Changed result resets count.
    for i in range(1, 3):
        _, _, ran = _run_hook_cycle(
            registry,
            tool_name="read_file",
            tool_input={"path": "a.txt", "start_line": 1, "end_line": 20},
            result=_text_result("v1"),
            tool_use_id=f"r1_{i}",
        )
        assert ran is True
    _, after_changed, ran = _run_hook_cycle(
        registry,
        tool_name="read_file",
        tool_input={"path": "a.txt", "start_line": 1, "end_line": 20},
        result=_text_result("v2"),
        tool_use_id="r1_3",
    )
    assert ran is True
    assert len(after_changed.result["content"]) == 1  # count reset to 1, no warning

    # 2. Nearby line ranges (different exact arguments) must NOT match or trigger a warning.
    for idx, (start, end) in enumerate([(1, 10), (11, 20), (21, 30), (31, 40)], start=1):
        _, after_slice, ran = _run_hook_cycle(
            registry,
            tool_name="read_file",
            tool_input={"path": "big.txt", "start_line": start, "end_line": end},
            result=_text_result("identical chunk"),
            tool_use_id=f"slice_{idx}",
        )
        assert ran is True
        assert len(after_slice.result["content"]) == 1

    # 3. Reach warning (3 identical calls), then an access-cancelled write does NOT reset the streak.
    for i in range(1, 4):
        _, _, ran = _run_hook_cycle(
            registry,
            tool_name="read_file",
            tool_input={"path": "same.txt"},
            result=_text_result("unchanged"),
            tool_use_id=f"same_{i}",
        )
        assert ran is True

    _, _, ran_denied = _run_hook_cycle(
        registry,
        tool_name="write_file",
        tool_input={"path": "same.txt", "content": "new"},
        result=_text_result("denied"),
        tool_use_id="denied_write",
        pre_cancel_tool="Access denied",
    )
    assert ran_denied is False
    _, _, ran_after_denied = _run_hook_cycle(
        registry,
        tool_name="read_file",
        tool_input={"path": "same.txt"},
        result=_text_result("unchanged"),
        tool_use_id="same_4",
    )
    assert ran_after_denied is False  # still refused

    # 4. Successful state-changing call resets the count so read_file runs fresh.
    _, _, ran_write = _run_hook_cycle(
        registry,
        tool_name="write_file",
        tool_input={"path": "same.txt", "content": "updated"},
        result=_text_result("ok"),
        tool_use_id="ok_write",
    )
    assert ran_write is True
    _, after_fresh, ran_fresh = _run_hook_cycle(
        registry,
        tool_name="read_file",
        tool_input={"path": "same.txt"},
        result=_text_result("unchanged"),
        tool_use_id="same_after_write",
    )
    assert ran_fresh is True
    assert len(after_fresh.result["content"]) == 1

    # 5. Identical error results count toward the streak too, and shared_work(action="wait") resets it.
    for i in range(1, 4):
        _, after_err, ran_err = _run_hook_cycle(
            registry,
            tool_name="run_cmd",
            tool_input={"cmd": "false"},
            result=_text_result("exit 1", status="error"),
            tool_use_id=f"err_{i}",
        )
        assert ran_err is True
        if i == 3:
            assert len(after_err.result["content"]) == 2
    _, _, ran_wait = _run_hook_cycle(
        registry,
        tool_name="shared_work",
        tool_input={"action": "wait", "reason": "waiting for lock"},
        result=_text_result("resumed"),
        tool_use_id="sw_wait",
    )
    assert ran_wait is True
    _, _, ran_after_wait = _run_hook_cycle(
        registry,
        tool_name="run_cmd",
        tool_input={"cmd": "false"},
        result=_text_result("exit 1", status="error"),
        tool_use_id="err_after_wait",
    )
    assert ran_after_wait is True


def test_turn_end_clears_streak_while_interrupt_pause_preserves_streak_and_resumed_call() -> None:
    """AfterInvocationEvent clears streaks on normal turn end, preserves across interrupt pause."""

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    registry = HookRegistry()
    guard.register_hooks(registry)

    # Build streak to 3 in turn 1.
    for i in range(1, 4):
        _, _, ran = _run_hook_cycle(
            registry,
            tool_name="list_items",
            tool_input={"folder": "inbox"},
            result=_text_result("[]"),
            tool_use_id=f"t1_{i}",
        )
        assert ran is True

    # Normal turn end clears the streak: turn 2 of the same task may repeat the call.
    _end_invocation(registry, paused=False)
    _, after_t2, ran_t2 = _run_hook_cycle(
        registry,
        tool_name="list_items",
        tool_input={"folder": "inbox"},
        result=_text_result("[]"),
        tool_use_id="t2_1",
    )
    assert ran_t2 is True
    assert len(after_t2.result["content"]) == 1

    # Now build streak to 2, start call 3 which pauses for an approval interrupt (no AfterToolCallEvent).
    _, _, _ = _run_hook_cycle(
        registry,
        tool_name="list_items",
        tool_input={"folder": "inbox"},
        result=_text_result("[]"),
        tool_use_id="t2_2",
    )
    paused_before = BeforeToolCallEvent(
        agent=cast(Any, SimpleNamespace()),
        selected_tool=None,
        tool_use=cast(Any, {"toolUseId": "t2_3_paused", "name": "list_items", "input": {"folder": "inbox"}}),
        invocation_state={"turn_decision_structured_output_context": {"task_id": "task_1"}},
    )
    for cb in registry.get_callbacks_for(paused_before):
        cb(paused_before)
    assert not paused_before.cancel_tool
    _end_invocation(registry, paused=True)

    # Resume runs t2_3_paused again: it must NOT be refused and must count ONCE (reaching count=3, warned).
    before_resume, after_resume, ran_resume = _run_hook_cycle(
        registry,
        tool_name="list_items",
        tool_input={"folder": "inbox"},
        result=_text_result("[]"),
        tool_use_id="t2_3_paused",
    )
    assert ran_resume is True
    assert not before_resume.cancel_tool
    assert len(after_resume.result["content"]) == 2  # warned on 3rd completion

    # Next new call in the resumed turn is 4th -> refused.
    _, _, ran_fourth = _run_hook_cycle(
        registry,
        tool_name="list_items",
        tool_input={"folder": "inbox"},
        result=_text_result("[]"),
        tool_use_id="t2_4",
    )
    assert ran_fourth is False


def test_parallel_calls_passing_third_both_get_warning_and_warning_survives_offloader() -> None:
    """Parallel calls reaching >=3 both get warnings, appended after offloader (order 0)."""

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    registry = HookRegistry()

    def _fake_offloader(event: AfterToolCallEvent) -> None:
        # Runs at order=0.0: replaces raw result with a compact offloaded stub.
        event.result = {
            "toolUseId": event.tool_use["toolUseId"],
            "status": "success",
            "content": [{"text": f"offloaded stub for {event.tool_use['toolUseId']}"}],
        }

    registry.add_callback(AfterToolCallEvent, _fake_offloader)
    guard.register_hooks(registry)
    assert REPEATED_CALL_GUARD_AFTER_RECORD_ORDER < 0.0 < REPEATED_CALL_GUARD_AFTER_WARN_ORDER
    assert REPEATED_CALL_GUARD_BEFORE_TOOL_ORDER < float("inf")

    # Two prior calls establish count=2 (raw results match even though offloader rewrites each differently!).
    for i in range(1, 3):
        _, _, ran = _run_hook_cycle(
            registry,
            tool_name="fetch_doc",
            tool_input={"id": "doc-1"},
            result=_text_result("large raw body"),
            tool_use_id=f"p_{i}",
        )
        assert ran is True

    # Two parallel calls in the same step both pass BeforeToolCallEvent while count == 2.
    inv = {"turn_decision_structured_output_context": {"task_id": "task_par"}}
    b3 = BeforeToolCallEvent(
        agent=cast(Any, SimpleNamespace()),
        selected_tool=None,
        tool_use=cast(Any, {"toolUseId": "p_3", "name": "fetch_doc", "input": {"id": "doc-1"}}),
        invocation_state=inv,
    )
    b4 = BeforeToolCallEvent(
        agent=cast(Any, SimpleNamespace()),
        selected_tool=None,
        tool_use=cast(Any, {"toolUseId": "p_4", "name": "fetch_doc", "input": {"id": "doc-1"}}),
        invocation_state=inv,
    )
    for ev in (b3, b4):
        for cb in registry.get_callbacks_for(ev):
            cb(ev)
        assert not ev.cancel_tool

    # Both complete -> both get the warning appended AFTER the offloader stub!
    for tu in (b3.tool_use, b4.tool_use):
        after = AfterToolCallEvent(
            agent=cast(Any, SimpleNamespace()),
            selected_tool=None,
            tool_use=tu,
            invocation_state=inv,
            result=cast(Any, {"toolUseId": tu["toolUseId"], "status": "success", "content": [{"text": "large raw body"}]}),
            exception=None,
        )
        for cb in registry.get_callbacks_for(after):
            cb(after)
        assert after.result["content"][0]["text"].startswith("offloaded stub")
        assert len(after.result["content"]) == 2
        assert "Repeated call notice:" in after.result["content"][1]["text"]


# ---------------------------------------------------------------------------
# Result normalization precision and bounded memory
# ---------------------------------------------------------------------------


def test_result_comparison_ignores_only_two_exceptions() -> None:
    """Only toolUseId and shell's Duration Seconds header are ignored; all content blocks are hashed verbatim."""

    # 1. toolUseId is ignored, while secondary content blocks (even starting with warning text
    #    or UA warning JSON) are NEVER stripped from compute_result_hash (F10).
    base_mcp = {
        "toolUseId": "tooluse_11111111",
        "status": "success",
        "content": [{"text": "plain body"}],
    }
    different_tool_use_id = {
        "toolUseId": "tooluse_22222222",
        "status": "success",
        "content": [{"text": "plain body"}],
    }
    assert compute_result_hash(base_mcp, tool_name="mcp_tool") == compute_result_hash(
        different_tool_use_id, tool_name="mcp_tool"
    )

    with_notice_1 = {
        "toolUseId": "tooluse_22222222",
        "status": "success",
        "content": [
            {"text": "plain body"},
            {"text": "Repeated call notice: item 1"},
        ],
    }
    with_notice_2 = {
        "toolUseId": "tooluse_33333333",
        "status": "success",
        "content": [
            {"text": "plain body"},
            {"text": "Repeated call notice: item 2"},
        ],
    }
    assert compute_result_hash(base_mcp, tool_name="mcp_tool") != compute_result_hash(
        with_notice_1, tool_name="mcp_tool"
    )
    assert compute_result_hash(with_notice_1, tool_name="mcp_tool") != compute_result_hash(
        with_notice_2, tool_name="mcp_tool"
    )

    with_ua_json_1 = {
        "status": "success",
        "content": [
            {"text": "plain body"},
            {
                "text": json.dumps(
                    {
                        "status": "warning",
                        "warning_stage": WARNING_STAGE_TOOL_CALL_BUDGET_PRESSURE,
                        "message": "90%",
                    }
                )
            },
        ],
    }
    with_ua_json_2 = {
        "status": "success",
        "content": [
            {"text": "plain body"},
            {
                "text": json.dumps(
                    {
                        "status": "warning",
                        "warning_stage": WARNING_STAGE_TOOL_CALL_BUDGET_PRESSURE,
                        "message": "95%",
                    }
                )
            },
        ],
    }
    assert compute_result_hash(with_ua_json_1, tool_name="mcp_tool") != compute_result_hash(
        with_ua_json_2, tool_name="mcp_tool"
    )
    assert compute_result_hash(base_mcp, tool_name="mcp_tool") != compute_result_hash(
        with_ua_json_1, tool_name="mcp_tool"
    )

    # A tool's own warning block as the first content block (even with a UA stage name) is NEVER ignored.
    first_block_warn_1 = _text_result(
        json.dumps({"status": "warning", "warning_stage": WARNING_STAGE_TOOL_CALL_BUDGET_PRESSURE, "used_percent": 91})
    )
    first_block_warn_2 = _text_result(
        json.dumps({"status": "warning", "warning_stage": WARNING_STAGE_TOOL_CALL_BUDGET_PRESSURE, "used_percent": 92})
    )
    assert compute_result_hash(first_block_warn_1, tool_name="monitor") != compute_result_hash(
        first_block_warn_2, tool_name="monitor"
    )

    # An appended block with status='warning' and a non-UA warning_stage is NEVER ignored either.
    other_stage_1 = {
        "status": "success",
        "content": [
            {"text": "summary"},
            {"text": json.dumps({"status": "warning", "warning_stage": 1, "used_percent": 91})},
        ],
    }
    other_stage_2 = {
        "status": "success",
        "content": [
            {"text": "summary"},
            {"text": json.dumps({"status": "warning", "warning_stage": 2, "used_percent": 92})},
        ],
    }
    assert compute_result_hash(other_stage_1, tool_name="monitor") != compute_result_hash(
        other_stage_2, tool_name="monitor"
    )
    assert compute_result_hash(other_stage_1, tool_name="monitor") != compute_result_hash(
        {"status": "success", "content": [{"text": "summary"}]}, tool_name="monitor"
    )

    # 2. Plain text: real shell tool output differing only in Duration Seconds header matches.
    from custom_tools.non_interactive_shell import _format_tool_content

    shell_status_1, shell_content_1 = _format_tool_content(
        [
            {
                "command": "echo ok",
                "executed_command": "echo ok",
                "status": "success",
                "exit_code": 0,
                "rtk_mode": "bypass",
                "termination_reason": "completed",
                "duration_seconds": 5.12e-05,
                "warning": "",
                "output": "ok\n",
                "error": "",
            }
        ]
    )
    shell_status_2, shell_content_2 = _format_tool_content(
        [
            {
                "command": "echo ok",
                "executed_command": "echo ok",
                "status": "success",
                "exit_code": 0,
                "rtk_mode": "bypass",
                "termination_reason": "completed",
                "duration_seconds": 0.483,
                "warning": "",
                "output": "ok\n",
                "error": "",
            }
        ]
    )
    assert compute_result_hash(
        {"status": shell_status_1, "content": shell_content_1}, tool_name="shell"
    ) == compute_result_hash(
        {"status": shell_status_2, "content": shell_content_2}, tool_name="shell"
    )

    # Non-shell tools do NOT ignore even identical shell-formatted Duration Seconds headers.
    assert compute_result_hash(
        {"status": shell_status_1, "content": shell_content_1}, tool_name="file_read"
    ) != compute_result_hash(
        {"status": shell_status_2, "content": shell_content_2}, tool_name="file_read"
    )

    # 3. Every JSON result is compared exactly as returned — no tool has JSON field exceptions.
    brave_1 = {
        "status": "success",
        "artifact_id": "20270101T010101Z-brave-web-search-q",
        "artifact_dir": "/users/u1/tasks/t1/20270101T010101Z-brave-web-search-q",
        "query": "alpha",
        "provider": "brave",
        "result_count": 1,
        "files": {
            "manifest": "/users/u1/tasks/t1/20270101T010101Z-brave-web-search-q/manifest.json",
            "normalized_json": "/users/u1/tasks/t1/20270101T010101Z-brave-web-search-q/brave.normalized.json",
            "raw_json": "/users/u1/tasks/t1/20270101T010101Z-brave-web-search-q/brave.raw.json",
            "markdown": "/users/u1/tasks/t1/20270101T010101Z-brave-web-search-q/brave.md",
        },
        "top_results": [{"title": "Alpha", "url": "https://example.com/a"}],
    }
    brave_2 = {
        **brave_1,
        "artifact_id": "20270101T020202Z-brave-web-search-q",
        "artifact_dir": "/users/u1/tasks/t1/20270101T020202Z-brave-web-search-q",
        "files": {
            "manifest": "/users/u1/tasks/t1/20270101T020202Z-brave-web-search-q/manifest.json",
            "normalized_json": "/users/u1/tasks/t1/20270101T020202Z-brave-web-search-q/brave.normalized.json",
            "raw_json": "/users/u1/tasks/t1/20270101T020202Z-brave-web-search-q/brave.raw.json",
            "markdown": "/users/u1/tasks/t1/20270101T020202Z-brave-web-search-q/brave.md",
        },
    }
    for web_tool in ("brave_web_search_artifact", "brave_llm_context_artifact"):
        assert compute_result_hash(_text_result(json.dumps(brave_1)), tool_name=web_tool) != compute_result_hash(
            _text_result(json.dumps(brave_2)), tool_name=web_tool
        )
        assert compute_result_hash(_json_result(brave_1), tool_name=web_tool) != compute_result_hash(
            _json_result(brave_2), tool_name=web_tool
        )

    shot_1 = {
        "status": "success",
        "artifact_id": "20270101T010101000001Z-crawl4ai-shot",
        "artifact_dir": "/users/u1/tasks/t1/shot1",
        "path": "/users/u1/tasks/t1/shot1/screenshot_1280x720.png",
        "manifest": "/users/u1/tasks/t1/shot1/manifest.json",
        "filename": "screenshot_1280x720.png",
        "bytes": 4096,
    }
    shot_2 = {
        **shot_1,
        "artifact_id": "20270101T020202000002Z-crawl4ai-shot",
        "artifact_dir": "/users/u1/tasks/t1/shot2",
        "path": "/users/u1/tasks/t1/shot2/screenshot_1280x720.png",
        "manifest": "/users/u1/tasks/t1/shot2/manifest.json",
    }
    assert compute_result_hash(
        _text_result(json.dumps(shot_1)), tool_name="capture_web_screenshot"
    ) != compute_result_hash(
        _text_result(json.dumps(shot_2)), tool_name="capture_web_screenshot"
    )

    searx_1 = {
        "status": "success",
        "artifact_id": "20270101T010101000001Z-searxng-search-q",
        "artifact_dir": "/users/u1/tasks/t1/s1",
        "raw_file": "/users/u1/tasks/t1/s1/searxng_results.json",
        "normalized_file": "/users/u1/tasks/t1/s1/searxng_results.normalized.json",
        "manifest": "/users/u1/tasks/t1/s1/manifest.json",
    }
    searx_2 = {
        **searx_1,
        "artifact_id": "20270101T020202000002Z-searxng-search-q",
        "artifact_dir": "/users/u1/tasks/t1/s2",
        "raw_file": "/users/u1/tasks/t1/s2/searxng_results.json",
        "normalized_file": "/users/u1/tasks/t1/s2/searxng_results.normalized.json",
        "manifest": "/users/u1/tasks/t1/s2/manifest.json",
    }
    assert compute_result_hash(_text_result(json.dumps(searx_1)), tool_name="searxng") != compute_result_hash(
        _text_result(json.dumps(searx_2)), tool_name="searxng"
    )

    req_1 = _text_result(json.dumps({"status": "denied", "request_id": "ar_111", "message": "Denied"}))
    req_2 = _text_result(json.dumps({"status": "denied", "request_id": "ar_222", "message": "Denied"}))
    for access_tool in ("request_access", "propose_access_change", "apply_change", "ask_about_change"):
        assert compute_result_hash(req_1, tool_name=access_tool) != compute_result_hash(
            req_2, tool_name=access_tool
        )

    notify_1 = _text_result(
        json.dumps({"status": "success", "notification_id": "n_1", "correlation_id": "notify_1", "message": "hi"})
    )
    notify_2 = _text_result(
        json.dumps({"status": "success", "notification_id": "n_2", "correlation_id": "notify_2", "message": "hi"})
    )
    assert compute_result_hash(notify_1, tool_name="notify_user") != compute_result_hash(
        notify_2, tool_name="notify_user"
    )


def test_mcp_web_broker_and_nested_ua_data_fields_always_count_as_different() -> None:
    """Changing latency_ms, duration, request_id, and artifact_id in MCP/web/broker or nested UA data differs."""

    base_payload = {
        "status": "ok",
        "latency_ms": 100,
        "duration": 0.1,
        "request_id": "req-1",
        "artifact_id": "build-101",
    }
    mutations: list[tuple[str, Any]] = [
        ("latency_ms", 250),
        ("duration", 0.9),
        ("request_id", "req-2"),
        ("artifact_id", "build-102"),
    ]

    # MCP-style tool, external web API tools, broker tool, and unlisted tool get zero field exceptions.
    for tool_name in ("mcp_service_monitor", "exa_search", "exa_get_contents", "use_tools", ""):
        base_json_hash = compute_result_hash(_json_result(base_payload), tool_name=tool_name)
        base_text_hash = compute_result_hash(_text_result(json.dumps(base_payload)), tool_name=tool_name)
        for field, new_val in mutations:
            changed = {**base_payload, field: new_val}
            assert compute_result_hash(_json_result(changed), tool_name=tool_name) != base_json_hash, (
                f"{tool_name!r} JSON block wrongly ignored {field!r}"
            )
            assert compute_result_hash(_text_result(json.dumps(changed)), tool_name=tool_name) != base_text_hash, (
                f"{tool_name!r} JSON text wrongly ignored {field!r}"
            )

    # Nested inside a UA tool's JSON data.
    ua_nested_base = {
        "status": "success",
        "artifact_id": "20270101T010101Z-brave-web-search-q",
        "artifact_dir": "/users/u1/tasks/t1/run1",
        "top_results": [
            {
                "title": "Build status",
                "latency_ms": 100,
                "duration": 0.1,
                "request_id": "req-1",
                "artifact_id": "build-101",
            }
        ],
        "attempted": {
            "latency_ms": 100,
            "duration": 0.1,
            "request_id": "req-1",
            "artifact_id": "build-101",
        },
    }
    ua_nested_hash = compute_result_hash(
        _text_result(json.dumps(ua_nested_base)), tool_name="brave_web_search_artifact"
    )
    for field, new_val in mutations:
        mutated_list_item = {
            **ua_nested_base,
            "top_results": [{**ua_nested_base["top_results"][0], field: new_val}],
        }
        assert (
            compute_result_hash(_text_result(json.dumps(mutated_list_item)), tool_name="brave_web_search_artifact")
            != ua_nested_hash
        ), f"Nested list item {field!r} in brave_web_search_artifact was wrongly ignored"

        mutated_dict_item = {
            **ua_nested_base,
            "attempted": {**ua_nested_base["attempted"], field: new_val},
        }
        assert (
            compute_result_hash(_text_result(json.dumps(mutated_dict_item)), tool_name="brave_web_search_artifact")
            != ua_nested_hash
        ), f"Nested dict {field!r} in brave_web_search_artifact was wrongly ignored"

    # Top-level generated IDs on UA tools always count as different too.
    assert compute_result_hash(
        _text_result(json.dumps({"status": "ok", "request_id": "req-1"})),
        tool_name="brave_web_search_artifact",
    ) != compute_result_hash(
        _text_result(json.dumps({"status": "ok", "request_id": "req-2"})),
        tool_name="brave_web_search_artifact",
    )
    assert compute_result_hash(
        _text_result(json.dumps({"status": "ok", "artifact_id": "art-1"})),
        tool_name="request_access",
    ) != compute_result_hash(
        _text_result(json.dumps({"status": "ok", "artifact_id": "art-2"})),
        tool_name="request_access",
    )


def test_result_normalization_leaves_free_text_and_trailing_line_text_intact() -> None:
    """All free text, arbitrary labels, and shell command output lines always count as different."""

    must_differ_pairs: list[tuple[str, str]] = [
        # Growing grep -c counts next to saved-output paths
        (
            "workspace/tool_results/a.log:1\n/tmp/ua-build/run.log:7",
            "workspace/tool_results/a.log:2\n/tmp/ua-build/run.log:8",
        ),
        # Values joined to saved-output paths with ':', ';', '=', or ','
        (
            "/tmp/ua-build/state.txt:12:status=running",
            "/tmp/ua-build/state.txt:12:status=failed",
        ),
        (
            "exit=1;log=/tmp/ua-x/log",
            "exit=0;log=/tmp/ua-x/log",
        ),
        (
            "42,running,/tmp/ua-x/log",
            "42,failed,/tmp/ua-x/log",
        ),
        # Line-start labels that no UA plain-text tool writes must never be ignored
        ("request_id=41", "request_id=42"),
        ("action_id: approve", "action_id: reject"),
        ("call id: pending", "call id: done"),
        ("output_path: /srv/build-41/app", "output_path: /srv/build-42/app"),
        ("output dir = dist/v1", "output dir = dist/v2"),
        ("elapsed: 10", "elapsed: 20"),
        ("latency: 100 ms", "latency: 200 ms"),
        ("artifact_id=build-101", "artifact_id=build-102"),
        ("Saved Path: /tmp/ua-1/out.txt", "Saved Path: /tmp/ua-2/out.txt"),
        ("Tool Use ID: tooluse_11111111", "Tool Use ID: tooluse_22222222"),
        ("Duration Seconds: 0.11", "Duration Seconds: 2.49"),
        # Unlabelled prefixed IDs and unlabelled saved paths in free text are compared as-is
        ("state: req_pending", "state: req_approved"),
        ("Ref: tooluse_11111111", "Ref: tooluse_22222222"),
        ("Saved in /tmp/ua-1/out.txt", "Saved in /tmp/ua-2/out.txt"),
        ("workspace/tool_results/run1/out.txt", "workspace/tool_results/run2/out.txt"),
        # Mid-line labels and trailing text stay intact
        ("status=ok duration_ms=10", "status=ok duration_ms=20"),
        ("note request_id=req_11111111", "note request_id=req_22222222"),
        ("Duration Seconds: 0.142 status=running", "Duration Seconds: 0.991 status=failed"),
        ("Path: /workspace/a.py", "Path: /workspace/b.py"),
        ("Output: hello", "Output: world"),
    ]
    for first, second in must_differ_pairs:
        assert compute_result_hash(_text_result(first)) != compute_result_hash(_text_result(second)), (
            f"Pair wrongly hashed equal: {first!r} vs {second!r}"
        )
        assert compute_result_hash(_text_result(first), tool_name="shell") != compute_result_hash(
            _text_result(second), tool_name="shell"
        ), f"Pair wrongly hashed equal for shell: {first!r} vs {second!r}"

    # Inside real shell output, command output containing Duration Seconds (even with fake headers) differs!
    from custom_tools.non_interactive_shell import _format_tool_content

    def _shell_result_with_output(output_text: str, duration: float) -> dict[str, Any]:
        status, content = _format_tool_content(
            [
                {
                    "command": "check",
                    "executed_command": "check",
                    "status": "success",
                    "exit_code": 0,
                    "rtk_mode": "bypass",
                    "termination_reason": "completed",
                    "duration_seconds": duration,
                    "warning": "",
                    "output": output_text,
                    "error": "",
                }
            ]
        )
        return {"status": status, "content": content}

    assert compute_result_hash(
        _shell_result_with_output("x\nDuration Seconds: 3\n", 0.1), tool_name="shell"
    ) != compute_result_hash(
        _shell_result_with_output("x\nDuration Seconds: 4\n", 0.2), tool_name="shell"
    )
    assert compute_result_hash(
        _shell_result_with_output("x\nTermination Reason: completed\nDuration Seconds: 3\nWarning: \n", 0.1),
        tool_name="shell",
    ) != compute_result_hash(
        _shell_result_with_output("x\nTermination Reason: completed\nDuration Seconds: 4\nWarning: \n", 0.2),
        tool_name="shell",
    )


def test_shell_deploy_status_changing_output_lines_never_warn_or_refuse_in_real_agent() -> None:
    """Real Strands Agent in enforce mode with real shell formatting: changing output lines never warn or refuse."""

    from custom_tools.non_interactive_shell import _format_tool_content

    call_num = 0

    @tool
    def shell(command: str) -> dict[str, Any]:
        """Return real non_interactive_shell._format_tool_content output with rising deploy metadata."""
        nonlocal call_num
        call_num += 1
        output = f"stage=deploy\nartifact_id=build-{100 + call_num}\nlatency: {100 * call_num} ms\n"
        status, content = _format_tool_content(
            [
                {
                    "command": command,
                    "executed_command": command,
                    "status": "success",
                    "exit_code": 0,
                    "rtk_mode": "bypass",
                    "termination_reason": "completed",
                    "duration_seconds": 0.05 * call_num,
                    "warning": "",
                    "output": output,
                    "error": "",
                }
            ]
        )
        return {"status": status, "content": content}

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    steps = [[(f"dep_{i}", "shell", {"command": "deploy-status"})] for i in range(1, 6)]
    strands_agent = Agent(
        model=_ScriptedStepsModel(steps),
        tools=[shell],
        hooks=[guard],
        callback_handler=None,
    )
    asyncio.run(strands_agent.invoke_async("watch deploy"))

    assert call_num == 5
    results = _collect_tool_results(strands_agent)
    assert set(results) == {f"dep_{i}" for i in range(1, 6)}
    for i in range(1, 6):
        res = results[f"dep_{i}"]
        assert res["status"] == "success"
        text = _result_text(res)
        assert f"artifact_id=build-{100 + i}" in text
        assert f"latency: {100 * i} ms" in text
        assert "Repeated call notice:" not in text
        assert "Refused repeated call" not in text

    # Contrast: identical real shell output differing only in Duration Seconds DOES warn on 3 and refuse on 4.
    same_runs = 0

    @tool(name="shell")
    def shell_unchanged(command: str) -> dict[str, Any]:
        """Return identical command output with different Duration Seconds on each call."""
        nonlocal same_runs
        same_runs += 1
        status, content = _format_tool_content(
            [
                {
                    "command": command,
                    "executed_command": command,
                    "status": "success",
                    "exit_code": 0,
                    "rtk_mode": "bypass",
                    "termination_reason": "completed",
                    "duration_seconds": 0.1 * same_runs,
                    "warning": "",
                    "output": "stage=deploy\nartifact_id=build-101\nlatency: 100 ms\n",
                    "error": "",
                }
            ]
        )
        return {"status": status, "content": content}

    guard2 = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    steps2 = [[(f"same_{i}", "shell", {"command": "deploy-status"})] for i in range(1, 5)]
    strands_agent2 = Agent(
        model=_ScriptedStepsModel(steps2),
        tools=[shell_unchanged],
        hooks=[guard2],
        callback_handler=None,
    )
    asyncio.run(strands_agent2.invoke_async("watch deploy stuck"))

    assert same_runs == 3
    results2 = _collect_tool_results(strands_agent2)
    assert "Repeated call notice:" in _result_text(results2["same_3"])
    assert results2["same_4"]["status"] == "error"
    assert "Refused repeated call to shell" in _result_text(results2["same_4"])


def test_growing_grep_counts_next_to_saved_paths_never_warn_or_refuse_in_real_agent() -> None:
    """Real Strands Agent in enforce mode: rising grep -c counts on saved paths are never warned or refused."""

    call_num = 0

    @tool
    def count_matches(pattern: str) -> str:
        """Return grep -c style counts that rise on every call."""
        nonlocal call_num
        call_num += 1
        return f"workspace/tool_results/a.log:{call_num}\n/tmp/ua-build/run.log:{call_num + 6}"

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    steps = [[(f"g_{i}", "count_matches", {"pattern": "ERROR"})] for i in range(1, 6)]
    strands_agent = Agent(
        model=_ScriptedStepsModel(steps),
        tools=[count_matches],
        hooks=[guard],
        callback_handler=None,
    )
    asyncio.run(strands_agent.invoke_async("watch logs"))

    assert call_num == 5
    results = _collect_tool_results(strands_agent)
    assert set(results) == {f"g_{i}" for i in range(1, 6)}
    for i in range(1, 6):
        res = results[f"g_{i}"]
        assert res["status"] == "success"
        text = _result_text(res)
        assert text == f"workspace/tool_results/a.log:{i}\n/tmp/ua-build/run.log:{i + 6}"
        assert "Repeated call notice:" not in text
        assert "Refused repeated call" not in text


def test_real_searxng_with_changing_saved_results_never_warns_or_refuses_in_real_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real searxng tool in a real Strands Agent (enforce mode): changing saved CSV/JSON never warns or refuses."""

    from custom_tools import web_service_tools as web_tools
    from tests.task_work_support import set_agent_ref

    class _FakeTaskManager:
        current_task_id = "task_searxng_guard"

        def get_task_info(self, _task_id: str):
            return SimpleNamespace(meta=SimpleNamespace(conversation_id="conv_searxng_guard"))

    class _FakeResearchAgent:
        team_id = "team_searxng_guard"
        id = "agent_searxng_guard"
        named_agent_type = "WebResearchAgent"
        task_manager = _FakeTaskManager()
        authorization_config = {"enabled": False}

        def __init__(self, workspace_dir: Path) -> None:
            self.workspace_dir = str(workspace_dir)

    class _FakeHttpResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, *, text: str = "", payload: Any = None) -> None:
            self._payload = payload
            self.text = text if payload is None else json.dumps(payload)

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    set_agent_ref(_FakeResearchAgent(tmp_path))
    monkeypatch.setenv("SEARXNG_BASE_URL", "http://searxng.test:8080")
    monkeypatch.setenv("SEARXNG_TIMEOUT_SECONDS", "5")

    # Case 1: output_format="csv", where a row after the first 4,000 chars changes each call with constant length.
    csv_prefix = "title,url\n" + ("row-static,https://example.com/static-item-0000000000\n" * 80)
    assert len(csv_prefix) > web_tools.DEFAULT_INLINE_CHARS
    csv_calls = 0

    def _fake_csv_post(url: str, **_kwargs: Any) -> _FakeHttpResponse:
        nonlocal csv_calls
        assert url == "http://searxng.test:8080/search"
        csv_calls += 1
        return _FakeHttpResponse(text=f"{csv_prefix}tail-row-{csv_calls},https://example.com/tail-{csv_calls}\n")

    monkeypatch.setattr(web_tools.requests, "post", _fake_csv_post)
    guard_csv = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    csv_args = {"operation": "search", "query": "status csv", "output_format": "csv"}
    csv_agent = Agent(
        model=_ScriptedStepsModel([[(f"sc_{i}", "searxng", csv_args)] for i in range(1, 6)]),
        tools=[web_tools.searxng],
        hooks=[guard_csv],
        callback_handler=None,
    )
    asyncio.run(csv_agent.invoke_async("search csv"))

    assert csv_calls == 5
    csv_results = _collect_tool_results(csv_agent)
    saved_csv_bodies: list[str] = []
    for i in range(1, 6):
        res = csv_results[f"sc_{i}"]
        assert res["status"] == "success"
        text = _result_text(res)
        assert "Repeated call notice:" not in text
        assert "Refused repeated call" not in text
        payload = json.loads(res["content"][0]["text"])
        saved_csv_bodies.append(Path(payload["path"]).read_text(encoding="utf-8"))
    assert len(set(saved_csv_bodies)) == 5

    # Case 2: output_format="json" with max_results=5, where only the 6th saved result changes each call.
    static_top_five = [
        {"title": f"Top {k}", "url": f"https://example.com/top-{k}", "content": f"snippet {k}"}
        for k in range(1, 6)
    ]
    json_calls = 0

    def _fake_json_post(url: str, **_kwargs: Any) -> _FakeHttpResponse:
        nonlocal json_calls
        assert url == "http://searxng.test:8080/search"
        json_calls += 1
        return _FakeHttpResponse(
            payload={
                "query": "status json",
                "number_of_results": 6,
                "results": [
                    *static_top_five,
                    {
                        "title": f"Sixth v{json_calls}",
                        "url": f"https://example.com/sixth-{json_calls}",
                        "content": f"changing body {json_calls}",
                    },
                ],
            }
        )

    monkeypatch.setattr(web_tools.requests, "post", _fake_json_post)
    guard_json = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    json_args = {"operation": "search", "query": "status json", "output_format": "json", "max_results": 5}
    json_agent = Agent(
        model=_ScriptedStepsModel([[(f"sj_{i}", "searxng", json_args)] for i in range(1, 6)]),
        tools=[web_tools.searxng],
        hooks=[guard_json],
        callback_handler=None,
    )
    asyncio.run(json_agent.invoke_async("search json"))

    assert json_calls == 5
    json_results = _collect_tool_results(json_agent)
    saved_sixth_titles: list[str] = []
    for i in range(1, 6):
        res = json_results[f"sj_{i}"]
        assert res["status"] == "success"
        text = _result_text(res)
        assert "Repeated call notice:" not in text
        assert "Refused repeated call" not in text
        payload = json.loads(res["content"][0]["text"])
        raw_saved = json.loads(Path(payload["raw_file"]).read_text(encoding="utf-8"))
        saved_sixth_titles.append(raw_saved["results"][5]["title"])
    assert saved_sixth_titles == [f"Sixth v{i}" for i in range(1, 6)]


def test_monitoring_tool_warning_result_never_warns_or_refuses_in_real_agent() -> None:
    """Real Strands Agent in enforce mode: a tool's own warning JSON rising each call is never ignored or refused."""

    # Case 1: monitoring tool with numeric warning_stage and rising used_percent.
    call_n = 0

    @tool
    def check_disk_pressure(host: str) -> str:
        """Return a monitoring JSON warning whose values rise on every call."""
        nonlocal call_n
        call_n += 1
        return json.dumps(
            {
                "status": "warning",
                "warning_stage": call_n,
                "used_percent": 90 + call_n,
                "host": host,
            }
        )

    guard1 = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    agent1 = Agent(
        model=_ScriptedStepsModel([[(f"m1_{i}", "check_disk_pressure", {"host": "db-1"})] for i in range(1, 6)]),
        tools=[check_disk_pressure],
        hooks=[guard1],
        callback_handler=None,
    )
    asyncio.run(agent1.invoke_async("check disk"))

    assert call_n == 5
    results1 = _collect_tool_results(agent1)
    for i in range(1, 6):
        res = results1[f"m1_{i}"]
        assert res["status"] == "success"
        text = _result_text(res)
        assert f'"used_percent": {90 + i}' in text
        assert "Repeated call notice:" not in text
        assert "Refused repeated call" not in text

    # Case 2: even if a tool's own first block uses a UA warning_stage name, it is NOT skipped.
    call_k = 0

    @tool
    def check_budget_mirror(scope: str) -> str:
        """Return a first-block warning using a UA warning_stage value with rising usage."""
        nonlocal call_k
        call_k += 1
        return json.dumps(
            {
                "status": "warning",
                "warning_stage": WARNING_STAGE_TOOL_CALL_BUDGET_PRESSURE,
                "used_percent": 90 + call_k,
                "scope": scope,
            }
        )

    guard2 = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    agent2 = Agent(
        model=_ScriptedStepsModel([[(f"m2_{i}", "check_budget_mirror", {"scope": "prod"})] for i in range(1, 6)]),
        tools=[check_budget_mirror],
        hooks=[guard2],
        callback_handler=None,
    )
    asyncio.run(agent2.invoke_async("check mirror"))

    assert call_k == 5
    results2 = _collect_tool_results(agent2)
    for i in range(1, 6):
        res = results2[f"m2_{i}"]
        assert res["status"] == "success"
        text = _result_text(res)
        assert f'"used_percent": {90 + i}' in text
        assert "Repeated call notice:" not in text
        assert "Refused repeated call" not in text


def test_result_normalization_preserves_domain_ids_timestamps_run_id_and_deep_changes() -> None:
    """Every meaningful difference — including bare UUIDs, updated_at, run_id, and depth > 16 — hashes differently."""

    base = _json_result(
        {
            "id": "550e8400-e29b-41d4-a716-446655440000",
            "updated_at": "2027-01-01T00:00:00Z",
            "modified_at": "2027-01-01T00:00:00Z",
            "next_run_at": "2027-01-01T01:00:00Z",
            "run_id": "run_001",
            "exit_code": 0,
            "count": 3,
            "path": "/workspace/app/main.py",
        }
    )
    base_hash = compute_result_hash(base)

    mutations: list[tuple[str, Any]] = [
        ("id", "660e8400-e29b-41d4-a716-446655440001"),
        ("updated_at", "2027-01-01T00:05:00Z"),
        ("modified_at", "2027-01-01T00:05:00Z"),
        ("next_run_at", "2027-01-01T02:00:00Z"),
        ("run_id", "run_002"),
        ("exit_code", 1),
        ("count", 4),
        ("path", "/workspace/app/other.py"),
    ]
    for field, new_val in mutations:
        mutated_payload = dict(base["content"][0]["json"])
        mutated_payload[field] = new_val
        assert compute_result_hash(_json_result(mutated_payload)) != base_hash, (
            f"Mutation to {field!r} was wrongly masked as identical"
        )

    # Bare UUIDs and bare ISO timestamps in plain text are also preserved verbatim.
    assert compute_result_hash(
        _text_result("record 550e8400-e29b-41d4-a716-446655440000 at 2027-01-01T00:00:00Z")
    ) != compute_result_hash(
        _text_result("record 660e8400-e29b-41d4-a716-446655440001 at 2027-01-01T00:00:00Z")
    )
    assert compute_result_hash(
        _text_result("modified 2027-01-01T00:00:00Z")
    ) != compute_result_hash(
        _text_result("modified 2027-01-01T00:01:00Z")
    )

    # Difference below depth 16 (depth 20) must hash differently, never collapse to a constant.
    def _nest(leaf: str, depth: int = 20) -> dict[str, Any]:
        node: Any = {"leaf": leaf}
        for _ in range(depth):
            node = {"child": node}
        return node

    assert compute_result_hash(_json_result(_nest("a"))) != compute_result_hash(_json_result(_nest("b")))
    assert compute_result_hash(_json_result(_nest("a"))) == compute_result_hash(_json_result(_nest("a")))

    # Status change ("success" vs "error") must hash differently.
    assert compute_result_hash(_text_result("ok", status="success")) != compute_result_hash(
        _text_result("ok", status="error")
    )


def test_guard_state_stays_bounded_in_memory_over_many_distinct_calls() -> None:
    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    registry = HookRegistry()
    guard.register_hooks(registry)

    for i in range(500):
        _run_hook_cycle(
            registry,
            tool_name="read_file",
            tool_input={"path": f"file_{i}.txt"},
            result=_text_result(f"content_{i}"),
            tool_use_id=f"mem_{i}",
        )

    assert len(guard._pending_warnings) == 0
    assert len(guard._script_parents_with_inner) == 0
    assert guard._streak is not None
    assert guard._streak.count == 1


# ---------------------------------------------------------------------------
# Helpers for real Strands Agent integration tests
# ---------------------------------------------------------------------------


class _ScriptedStepsModel(_StrandsModel):
    """Real Strands Model subclass that emits scripted tool-use steps and then ends the turn."""

    def __init__(
        self,
        steps: list[list[tuple[str, str, dict[str, Any]]]],
        *,
        final_tool_call: tuple[str, dict[str, Any]] | None = None,
    ) -> None:
        self.steps = steps
        self.final_tool_call = final_tool_call
        self.step = 0

    def update_config(self, **config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted"}

    async def structured_output(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise AssertionError("No structured_output call expected")
        yield {}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.step += 1
        yield {"messageStart": {"role": "assistant"}}
        if self.step <= len(self.steps):
            for tool_use_id, name, arguments in self.steps[self.step - 1]:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": tool_use_id, "name": name}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(arguments)}}}}
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        if self.final_tool_call is not None:
            tool_name, arguments = self.final_tool_call
            self.final_tool_call = None
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "final_so", "name": tool_name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(arguments)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "done"}}}
        yield {"contentBlockStop": {"contentBlockIndex": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}


def _collect_tool_results(agent: Agent) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for message in agent.messages:
        for block in message.get("content") or ():
            if "toolResult" in block:
                tr = block["toolResult"]
                found[tr["toolUseId"]] = tr
    return found


def _result_text(result: dict[str, Any]) -> str:
    return "\n".join(block.get("text", "") for block in result.get("content") or () if "text" in block)


# ---------------------------------------------------------------------------
# Linear normalization on 1,000,000-character results
# ---------------------------------------------------------------------------


def test_normalization_is_linear_on_one_million_char_results() -> None:
    """1,000,000 chars of unbroken text, prose, and nested JSON hash in linear time."""

    base64_1m = "AbCdEf01/23+45/6789=" * 50_000
    base64_1m_changed = base64_1m[:-1] + "Z"

    minified_1m = ("function(a,b){return(a+b)*2;}" * 34_483)[:1_000_000]
    minified_with_marker = minified_1m[:500_000] + "tool_results/abc" + minified_1m[500_016:]
    minified_with_marker_changed = minified_with_marker[:-1] + "!"

    para = (
        "Termination Reason: completed\n"
        "Duration Seconds: 0.14\n"
        "Warning: \n"
        "Output: The service completed its check on workspace/app/main.py with zero errors.\n"
    )
    prose_1m = (para * (1_000_000 // len(para) + 1))[:1_000_000]

    items = [
        {"id": f"item-{i}", "duration_ms": i, "meta": {"tags": ["a", "b"], "nested": {"k": i, "v": "x" * 24}}}
        for i in range(8_200)
    ]
    nested_json_1m = json.dumps({"status": "ok", "artifact_id": "art-1", "items": items})
    assert len(base64_1m) == 1_000_000
    assert len(minified_1m) == 1_000_000
    assert len(prose_1m) == 1_000_000
    assert len(nested_json_1m) >= 1_000_000

    # Generous limit (5s total across all inputs) that any quadratic pattern cannot meet.
    t0 = time.perf_counter()
    h_b64_a = compute_result_hash(_text_result(base64_1m), tool_name="shell")
    h_b64_b = compute_result_hash(_text_result(base64_1m_changed), tool_name="shell")
    h_min_a = compute_result_hash(_text_result(minified_with_marker), tool_name="shell")
    h_min_b = compute_result_hash(_text_result(minified_with_marker_changed), tool_name="shell")
    h_prose = compute_result_hash(_text_result(prose_1m), tool_name="shell")
    h_json = compute_result_hash(_text_result(nested_json_1m), tool_name="brave_web_search_artifact")
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"Normalization was too slow on 1M-char inputs: {elapsed:.2f}s"
    # Real changes at the end of 1M-char unbroken strings are never hidden.
    assert h_b64_a != h_b64_b
    assert h_min_a != h_min_b
    assert h_prose != h_json

    # Also prove through a real Strands Agent in observe mode with 200,000 chars of unbroken minified code.
    minified_200k = minified_1m[:200_000]

    @tool
    def fetch_bundle() -> str:
        """Return a large minified bundle without spaces."""
        return minified_200k

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_OBSERVE)
    strands_agent = Agent(
        model=_ScriptedStepsModel([[("m_1", "fetch_bundle", {})]]),
        tools=[fetch_bundle],
        hooks=[guard],
        callback_handler=None,
    )
    t_agent = time.perf_counter()
    asyncio.run(strands_agent.invoke_async("fetch"))
    assert time.perf_counter() - t_agent < 3.0
    results = _collect_tool_results(strands_agent)
    assert results["m_1"]["status"] == "success"
    assert _result_text(results["m_1"]) == minified_200k


# ---------------------------------------------------------------------------
# Callback errors and deeply nested results never fail or alter tool calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [REPEATED_CALL_GUARD_OBSERVE, REPEATED_CALL_GUARD_ENFORCE])
def test_deeply_nested_result_and_hash_error_leave_tool_result_intact_in_real_agent(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """100,000 nested brackets and a raising compute_result_hash never fail a tool call."""

    deep_brackets = "[" * 100_000 + "]" * 100_000

    @tool
    def return_deep() -> str:
        """Return 100,000 nested brackets."""
        return deep_brackets

    log_name = f"test.repeated_call_guard.c12.{mode}"
    guard = RepeatedCallGuardPlugin(
        agent=SimpleNamespace(id="agent_c12"),
        mode=mode,
        logger_=logging.getLogger(log_name),
    )
    agent_deep = Agent(
        model=_ScriptedStepsModel([[("d1", "return_deep", {})]]),
        tools=[return_deep],
        hooks=[guard],
        callback_handler=None,
    )
    asyncio.run(agent_deep.invoke_async("go"))
    res_deep = _collect_tool_results(agent_deep)["d1"]
    assert res_deep["status"] == "success"
    assert _result_text(res_deep) == deep_brackets

    # Now patch compute_result_hash to raise during a real agent run: original result survives,
    # warning logs tool_name + task_id + error_type (no args/result), and streak is cleared.
    secret_arg = "secret_payload_c12"
    secret_res = "secret_tool_output_c12"

    @tool
    def do_work(note: str) -> str:
        """Execute work and return output."""
        return f"{secret_res}:{note}"

    guard2 = RepeatedCallGuardPlugin(
        agent=SimpleNamespace(id="agent_c12_err"),
        mode=mode,
        logger_=logging.getLogger(log_name),
    )
    # Seed a prior streak so we can assert the error clears it.
    guard2._streak = cast(Any, SimpleNamespace(tool_name="old", call_fp="fp", result_hash="h", count=3))
    monkeypatch.setattr(
        "custom_agents.repeated_call_guard.compute_result_hash",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("hash exploded")),
    )
    caplog.clear()
    caplog.set_level(logging.WARNING, logger=log_name)
    agent_err = Agent(
        model=_ScriptedStepsModel([[("e1", "do_work", {"note": secret_arg})]]),
        tools=[do_work],
        hooks=[guard2],
        callback_handler=None,
    )
    asyncio.run(agent_err.invoke_async("go"))
    res_err = _collect_tool_results(agent_err)["e1"]
    assert res_err["status"] == "success"
    assert _result_text(res_err) == f"{secret_res}:{secret_arg}"
    assert guard2._streak is None

    warnings = [rec.getMessage() for rec in caplog.records if rec.name == log_name]
    assert any(
        "event=repeated_call_guard_error" in msg
        and "tool_name=do_work" in msg
        and "task_id=" in msg
        and "error_type=RuntimeError" in msg
        for msg in warnings
    )
    assert all(secret_arg not in msg and secret_res not in msg and "hash exploded" not in msg for msg in warnings)


def test_observe_mode_never_fails_or_alters_tool_calls_when_any_callback_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every guard callback fails open in observe mode and never mutates the call or result."""

    @tool
    def echo_value(value: str) -> str:
        """Echo the input value."""
        return f"echo:{value}"

    # 1. before_tool_call failure (_compute_call_fingerprint raises).
    guard_before = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_OBSERVE)
    monkeypatch.setattr(
        "custom_agents.repeated_call_guard._compute_call_fingerprint",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("fp boom")),
    )
    agent1 = Agent(
        model=_ScriptedStepsModel([[("b1", "echo_value", {"value": "ok1"})]]),
        tools=[echo_value],
        hooks=[guard_before],
        callback_handler=None,
    )
    asyncio.run(agent1.invoke_async("go"))
    r1 = _collect_tool_results(agent1)["b1"]
    assert r1["status"] == "success"
    assert r1["content"] == [{"text": "echo:ok1"}]

    # 2. _after_tool_call_warn in observe mode never mutates result even if a pending warning exists,
    #    and _after_invocation failure never raises out of invoke_async.
    monkeypatch.undo()
    guard_obs = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_OBSERVE)
    guard_obs._pending_warnings["w1"] = "should never be appended in observe"
    monkeypatch.setattr(
        "custom_agents.repeated_call_guard.call_paused",
        lambda _result: (_ for _ in ()).throw(RuntimeError("after_invocation boom")),
    )
    agent2 = Agent(
        model=_ScriptedStepsModel([[("w1", "echo_value", {"value": "ok2"})]]),
        tools=[echo_value],
        hooks=[guard_obs],
        callback_handler=None,
    )
    asyncio.run(agent2.invoke_async("go"))
    r2 = _collect_tool_results(agent2)["w1"]
    assert r2["status"] == "success"
    assert r2["content"] == [{"text": "echo:ok2"}]


# ---------------------------------------------------------------------------
# Real AccessDecisionHook + Cedar + SQLite one-time grant safety
# ---------------------------------------------------------------------------


def _make_access_ua_agent(
    tmp_path: Path,
    *,
    agent_type: str = "WebResearchAgent",
    task_id: str = "task-guard-a2",
    tools: list[Any] | None = None,
    build_service: bool = True,
) -> tuple[SimpleNamespace, Any, Any, Any]:
    from access_control.cedar import CedarAccessClient
    from access_control.decisions import AccessService
    from access_control.entities import PersonPrincipal
    from custom_agents import access_runtime
    from custom_agents.agent_runtime_state import (
        AgentPendingWorkState,
        AgentProtocol1Collaborators,
        AgentRuntimeHousekeepingState,
        AgentStoreRegistry,
        AgentStrandsRuntimeState,
        AgentTurnExecutionState,
        AgentWorkerPoolState,
    )
    from storage.access_repository import AccessRepository
    from storage.config import resolve_storage_settings
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.cedar_test_support import CEDAR_BINARY
    from tests.task_work_support import bind_task, set_agent_ref

    team = "team-guard-a2"
    owner = PersonPrincipal("user-1", team, ("owner",))
    forget_task_context_keys()
    use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    signed = signed_task_token(owner.person_id, team_id=team, roles=owner.roles, root_task_id=task_id)
    meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed), conversation_id="conv-a2")
    task_manager = SimpleNamespace(
        storage_settings=storage,
        current_task_id=task_id,
        get_task_info=lambda _tid: SimpleNamespace(meta=meta),
        add_task_terminal_callback=lambda _cb: None,
        add_task_release_callback=lambda _cb: None,
        task_archive_repository=SimpleNamespace(get_archived_task=lambda *_a, **_k: None),
    )
    bind_task(task_id)
    ua = SimpleNamespace(
        id=f"agent-{agent_type}",
        named_agent_type=agent_type,
        team_id=team,
        is_team_lead=False,
        access_role="worker",
        authorization_config={"enabled": build_service, "cedar_binary_path": str(CEDAR_BINARY)},
        task_manager=task_manager,
        instance_root=None,
        work_id=signed.bound_to.request_id,
        logger=logging.getLogger(f"test.guard.{agent_type}"),
        stores=AgentStoreRegistry(),
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        tool_filter={},
        default_tools=(),
        tools=list(tools or ()),
    )
    set_agent_ref(ua)
    repo = AccessRepository(storage)
    service = (
        AccessService(
            store=repo,
            catalog=load_catalog(None),
            cedar=CedarAccessClient(binary=str(CEDAR_BINARY)),
            team_id=team,
        )
        if build_service
        else None
    )
    return ua, repo, service, owner


def test_refused_repeat_spends_no_one_time_grant_or_access_work_with_real_access_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real AccessDecisionHook + Cedar + SQLite ONE_TIME grant stays unspent on a refused repeat."""

    from tests.cedar_test_support import CEDAR_BINARY

    if not CEDAR_BINARY.exists():
        pytest.skip("Cedar authorizer binary not built")

    from custom_agents import access_runtime
    from custom_agents.access_runtime import AccessDecisionHook
    from custom_agents.runtime_guardrails import RuntimeGuardrailsPlugin
    from custom_messages.contracts.access_v2 import (
        GrantLifetime,
        GrantStatus,
        GrantV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from tests.broker_access_support import forget_task_context_keys

    calls_ran: list[dict[str, Any]] = []

    @tool
    def publish_single_page_site(title: str) -> str:
        """Publish a page with the given title."""
        calls_ran.append({"title": title})
        return f"published:{title}"

    ua, repo, service, owner = _make_access_ua_agent(tmp_path, tools=[publish_single_page_site])
    try:
        # Grant 4 ONE_TIME uses of fn:publishing (WRITE) for this worker & task.
        now = datetime.now(timezone.utc)
        for idx in range(1, 5):
            repo.create(
                GrantV1(
                    grant_id=f"grant_once_{idx}",
                    team_id=ua.team_id,
                    subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{ua.team_id}/{ua.named_agent_type}"),
                    target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
                    level=AccessLevel.WRITE,
                    lifetime=GrantLifetime.ONE_TIME,
                    status=GrantStatus.ACTIVE,
                    for_person_id=owner.person_id,
                    task_id=ua.work_id,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner.person_id),
                    created_at_utc=now,
                    reason="test one-time publish",
                    uses_remaining=1,
                )
            )

        # Spy on access_runtime._decide_call_outcome to prove zero access/broker work on call 4.
        decide_calls: list[str] = []
        orig_decide = access_runtime._decide_call_outcome

        def _spy_decide(*args: Any, **kwargs: Any) -> Any:
            decide_calls.append(str(args[1] if len(args) > 1 else kwargs.get("function")))
            return orig_decide(*args, **kwargs)

        monkeypatch.setattr(access_runtime, "_decide_call_outcome", _spy_decide)

        guard = RepeatedCallGuardPlugin(agent=ua, mode=REPEATED_CALL_GUARD_ENFORCE)
        guardrails = RuntimeGuardrailsPlugin(structured_output_failure_threshold=2, max_tool_calls=20)
        access_hook = AccessDecisionHook(ua)
        emitted_actions: list[dict[str, Any]] = []
        orig_emit = access_hook._emit_action

        def _spy_emit(*args: Any, **kwargs: Any) -> Any:
            emitted_actions.append(dict(kwargs))
            return orig_emit(*args, **kwargs)

        monkeypatch.setattr(access_hook, "_emit_action", _spy_emit)

        # Register AccessDecisionHook BEFORE guard in list to prove hook order (50.0 < +inf) governs execution.
        steps = [[(f"pub_{i}", "publish_single_page_site", {"title": "same-doc"})] for i in range(1, 5)]
        strands_agent = Agent(
            model=_ScriptedStepsModel(steps),
            tools=[publish_single_page_site],
            hooks=[access_hook, guardrails, guard],
            callback_handler=None,
        )
        inv_state: dict[str, Any] = {
            "turn_decision_structured_output_context": {"task_id": ua.task_manager.current_task_id}
        }
        asyncio.run(strands_agent.invoke_async("publish", invocation_state=inv_state))

        # 1. Tool executed only 3 times; call 4 was refused before running.
        assert len(calls_ran) == 3

        # 2. AccessDecisionHook._decide_call_outcome ran only 3 times (zero access work on call 4).
        assert len(decide_calls) == 3

        # 3. Exactly 3 ONE_TIME grants were consumed (uses_remaining=0); the 4th stays ACTIVE with 1 use left!
        grants = [repo.get(f"grant_once_{idx}") for idx in range(1, 5)]
        assert all(g is not None for g in grants)
        uses = [g.uses_remaining for g in grants if g is not None]
        assert uses.count(0) == 3
        assert uses.count(1) == 1
        assert all(g.status is GrantStatus.ACTIVE for g in grants if g is not None)

        # 4. Call 4 is still recorded as a tool call that did not run (status error + cancelled_by_hook telemetry).
        results = _collect_tool_results(strands_agent)
        assert set(results) == {"pub_1", "pub_2", "pub_3", "pub_4"}
        assert results["pub_3"]["status"] == "success"
        assert "Repeated call notice:" in _result_text(results["pub_3"])
        assert results["pub_4"]["status"] == "error"
        assert "Refused repeated call to publish_single_page_site" in _result_text(results["pub_4"])
        assert inv_state["request_state"][RuntimeGuardrailsPlugin._TOOL_CALL_COUNT_KEY] == 4
        assert any(
            ev.get("raw_tool_use_id") == "pub_4"
            and ev.get("status") == "cancelled"
            and ev.get("error_kind") == "cancelled_by_hook"
            for ev in emitted_actions
        )
    finally:
        service.cedar.close()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


# ---------------------------------------------------------------------------
# Exemptions, call_tool, run_tool_script, parallel, resumed & concurrent tasks
# ---------------------------------------------------------------------------


def test_exempt_tools_and_structured_output_are_never_refused_with_real_agent() -> None:
    """wait, long_wait, shared_work(wait/check), status checks, and structured output are exempt."""

    class _TurnAnswer(BaseModel):
        answer: str

    counts: dict[str, int] = {}

    @tool
    def wait(seconds: int = 1) -> str:
        """Wait for time to elapse."""
        counts["wait"] = counts.get("wait", 0) + 1
        return "waited"

    @tool
    def long_wait(seconds: int = 60) -> str:
        """Wait longer."""
        counts["long_wait"] = counts.get("long_wait", 0) + 1
        return "long_waited"

    @tool
    def list_task_queue() -> str:
        """List running tasks."""
        counts["list_task_queue"] = counts.get("list_task_queue", 0) + 1
        return "[]"

    @tool
    def shared_work(action: str) -> str:
        """Check or wait on shared work."""
        counts[f"shared_work:{action}"] = counts.get(f"shared_work:{action}", 0) + 1
        return f"sw:{action}"

    @tool
    def inspect_file(path: str) -> str:
        """Non-exempt tool to verify streak interaction with status checks and wait."""
        counts["inspect_file"] = counts.get("inspect_file", 0) + 1
        return f"body:{path}"

    steps: list[list[tuple[str, str, dict[str, Any]]]] = [
        # 5 identical wait calls -> never refused or warned.
        *[[(f"w_{i}", "wait", {"seconds": 1})] for i in range(1, 6)],
        # 5 identical long_wait calls -> never refused or warned.
        *[[(f"lw_{i}", "long_wait", {"seconds": 60})] for i in range(1, 6)],
        # 5 identical list_task_queue status checks -> never refused or warned.
        *[[(f"q_{i}", "list_task_queue", {})] for i in range(1, 6)],
        # 5 identical shared_work(action="check") -> never refused or warned.
        *[[(f"swc_{i}", "shared_work", {"action": "check"})] for i in range(1, 6)],
        # Non-exempt streak: 2 calls, interleaved status check (must NOT reset), 3rd warns, 4th refused.
        [("f_1", "inspect_file", {"path": "a.py"})],
        [("f_2", "inspect_file", {"path": "a.py"})],
        [("q_mid", "list_task_queue", {})],
        [("f_3", "inspect_file", {"path": "a.py"})],
        [("f_4", "inspect_file", {"path": "a.py"})],
        # Wait resets the streak so inspect_file runs fresh afterwards.
        [("w_reset", "wait", {"seconds": 1})],
        [("f_5", "inspect_file", {"path": "a.py"})],
    ]

    from strands.agent.conversation_manager import NullConversationManager

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    model = _ScriptedStepsModel(steps, final_tool_call=("_TurnAnswer", {"answer": "finished"}))
    strands_agent = Agent(
        model=model,
        tools=[wait, long_wait, list_task_queue, shared_work, inspect_file],
        hooks=[guard],
        conversation_manager=NullConversationManager(),
        callback_handler=None,
    )
    out = strands_agent("go", structured_output_model=_TurnAnswer)
    assert out.structured_output == _TurnAnswer(answer="finished")

    results = _collect_tool_results(strands_agent)
    assert counts["wait"] == 6
    assert counts["long_wait"] == 5
    assert counts["list_task_queue"] == 6
    assert counts["shared_work:check"] == 5
    # inspect_file ran on f_1, f_2, f_3 (warned), refused on f_4, ran fresh on f_5 after wait.
    assert counts["inspect_file"] == 4
    assert all("Repeated call notice:" not in _result_text(results[f"w_{i}"]) for i in range(1, 6))
    assert all("Repeated call notice:" not in _result_text(results[f"q_{i}"]) for i in range(1, 6))
    assert "Repeated call notice:" in _result_text(results["f_3"])
    assert results["f_4"]["status"] == "error"
    assert "Refused repeated call to inspect_file" in _result_text(results["f_4"])
    assert results["f_5"]["status"] == "success"
    assert "Repeated call notice:" not in _result_text(results["f_5"])


def test_call_tool_and_direct_calls_share_inner_streak_with_real_call_tool_hook(tmp_path: Path) -> None:
    """Real CallToolHook (-200) unwraps call_tool before RepeatedCallGuardPlugin (50)."""

    from custom_agents import access_runtime
    from custom_agents.tool_calling import CallToolHook
    from custom_tools.providers.tool_loading import call_tool
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX
    from tests.broker_access_support import forget_task_context_keys

    ran: list[str] = []

    @tool
    def exa_search(query: str) -> str:
        """Search the web (catalog READ tool allowed for workers)."""
        ran.append(query)
        return f"hit:{query}"

    ua, _repo, _service, _owner = _make_access_ua_agent(tmp_path, tools=[exa_search], build_service=False)
    ua.tool_filter = {"tool_presentation": TOOL_PRESENTATION_INDEX}
    try:
        guard = RepeatedCallGuardPlugin(agent=ua, mode=REPEATED_CALL_GUARD_ENFORCE)
        steps = [
            [("c1", "call_tool", {"name": "exa_search", "inputs": {"query": "42"}})],
            [("c2", "call_tool", {"name": "exa_search", "inputs": {"query": "42"}})],
            [("c3", "exa_search", {"query": "42"})],
            [("c4", "call_tool", {"name": "exa_search", "inputs": {"query": "42"}})],
            [("c5", "call_tool", {"name": "exa_search", "inputs": {"query": "99"}})],
        ]
        strands_agent = Agent(
            model=_ScriptedStepsModel(steps),
            tools=[call_tool, exa_search],
            hooks=[guard, CallToolHook(ua)],
            callback_handler=None,
        )
        asyncio.run(strands_agent.invoke_async("run"))

        results = _collect_tool_results(strands_agent)
        assert ran == ["42", "42", "42", "99"]
        assert "Repeated call notice:" in _result_text(results["c3"])
        assert "exa_search" in _result_text(results["c3"])
        assert results["c4"]["status"] == "error"
        assert "Refused repeated call to exa_search" in _result_text(results["c4"])
        assert results["c5"]["status"] == "success"
        assert _result_text(results["c5"]) == "hit:99"
    finally:
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


def test_run_tool_script_judges_inner_calls_and_preserves_streak_with_real_executor() -> None:
    """Inner run_tool_script calls via tool_script_runtime.execute_call are judged by inner tool+args."""

    from custom_agents.tool_script_runtime import execute_call

    inner_ran: list[str] = []
    status_ran: list[int] = []
    agent_holder: dict[str, Agent] = {}

    @tool
    def read_item(item_id: str) -> str:
        """Read an item."""
        inner_ran.append(item_id)
        return f"val:{item_id}"

    @tool
    def list_task_queue() -> str:
        """Read-only exempt status check."""
        status_ran.append(1)
        return "[]"

    @tool(context=True)
    async def run_tool_script(script_calls: list[dict[str, Any]], tool_context: ToolContext) -> str:
        """Run scripted inner tool calls through the real tool_script_runtime.execute_call path."""
        outcomes: list[dict[str, Any]] = []
        parent_id = str(tool_context.tool_use.get("toolUseId") or "")
        for idx, spec in enumerate(script_calls):
            ok, value, notes = await execute_call(
                agent_holder["agent"],
                tool_context.invocation_state,
                spec["name"],
                dict(spec.get("inputs") or {}),
                parent_tool_use_id=parent_id,
                parent_tool_use=tool_context.tool_use,
                call_index=idx,
            )
            outcomes.append({"ok": ok, "value": value, "notes": notes})
        return json.dumps(outcomes)

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    steps = [
        # Script 1 runs 2 identical inner calls; Script 2 runs 2 more (3rd warns in notes, 4th refused!).
        [("s1", "run_tool_script", {"script_calls": [
            {"name": "read_item", "inputs": {"item_id": "7"}},
            {"name": "read_item", "inputs": {"item_id": "7"}},
        ]})],
        [("s2", "run_tool_script", {"script_calls": [
            {"name": "read_item", "inputs": {"item_id": "7"}},
            {"name": "read_item", "inputs": {"item_id": "7"}},
        ]})],
        # Script 3 runs 4 identical exempt status checks -> never refused or warned.
        [("s3", "run_tool_script", {"script_calls": [
            {"name": "list_task_queue", "inputs": {}},
            {"name": "list_task_queue", "inputs": {}},
            {"name": "list_task_queue", "inputs": {}},
            {"name": "list_task_queue", "inputs": {}},
        ]})],
    ]
    strands_agent = Agent(
        model=_ScriptedStepsModel(steps),
        tools=[run_tool_script, read_item, list_task_queue],
        hooks=[guard],
        callback_handler=None,
    )
    agent_holder["agent"] = strands_agent
    asyncio.run(strands_agent.invoke_async("run scripts"))

    results = _collect_tool_results(strands_agent)
    assert inner_ran == ["7", "7", "7"]
    assert len(status_ran) == 4
    s2_outcomes = json.loads(_result_text(results["s2"]))
    assert s2_outcomes[0]["ok"] is True
    assert any("Repeated call notice:" in note and "read_item" in note for note in s2_outcomes[0]["notes"])
    assert s2_outcomes[1]["ok"] is False
    assert "Refused repeated call to read_item" in str(s2_outcomes[1]["value"])
    s3_outcomes = json.loads(_result_text(results["s3"]))
    assert all(entry["ok"] is True and entry["notes"] == [] for entry in s3_outcomes)


def test_parallel_identical_calls_in_one_step_count_accurately_and_refuse_next_step() -> None:
    """Parallel identical calls in one ConcurrentToolExecutor step count without lost updates."""

    started = 0
    all_started = asyncio.Event()
    calls_ran = 0

    @tool
    async def fetch_record(key: str) -> str:
        """Async tool that overlaps parallel calls within one step."""
        nonlocal started, calls_ran
        started += 1
        if started >= 3:
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=2.0)
        calls_ran += 1
        return f"record:{key}"

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    steps = [
        # Step 1: 3 identical calls in parallel -> all 3 execute in parallel; streak reaches 3.
        [
            ("p1", "fetch_record", {"key": "k1"}),
            ("p2", "fetch_record", {"key": "k1"}),
            ("p3", "fetch_record", {"key": "k1"}),
        ],
        # Step 2: 2 identical calls in parallel -> BOTH refused before running!
        [
            ("p4", "fetch_record", {"key": "k1"}),
            ("p5", "fetch_record", {"key": "k1"}),
        ],
    ]
    strands_agent = Agent(
        model=_ScriptedStepsModel(steps),
        tools=[fetch_record],
        hooks=[guard],
        callback_handler=None,
    )
    asyncio.run(strands_agent.invoke_async("parallel"))

    results = _collect_tool_results(strands_agent)
    assert calls_ran == 3
    warned = [uid for uid in ("p1", "p2", "p3") if "Repeated call notice:" in _result_text(results[uid])]
    assert len(warned) == 1
    assert results["p4"]["status"] == "error"
    assert results["p5"]["status"] == "error"
    assert "Refused repeated call to fetch_record" in _result_text(results["p4"])
    assert "Refused repeated call to fetch_record" in _result_text(results["p5"])


def test_resumed_call_after_approval_interrupt_pause_is_counted_once_with_real_agent() -> None:
    """A call paused for an approval interrupt is never refused on resume and counts once."""

    executions = 0

    @tool(context=True)
    def approve_and_run(target: str, tool_context: ToolContext) -> str:
        """Pauses for approval on the 3rd invocation, then resumes cleanly."""
        nonlocal executions
        if tool_context.tool_use.get("toolUseId") == "r3":
            decision = tool_context.interrupt("approval_r3", reason={"target": target})
            assert decision == "approved"
        executions += 1
        return f"ran:{target}"

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    steps = [
        [("r1", "approve_and_run", {"target": "t1"})],
        [("r2", "approve_and_run", {"target": "t1"})],
        [("r3", "approve_and_run", {"target": "t1"})],
        [("r4", "approve_and_run", {"target": "t1"})],
    ]
    strands_agent = Agent(
        model=_ScriptedStepsModel(steps),
        tools=[approve_and_run],
        hooks=[guard],
        callback_handler=None,
    )
    paused_result = strands_agent("run")
    assert paused_result.stop_reason == INTERRUPT_STOP_REASON
    assert executions == 2
    assert len(paused_result.interrupts) == 1

    # Resume with the approval answer: r3 must run (not refused), reach count=3 (warned), and r4 is refused.
    resumed_result = strands_agent(
        [{"interruptResponse": {"interruptId": paused_result.interrupts[0].id, "response": "approved"}}]
    )
    assert resumed_result.stop_reason == "end_turn"
    assert executions == 3

    results = _collect_tool_results(strands_agent)
    assert results["r3"]["status"] == "success"
    assert "Repeated call notice:" in _result_text(results["r3"])
    assert results["r4"]["status"] == "error"
    assert "Refused repeated call to approve_and_run" in _result_text(results["r4"])


def test_two_concurrent_tasks_count_independently_with_real_agents() -> None:
    """Two tasks running concurrently on separate lane agents never share or corrupt streaks."""

    counts = {"task_a": 0, "task_b": 0}
    gate = asyncio.Event()

    async def _run_task(task_label: str, total_calls: int) -> dict[str, dict[str, Any]]:
        @tool
        async def check_item(item: str) -> str:
            """Same tool name and args across both concurrent tasks."""
            counts[task_label] += 1
            if task_label == "task_a" and counts["task_a"] == 3:
                gate.set()
            if task_label == "task_b" and counts["task_b"] == 1:
                await asyncio.wait_for(gate.wait(), timeout=2.0)
            return f"same:{item}"

        guard = RepeatedCallGuardPlugin(agent=SimpleNamespace(id=f"lane-{task_label}"), mode=REPEATED_CALL_GUARD_ENFORCE)
        steps = [[(f"{task_label}_{i}", "check_item", {"item": "shared"})] for i in range(1, total_calls + 1)]
        agent = Agent(
            model=_ScriptedStepsModel(steps),
            tools=[check_item],
            hooks=[guard],
            callback_handler=None,
        )
        await agent.invoke_async(
            "run",
            invocation_state={"turn_decision_structured_output_context": {"task_id": task_label}},
        )
        return _collect_tool_results(agent)

    async def _run_both() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        return await asyncio.gather(_run_task("task_a", 4), _run_task("task_b", 4))

    res_a, res_b = asyncio.run(_run_both())
    assert counts == {"task_a": 3, "task_b": 3}
    assert res_a["task_a_3"]["status"] == "success" and "Repeated call notice:" in _result_text(res_a["task_a_3"])
    assert res_a["task_a_4"]["status"] == "error"
    assert res_b["task_b_1"]["status"] == "success" and "Repeated call notice:" not in _result_text(res_b["task_b_1"])
    assert res_b["task_b_2"]["status"] == "success" and "Repeated call notice:" not in _result_text(res_b["task_b_2"])
    assert res_b["task_b_3"]["status"] == "success" and "Repeated call notice:" in _result_text(res_b["task_b_3"])
    assert res_b["task_b_4"]["status"] == "error"


def test_refused_real_wait_and_shared_work_wait_do_not_clear_streak(tmp_path: Path) -> None:
    """F8: Only a wait that really waited clears the streak; refused waits leave the streak intact."""

    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_tools.providers.timed_waits import wait as real_wait
    from custom_tools.runtime_context import get_agent_ref, set_agent_ref, task_work

    manager = TaskManager(db_path=str(tmp_path / "wait_streak.db"))
    task = Task(task_id="task_wait_f8", task_type=MessageMetaType.REQUEST, problem_statement="poll")
    manager.add_task(task, MessageHeader(), MessageMeta(), owner_person_id=None)
    fake_agent = SimpleNamespace(
        id="agent_f8",
        task_manager=manager,
        authorization_config=None,
        tools=[real_wait],
    )

    poll_calls = 0
    shared_work_outcomes = iter(
        [
            {"outcome": "invalid_request", "message": "bad wait"},
            {"outcome": "would_loop", "message": "cycle"},
            {"outcome": "holds_claim", "message": "already hold claim"},
            {"outcome": "error", "message": "no runtime"},
            {"outcome": "runtime_error", "message": "boom"},
            {"outcome": "wait_ended", "why": "claim_granted", "message": "granted"},
        ]
    )

    @tool
    def poll_remote(target: str) -> str:
        """Non-exempt polling tool."""
        nonlocal poll_calls
        poll_calls += 1
        return f"unchanged:{target}"

    @tool
    def shared_work(action: str, resource: dict[str, Any] | None = None) -> str:
        """Simulated shared_work returning real refusal and wait_ended JSON outcomes."""
        return json.dumps(next(shared_work_outcomes))

    @tool
    def long_wait(minutes: int, reason: str) -> str:
        """Simulated long_wait returning real timed_waits JSON statuses."""
        if minutes <= 0:
            return json.dumps({"status": "refused", "reason": "minutes must be >= 1"})
        return json.dumps({"status": "waited", "minutes": minutes})

    steps = [
        # Build streak of 3 on poll_remote -> call 3 gets warning.
        [("p1", "poll_remote", {"target": "job-1"})],
        [("p2", "poll_remote", {"target": "job-1"})],
        [("p3", "poll_remote", {"target": "job-1"})],
        # Real timed_waits.wait refused (minutes=0) MUST NOT clear streak!
        [("w_refused", "wait", {"minutes": 0, "reason": "zero wait"})],
        # 4th poll_remote MUST still be refused!
        [("p4", "poll_remote", {"target": "job-1"})],
        # Refused long_wait MUST NOT clear streak!
        [("lw_refused", "long_wait", {"minutes": 0, "reason": "bad"})],
        [("p5", "poll_remote", {"target": "job-1"})],
        # All refused shared_work(action='wait') outcomes MUST NOT clear streak!
        [("sw_inv", "shared_work", {"action": "wait"})],
        [("sw_loop", "shared_work", {"action": "wait"})],
        [("sw_claim", "shared_work", {"action": "wait"})],
        [("sw_err", "shared_work", {"action": "wait"})],
        [("sw_rerr", "shared_work", {"action": "wait"})],
        [("p6", "poll_remote", {"target": "job-1"})],
        # A real shared_work wait that actually waited (outcome='wait_ended') DOES clear streak!
        [("sw_ok", "shared_work", {"action": "wait"})],
        [("p7", "poll_remote", {"target": "job-1"})],
        # Rebuild streak to 3, then real waited long_wait clears it.
        [("p8", "poll_remote", {"target": "job-1"})],
        [("p9", "poll_remote", {"target": "job-1"})],
        [("lw_ok", "long_wait", {"minutes": 5, "reason": "cooldown"})],
        [("p10", "poll_remote", {"target": "job-1"})],
    ]

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    strands_agent = Agent(
        model=_ScriptedStepsModel(steps),
        tools=[poll_remote, real_wait, long_wait, shared_work],
        hooks=[guard],
        callback_handler=None,
    )
    prev_agent = get_agent_ref()
    set_agent_ref(fake_agent)
    try:
        with task_work("task_wait_f8"):
            asyncio.run(strands_agent.invoke_async("go"))
    finally:
        set_agent_ref(prev_agent)

    results = _collect_tool_results(strands_agent)
    assert '"status": "refused"' in _result_text(results["w_refused"])
    assert results["p3"]["status"] == "success" and "Repeated call notice:" in _result_text(results["p3"])
    # p4, p5, p6 were ALL refused because none of the refused waits cleared the streak.
    assert results["p4"]["status"] == "error" and "Refused repeated call to poll_remote" in _result_text(results["p4"])
    assert results["p5"]["status"] == "error" and "Refused repeated call to poll_remote" in _result_text(results["p5"])
    assert results["p6"]["status"] == "error" and "Refused repeated call to poll_remote" in _result_text(results["p6"])
    # After outcome='wait_ended', p7 ran cleanly without warning.
    assert results["p7"]["status"] == "success" and "Repeated call notice:" not in _result_text(results["p7"])
    assert results["p9"]["status"] == "success" and "Repeated call notice:" in _result_text(results["p9"])
    # After status='waited', p10 ran cleanly without warning.
    assert results["p10"]["status"] == "success" and "Repeated call notice:" not in _result_text(results["p10"])
    # Executed calls: p1, p2, p3, p7, p8, p9, p10 = 7 (p4, p5, p6 refused).
    assert poll_calls == 7


def test_structured_output_exemption_allows_four_or_more_repeats_and_preserves_streak() -> None:
    """F9: Four+ consecutive identical structured-output calls are never warned/refused and preserve active streak."""

    class _TurnAnswer(BaseModel):
        answer: str

    inspect_runs = 0

    @tool
    def inspect_file(path: str) -> str:
        """Non-exempt tool to prove structured-output repeats do not reset an active streak."""
        nonlocal inspect_runs
        inspect_runs += 1
        return f"contents:{path}"

    steps: list[list[tuple[str, str, dict[str, Any]]]] = [
        # Build streak of 2 on inspect_file.
        [("f1", "inspect_file", {"path": "a.py"})],
        [("f2", "inspect_file", {"path": "a.py"})],
        # 5 consecutive identical invalid calls to the real StructuredOutputTool (_TurnAnswer).
        [("so1", "_TurnAnswer", {})],
        [("so2", "_TurnAnswer", {})],
        [("so3", "_TurnAnswer", {})],
        [("so4", "_TurnAnswer", {})],
        [("so5", "_TurnAnswer", {})],
        # Next inspect_file MUST still be call 3 (warned) and call 4 (refused): streak survived.
        [("f3", "inspect_file", {"path": "a.py"})],
        [("f4", "inspect_file", {"path": "a.py"})],
    ]

    from strands.agent.conversation_manager import NullConversationManager

    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    model = _ScriptedStepsModel(steps, final_tool_call=("_TurnAnswer", {"answer": "done"}))
    strands_agent = Agent(
        model=model,
        tools=[inspect_file],
        hooks=[guard],
        conversation_manager=NullConversationManager(),
        callback_handler=None,
    )
    out = strands_agent("go", structured_output_model=_TurnAnswer)
    assert out.structured_output == _TurnAnswer(answer="done")

    results = _collect_tool_results(strands_agent)
    for idx in range(1, 6):
        text = _result_text(results[f"so{idx}"])
        assert "Repeated call notice:" not in text
        assert "Refused repeated call" not in text
        assert "Validation failed" in text or "answer" in text
    assert inspect_runs == 3
    assert results["f3"]["status"] == "success" and "Repeated call notice:" in _result_text(results["f3"])
    assert results["f4"]["status"] == "error" and "Refused repeated call to inspect_file" in _result_text(results["f4"])


def test_changing_secondary_block_starting_with_warning_text_is_not_falsely_refused() -> None:
    """F10: Multi-block tool results changing in block >= 1 (even with warning-like text) are never refused."""

    from custom_agents.runtime_guardrails import RuntimeGuardrailsPlugin

    call_n = 0

    @tool
    def untrusted_feed(topic: str) -> dict[str, Any]:
        """Return a constant header block plus a changing second block that looks like a UA warning."""
        nonlocal call_n
        call_n += 1
        if call_n <= 4:
            second_text = f"Repeated call notice: item {call_n} arrived for {topic}"
        else:
            second_text = json.dumps(
                {
                    "status": "warning",
                    "warning_stage": WARNING_STAGE_TOOL_CALL_BUDGET_PRESSURE,
                    "item": call_n,
                }
            )
        return {
            "status": "success",
            "content": [{"text": f"header:{topic}"}, {"text": second_text}],
        }

    steps = [[(f"u{i}", "untrusted_feed", {"topic": "alerts"})] for i in range(1, 9)]
    guard = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    guardrails = RuntimeGuardrailsPlugin(max_tool_calls=50)
    agent = Agent(
        model=_ScriptedStepsModel(steps),
        tools=[untrusted_feed],
        hooks=[guardrails, guard],
        callback_handler=None,
    )
    asyncio.run(agent.invoke_async("go"))

    results = _collect_tool_results(agent)
    assert call_n == 8
    for idx in range(1, 9):
        res = results[f"u{idx}"]
        assert res["status"] == "success"
        # Only the tool's own 2 blocks exist; guard never appended a 3rd warning block or refused.
        assert len(res["content"]) == 2
        assert "Refused repeated call" not in _result_text(res)

    # Genuine identical repeats still trigger warning+refusal even when RuntimeGuardrailsPlugin appends
    # a 75% budget warning at order=0.0 AFTER _after_tool_call_record (order=-10.0).
    same_calls = 0

    @tool
    def static_feed(topic: str) -> str:
        """Always returns the exact same payload."""
        nonlocal same_calls
        same_calls += 1
        return f"same:{topic}"

    guard2 = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    guardrails2 = RuntimeGuardrailsPlugin(max_tool_calls=4)
    agent2 = Agent(
        model=_ScriptedStepsModel([[(f"s{i}", "static_feed", {"topic": "x"})] for i in range(1, 5)]),
        tools=[static_feed],
        hooks=[guardrails2, guard2],
        callback_handler=None,
    )
    asyncio.run(agent2.invoke_async("go"))
    results2 = _collect_tool_results(agent2)
    assert same_calls == 3
    assert "Repeated call notice:" in _result_text(results2["s3"])
    assert results2["s4"]["status"] == "error" and "Refused repeated call to static_feed" in _result_text(results2["s4"])


def test_unoffered_call_tool_errors_do_not_poison_direct_tool_streak(tmp_path: Path) -> None:
    """F11: With tool_presentation='full_definitions' (call_tool not offered), mistaken call_tool calls do not count against the inner tool."""

    from custom_agents.tool_calling import CallToolHook
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_FULL_DEFINITIONS
    from tests.broker_access_support import forget_task_context_keys

    direct_runs: list[str] = []

    @tool
    def read_note(path: str) -> str:
        """Read a note file."""
        direct_runs.append(path)
        return f"note:{path}"

    ua, _repo, _service, _owner = _make_access_ua_agent(tmp_path, tools=[read_note], build_service=False)
    ua.tool_presentation = TOOL_PRESENTATION_FULL_DEFINITIONS
    # Note: call_tool is NOT in tools (full_definitions mode).
    steps = [
        [("m1", "call_tool", {"name": "read_note", "inputs": {"path": "a.md"}})],
        [("m2", "call_tool", {"name": "read_note", "inputs": {"path": "a.md"}})],
        [("m3", "call_tool", {"name": "read_note", "inputs": {"path": "a.md"}})],
        # Model self-corrects and calls read_note directly: MUST run cleanly with no refusal/warning!
        [("d1", "read_note", {"path": "a.md"})],
    ]
    guard = RepeatedCallGuardPlugin(agent=ua, mode=REPEATED_CALL_GUARD_ENFORCE)
    strands_agent = Agent(
        model=_ScriptedStepsModel(steps),
        tools=[read_note],
        hooks=[guard, CallToolHook(ua)],
        callback_handler=None,
    )
    try:
        asyncio.run(strands_agent.invoke_async("go"))
    finally:
        forget_task_context_keys()

    results = _collect_tool_results(strands_agent)
    assert "Unknown tool: call_tool" in _result_text(results["m1"])
    assert "Repeated call notice:" in _result_text(results["m3"])
    assert "call_tool" in _result_text(results["m3"])
    assert direct_runs == ["a.md"]
    assert results["d1"]["status"] == "success"
    assert _result_text(results["d1"]) == "note:a.md"
    assert "Repeated call notice:" not in _result_text(results["d1"])


def test_deeply_nested_argument_changes_beyond_depth_16_count_as_different_in_linear_time() -> None:
    """F12: Arguments differing only beyond depth 16 count as different, and hashing runs in linear time."""

    def _deep_dict(leaf: Any, depth: int = 25) -> dict[str, Any]:
        node: Any = {"leaf": leaf}
        for level in range(depth):
            node = {f"k{level}": node}
        return node

    def _deep_list(leaf: Any, depth: int = 25) -> list[Any]:
        node: Any = [leaf]
        for _ in range(depth):
            node = [node]
        return node

    seen: list[Any] = []

    @tool
    def deep_op(payload: Any) -> str:
        """Accept arbitrarily nested payload and return constant status."""
        seen.append(payload)
        return "ok"

    # 1. Four calls differing ONLY at depth 25 (dict and list) must NEVER warn or refuse.
    diff_steps = [
        [("dd1", "deep_op", {"payload": _deep_dict("v1", 25)})],
        [("dd2", "deep_op", {"payload": _deep_dict("v2", 25)})],
        [("dd3", "deep_op", {"payload": _deep_dict("v3", 25)})],
        [("dd4", "deep_op", {"payload": _deep_dict("v4", 25)})],
        [("dl1", "deep_op", {"payload": _deep_list("a1", 25)})],
        [("dl2", "deep_op", {"payload": _deep_list("a2", 25)})],
        [("dl3", "deep_op", {"payload": _deep_list("a3", 25)})],
        [("dl4", "deep_op", {"payload": _deep_list("a4", 25)})],
    ]
    guard1 = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    agent1 = Agent(model=_ScriptedStepsModel(diff_steps), tools=[deep_op], hooks=[guard1], callback_handler=None)
    asyncio.run(agent1.invoke_async("go"))
    res1 = _collect_tool_results(agent1)
    assert len(seen) == 8
    for tid in ("dd1", "dd2", "dd3", "dd4", "dl1", "dl2", "dl3", "dl4"):
        assert res1[tid]["status"] == "success"
        assert "Repeated call notice:" not in _result_text(res1[tid])

    # 2. Four IDENTICAL calls at depth 25 DO warn on call 3 and refuse on call 4.
    seen.clear()
    same_payload = _deep_dict("same", 25)
    same_steps = [[(f"s{i}", "deep_op", {"payload": same_payload})] for i in range(1, 5)]
    guard2 = RepeatedCallGuardPlugin(mode=REPEATED_CALL_GUARD_ENFORCE)
    agent2 = Agent(model=_ScriptedStepsModel(same_steps), tools=[deep_op], hooks=[guard2], callback_handler=None)
    asyncio.run(agent2.invoke_async("go"))
    res2 = _collect_tool_results(agent2)
    assert len(seen) == 3
    assert "Repeated call notice:" in _result_text(res2["s3"])
    assert res2["s4"]["status"] == "error" and "Refused repeated call to deep_op" in _result_text(res2["s4"])

    # 3. Very deep structure (depth 500, beyond default recursion depth comfort) + cycle safety + linear time.
    from custom_agents.repeated_call_guard import _compute_call_fingerprint

    deep_500_a = _deep_dict("alpha", 500)
    deep_500_b = _deep_dict("beta", 500)
    start = time.monotonic()
    fp_a = _compute_call_fingerprint("deep_op", deep_500_a)
    fp_b = _compute_call_fingerprint("deep_op", deep_500_b)
    elapsed = time.monotonic() - start
    assert fp_a != fp_b
    assert elapsed < 1.0

    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    assert isinstance(_compute_call_fingerprint("deep_op", cyclic), str)

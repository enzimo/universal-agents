"""Tests for ``agent.repeated_call_guard`` settings, schema, normalization, and runtime guard."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml
from pydantic import ValidationError
from strands.hooks import (
    AfterInvocationEvent,
    AfterToolCallEvent,
    BeforeToolCallEvent,
    HookRegistry,
)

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
# Settings, YAML unquoted off (C09), schema, projection & agent wiring (C10)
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
    """C09: Unquoted ``repeated_call_guard: off`` loads cleanly in instance_config.yaml and config.yaml."""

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
    """C10: Configured mode flows through projection -> create_strands_agent -> build_strands_parts."""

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
# C08: Exemption catalog integrity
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
# A1 & C05: Core warn/refuse behavior, resets, modes, and exact logging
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

    # Exact C05 log sequence: 1 warning (count=3) + 2 refusals (count=4, count=5); never argument text.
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
    """C05: Streak of 5 in observe logs 1 would_warn (3) and 2 would_refuse (4, 5), zero model changes."""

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
    """C02: AfterInvocationEvent clears streaks on normal turn end, preserves across interrupt pause."""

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
    """C05 + hook order: parallel calls reaching >=3 both get warnings, appended after offloader (order 0)."""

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
# A4 & C03: Result normalization precision and bounded memory
# ---------------------------------------------------------------------------


def test_result_normalization_ignores_only_per_call_metadata() -> None:
    """A4 + C03: timing, generated runtime IDs, and saved-output paths normalize equal."""

    # JSON block differing only in timing, generated runtime IDs, and saved-output paths.
    r1 = {
        "toolUseId": "tooluse_11111111",
        "status": "success",
        "content": [
            {
                "json": {
                    "items": [{"id": "550e8400-e29b-41d4-a716-446655440000", "name": "alpha"}],
                    "duration_seconds": 0.142,
                    "elapsed_ms": 142,
                    "latency_ms": 12.5,
                    "request_id": "req_aaaaaaaa",
                    "trace_id": "trace_111111",
                    "tool_use_id": "tooluse_11111111",
                    "artifact_id": "art_111111",
                    "artifact_path": "/state/tool_results/20270101T010101Z_aaa/out.json",
                    "saved_path": "/tmp/ua-out-1/file.txt",
                }
            }
        ],
    }
    r2 = {
        "toolUseId": "tooluse_22222222",
        "status": "success",
        "content": [
            {
                "json": {
                    "items": [{"id": "550e8400-e29b-41d4-a716-446655440000", "name": "alpha"}],
                    "duration_seconds": 1.987,
                    "elapsed_ms": 1987,
                    "latency_ms": 98.1,
                    "request_id": "req_bbbbbbbb",
                    "trace_id": "trace_222222",
                    "tool_use_id": "tooluse_22222222",
                    "artifact_id": "art_222222",
                    "artifact_path": "/state/tool_results/20270101T020202Z_bbb/out.json",
                    "saved_path": "/tmp/ua-out-2/file.txt",
                }
            }
        ],
    }
    assert compute_result_hash(r1) == compute_result_hash(r2)

    # JSON embedded in text block works identically.
    t1 = _text_result(json.dumps(r1["content"][0]["json"]))
    t2 = _text_result(json.dumps(r2["content"][0]["json"]))
    assert compute_result_hash(t1) == compute_result_hash(t2)

    # Plain text differing only in labeled timing, labeled/prefixed runtime IDs, and saved-output paths.
    p1 = _text_result(
        "Status: empty\nDuration Seconds: 0.11\nrequest_id=req_abcdef12\n"
        "Saved Path: /var/lib/ua/tool_results/20270101T000001Z_111/out.txt\n"
        "Ref: tooluse_11111111"
    )
    p2 = _text_result(
        "Status: empty\nDuration Seconds: 2.49\nrequest_id=req_99999999\n"
        "Saved Path: /var/lib/ua/tool_results/20270101T000009Z_222/out.txt\n"
        "Ref: tooluse_22222222"
    )
    assert compute_result_hash(p1) == compute_result_hash(p2)


def test_result_normalization_preserves_domain_ids_timestamps_run_id_and_deep_changes() -> None:
    """C03: Every meaningful difference — including bare UUIDs, updated_at, run_id, and depth > 16 — hashes differently."""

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

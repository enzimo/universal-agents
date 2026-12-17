from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from strands.interrupt import Interrupt, InterruptException

from access_control.changes import ChangeApproval
from access_control.decisions import HandDownRefused
from access_control.entities import PersonPrincipal

# Runtime composition installs the cycle-free catalog lookup used by startup tools.
from custom_agents import access_runtime, runtime_settings_llm
from custom_agents import agent_catalog as _agent_catalog  # noqa: F401
from custom_agents import strands_team as _strands_team  # noqa: F401
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStrandsRuntimeState,
    AgentWorkerPoolState,
)
from custom_agents.runtime_settings_service import RuntimeSettingsService
from custom_messages.contracts.access_v2 import AccessReviewChoice, ChangeApprovalMode
from custom_messages.contracts.runtime_v1 import (
    TEAM_ARCHITECT_AGENT_TYPE,
)
from custom_tools.providers.changes import apply_change
from custom_tools.providers.runtime_control import (
    get_runtime_restart_status,
    plan_runtime_restart,
)
from custom_tools.providers.runtime_settings import (
    list_runtime_settings_options,
    plan_runtime_setting_change,
    plan_runtime_settings_change,
    validate_llm_overrides_yaml,
)
from custom_tools.runtime_context import _agent_ctx
from model_providers.endpoints import openai_compatible_endpoint
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.model_key_support import env_model_keys
from tests.task_work_support import bind_task, set_agent_ref
from tests.tool_result_support import tool_json
from ua_kernel.instance_layout import InstanceLayout

CEDAR_BINARY = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"


class _FakeTaskManager:
    """The manager of one running task that a person asked for through the gateway."""

    def __init__(self, storage_settings) -> None:
        self.storage_settings = storage_settings
        self.current_task_id = "task_settings"
        # The agent's direct calls work for this task (tests.task_work_support).
        bind_task(self.current_task_id)
        signed = signed_task_token("user_1", team_id="test_team", roles=("owner",), root_task_id=self.current_task_id)
        self._meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed), conversation_id="conv_1")

    def get_task_info(self, task_id):
        return SimpleNamespace(meta=self._meta) if task_id == self.current_task_id else None

    def add_task_terminal_callback(self, _callback) -> None:
        return None


class _ToolCall:
    """A Strands tool context for one call; interrupts are not answered here."""

    def __init__(self) -> None:
        self.tool_use = {"toolUseId": "tooluse_settings", "name": "apply_change"}

    def interrupt(self, name, reason=None):
        raise AssertionError(f"unexpected pause for approval: {reason}")


def _agreement(plan_digest: str) -> ChangeApproval:
    """What apply_change passes to the service when authorization is off."""

    return ChangeApproval(
        ChangeApprovalMode.AGREEMENT,
        "agreement",
        datetime.now(timezone.utc),
        plan_digest=plan_digest,
    )


def _apply_settings_change(change_id: str, confirmed: bool = False) -> str:
    """Apply through apply_change and return the settings service's own result."""

    payload = tool_json(asyncio.run(apply_change._tool_func(change_id, "test change", _ToolCall(), confirmed=confirmed)))
    if payload.get("status") in {"applied", "failed"}:
        return json.dumps(payload["result"])
    return json.dumps({"error": payload.get("message") or payload.get("reason"), "reason_code": payload["status"]})


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch):
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


class _FakeAgent(SimpleNamespace):
    def probe_runtime_llm_profile(self, profile, *, request_settings=None) -> dict:
        self.probed_profiles.append(profile.model_dump(mode="python"))
        self.probed_request_settings.append(request_settings)
        callback = getattr(self, "probe_callback", None)
        if callable(callback):
            callback()
        probe_error = getattr(self, "probe_error", None)
        if probe_error is not None:
            raise probe_error
        if getattr(self, "fail_probe", False):
            raise RuntimeError("candidate probe failed")
        return {
            "status": "passed",
            "ready": True,
            "provider": profile.provider,
            "model_id": profile.model_id,
            "duration_seconds": 0.01,
            "timeout_seconds": 120.0,
            "tools_exposed": 0,
        }

    def apply_runtime_llm_profile(self, profile, *, source: str = "test") -> None:
        activation_error = getattr(self, "activation_error", None)
        if activation_error is not None:
            raise activation_error
        if getattr(self, "fail_activation", False):
            raise RuntimeError("candidate activation failed")
        self.applied_overrides.append((profile.provider, profile.model_id, source))
        self.model_provider = profile.provider
        self.model_id = profile.model_id
        self.reasoning_effort = profile.reasoning_effort
        self.reasoning_summary = profile.reasoning_summary
        self.litellm_api_mode = profile.litellm_api_mode
        self.context_window_tokens = profile.context_window_tokens
        self.supports_image_input = profile.supports_image_input
        self.supports_audio_input = profile.supports_audio_input
        self.supports_file_input = profile.supports_file_input

    def apply_runtime_llm_override(
        self,
        provider: str,
        model_id: str,
        *,
        reasoning_effort=None,
        reasoning_summary=None,
        litellm_api_mode="chat_completions",
        context_window_tokens=None,
        supports_image_input=None,
        supports_audio_input=None,
        supports_file_input=None,
        source: str = "test",
    ) -> None:
        self.applied_overrides.append((provider, model_id, source))
        self.model_provider = provider
        self.model_id = model_id
        self.reasoning_effort = reasoning_effort
        self.reasoning_summary = reasoning_summary
        self.litellm_api_mode = litellm_api_mode
        self.context_window_tokens = context_window_tokens
        self.supports_image_input = supports_image_input
        self.supports_audio_input = supports_audio_input
        self.supports_file_input = supports_file_input

    def apply_runtime_context_dump_settings(
        self, *, enabled: bool, mode: str, source: str = "test"
    ) -> None:
        self.applied_context_dump_settings.append((enabled, mode, source))


def _write_config(tmp_path: Path, *, heartbeat_enabled: bool = False) -> Path:
    instance_root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="nova",
        instance_root=str(instance_root),
        team_id="test_team",
        timezone="America/Chicago",
        heartbeat_enabled=heartbeat_enabled,
    )
    return config.save(instance_root / "instance_config.yaml")


def _layout(config_path: Path) -> InstanceLayout:
    """The instance layout of a config saved at ``<root>/instance_config.yaml``."""

    return InstanceLayout.at(config_path.parent)


def _overrides_path(config_path: Path) -> Path:
    """The team's LLM override file, in the instance's control folder."""

    return _layout(config_path).llm_overrides_path


def _fake_agent(config_path: Path) -> _FakeAgent:
    return _FakeAgent(
        id="agent_1",
        team_id="test_team",
        is_team_lead=True,
        name=TEAM_ARCHITECT_AGENT_TYPE,
        named_agent_type=TEAM_ARCHITECT_AGENT_TYPE,
        authorization_config={"enabled": False},
        instance_config_path=str(config_path),
        instance_root=str(config_path.parent),
        workspace_dir=str(config_path.parent / "workspaces"),
        model_provider="litellm",
        model_id="old/model",
        reasoning_effort=None,
        reasoning_summary=None,
        litellm_api_mode="chat_completions",
        context_window_tokens=None,
        supports_image_input=None,
        supports_audio_input=None,
        supports_file_input=None,
        task_manager=_FakeTaskManager(
            resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(config_path.parent / "manager.db")}})
        ),
        applied_overrides=[],
        probed_profiles=[],
        probed_request_settings=[],
        applied_context_dump_settings=[],
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )


def test_lead_cannot_allow_automatic_manager_or_exceed_worker_ceiling(tmp_path):
    path = _write_config(tmp_path)
    config = GatewayInstanceConfig.load(path)
    from runtime_settings.schedule_workers import ScheduleWorkersConfig
    config.agent.schedule_workers = ScheduleWorkersConfig(max_claim_wait_seconds=30)
    config.save(path)
    original = path.read_bytes()
    set_agent_ref(_fake_agent(path))
    try:
        denied = json.loads(plan_runtime_setting_change._tool_func(
            path="agent.schedule_workers.eligible_agent_types", value=["TeamArchitect"], target_scope="team"
        ))
        assert "change_id" not in denied
        assert "manager_launch_forbidden" in denied["error"]
        plan = json.loads(plan_runtime_setting_change._tool_func(
            path="agent.schedule_worker_rules.claim_wait_seconds", value=60,
            target_scope="agent_type", target_agent_type="WebResearchAgent"
        ))
        if "change_id" in plan:
            applied = json.loads(_apply_settings_change(plan["change_id"]))
            assert applied.get("status") != "applied"
        assert path.read_bytes() == original
    finally:
        _agent_ctx.set(None)


@pytest.mark.parametrize("path,value", [
    ("agent.schedule_workers.denied_agent_types", []),
    ("agent.schedule_workers.enabled", True),
    ("agent.worker_pools.max_workers_per_type_ceiling", 100),
    ("agent.worker_pools.default_max_workers_per_type", 8),
])
def test_worker_eligibility_does_not_unlock_operator_controls(tmp_path, path, value):
    config_path = _write_config(tmp_path)
    with pytest.raises(ValueError, match="operator-only"):
        RuntimeSettingsService(_fake_agent(config_path)).stage([{"path": path, "value": value}])


def test_agents_cannot_turn_off_checks_between_a_persons_requests(tmp_path):
    config_path = _write_config(tmp_path)
    with pytest.raises(ValueError, match="operator-only: Checks between a person's separate requests"):
        RuntimeSettingsService(_fake_agent(config_path)).stage(
            [{"path": "agent.request_conflict_checks", "value": False}]
        )


@pytest.mark.parametrize("change_after_plan,reason", [
    ("definition_removed", "agent_definition_unavailable"),
    ("operator_deny", "changed after planning"),
])
def test_worker_eligibility_rechecks_before_apply(tmp_path, change_after_plan, reason):
    path = _write_config(tmp_path)
    definitions = {"CustomResearcher": {"named_agent_type": "CustomResearcher"}}
    agent = _fake_agent(path)
    agent.protocol1.local_team_runtime = SimpleNamespace(resolve_definition=definitions.get)
    service = RuntimeSettingsService(agent)
    plan = service.stage([{
        "path": "agent.schedule_workers.eligible_agent_types", "value": ["CustomResearcher"],
    }])
    if change_after_plan == "definition_removed":
        definitions.clear()
    else:
        config = GatewayInstanceConfig.load(path)
        config.agent.schedule_workers.denied_agent_types = ["CustomResearcher"]
        config.save(path)
    original = path.read_bytes()
    with pytest.raises((ValueError, PermissionError), match=reason):
        service.apply(plan["change_id"], _agreement(plan["plan_digest"]))
    assert path.read_bytes() == original


def _write_generated_specialist(
    config_path: Path,
    *,
    description_override: str | None = None,
) -> Path:
    from custom_agents.team_composition import (
        load_team_composition,
        save_team_composition,
        write_generated_agent_bundle,
    )

    layout = GatewayInstanceConfig.load(config_path).layout
    layout.ensure_directories()
    composition_path = layout.team_composition_path
    composition = load_team_composition(composition_path)
    bundle_path = write_generated_agent_bundle(
        control_dir=layout.control_dir,
        config=composition,
        agent_type="PlanningCriticAgent",
        template_name="TaskSpecialistTemplate",
        params={
            "display_name": "Planning Critic Agent",
            "role": "Planning review specialist",
            "description": "Old description.",
            "prompt": "# Planning Critic\n\nReview plans.",
        },
        overrides={
            "default_tools": ["fn:publishing"],
            **({"description": description_override} if description_override is not None else {}),
        },
        overwrite=True,
    )
    save_team_composition(composition_path, composition)
    return bundle_path


def test_runtime_settings_change_switches_current_agent_model_live_and_persists(
    tmp_path: Path,
) -> None:
    config_path = _write_config(tmp_path)
    original_config_text = config_path.read_text(encoding="utf-8")
    override_path = _overrides_path(config_path)
    override_path.parent.mkdir(parents=True, exist_ok=True)
    for index in range(6):
        override_path.with_name(
            f"LLM_OVERRIDES.yaml.bak.preexisting.{index}"
        ).write_text(f"backup {index}\n", encoding="utf-8")
    agent = _fake_agent(config_path)
    set_agent_ref(agent)
    try:
        plan = json.loads(
            plan_runtime_settings_change._tool_func(
                [
                    {"path": "current_agent.llm.provider", "value": "litellm"},
                    {
                        "path": "current_agent.llm.model_id",
                        "value": "openrouter/test-model",
                    },
                ],
                reason="Switch current manager model.",
            )
        )
        result = json.loads(
            _apply_settings_change(plan["change_id"], confirmed=True)
        )
    finally:
        _agent_ctx.set(None)

    assert result["status"] == "applied"
    assert result["requires_restart"] is False
    assert result["persistence_target"] == "workspace_llm_overrides"
    assert result["live_applied"] == [
        "current_agent.llm.model_id",
        "current_agent.llm.provider",
    ]
    assert (
        result["capability_follow_up"]["recommended_agent_type"]
        == "InternalImprovementAgent"
    )
    assert (
        result["capability_follow_up"]["recommended_tool"]
        == "lookup_model_capability_candidates"
    )
    assert result["capability_follow_up"]["missing_fields"] == [
        "supports_image_input",
        "supports_audio_input",
        "supports_file_input",
    ]
    assert result["preflight"]["ready"] is True
    assert result["preflight"]["status"] == "passed"
    assert result["preflight"]["tools_exposed"] == 0
    assert result["preflight"]["tested_before_write"] is True
    assert result["persistence_verification"]["status"] == "passed"
    assert agent.applied_overrides == [
        ("litellm", "openrouter/test-model", "user_runtime_settings_change")
    ]

    assert config_path.read_text(encoding="utf-8") == original_config_text
    saved = GatewayInstanceConfig.load(config_path)
    assert TEAM_ARCHITECT_AGENT_TYPE not in saved.agent_types
    overrides_path = Path(result["saved_path"])
    assert overrides_path == _overrides_path(config_path)
    assert Path(result["backup_path"]).is_file()
    assert len(list(overrides_path.parent.glob("LLM_OVERRIDES.yaml.bak.*"))) == 5
    overrides = yaml.safe_load(overrides_path.read_text(encoding="utf-8"))
    assert overrides["agent_types"][TEAM_ARCHITECT_AGENT_TYPE] == {
        "provider": "litellm",
        "model_id": "openrouter/test-model",
        "reasoning_effort": None,
        "reasoning_summary": None,
        "litellm_api_mode": "chat_completions",
        "context_window_tokens": None,
        "supports_image_input": None,
        "supports_audio_input": None,
        "supports_file_input": None,
    }


def test_runtime_model_probe_failure_preserves_exact_override_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = _write_config(tmp_path)
    override_path = _overrides_path(config_path)
    override_path.parent.mkdir(parents=True, exist_ok=True)
    original = b"# operator formatting must survive\ndefault: {provider: litellm, model_id: old/model}\n"
    override_path.write_bytes(original)
    agent = _fake_agent(config_path)
    # The probe used the endpoint's key; any key this process holds is cleaned from error text.
    keys = env_model_keys("secret-provider-token")
    keys.resolve(openai_compatible_endpoint("https://openrouter.ai/api/v1"))
    monkeypatch.setattr(runtime_settings_llm, "process_model_keys", lambda: keys)
    set_agent_ref(agent)
    try:
        plan = json.loads(
            plan_runtime_setting_change._tool_func(
                path="current_agent.llm.model_id",
                value="openrouter/unavailable",
            )
        )
        # The model answered while staging and stopped answering before apply.
        agent.probe_error = RuntimeError(
            "provider rejected secret-provider-token for the requested model"
        )
        result = json.loads(_apply_settings_change(plan["change_id"], confirmed=True))
    finally:
        _agent_ctx.set(None)

    assert result["phase"] == "preflight"
    assert result["active_selection_unchanged"] is True
    assert result["persisted_selection_unchanged"] is True
    assert "secret-provider-token" not in result["error"]
    assert override_path.read_bytes() == original
    assert agent.model_id == "old/model"


def test_runtime_model_switch_rejects_concurrent_override_edit(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    override_path = _overrides_path(config_path)
    override_path.parent.mkdir(parents=True, exist_ok=True)
    override_path.write_text(
        "default: {provider: litellm, model_id: old/model}\n",
        encoding="utf-8",
    )
    concurrent_content = (
        "# concurrent operator edit\ndefault: {provider: openai, model_id: gpt-test}\n"
    )
    agent = _fake_agent(config_path)
    set_agent_ref(agent)
    try:
        plan = json.loads(
            plan_runtime_setting_change._tool_func(
                path="current_agent.llm.model_id",
                value="openrouter/new-model",
            )
        )
        # The operator edits the file while apply's own model test runs.
        agent.probe_callback = lambda: override_path.write_text(
            concurrent_content,
            encoding="utf-8",
        )
        result = json.loads(_apply_settings_change(plan["change_id"], confirmed=True))
    finally:
        _agent_ctx.set(None)

    assert result["phase"] == "persistence_commit"
    assert result["active_selection_unchanged"] is True
    assert result["persistence_write_applied"] is False
    assert "changed after the runtime settings plan was prepared" in result["error"]
    assert override_path.read_text(encoding="utf-8") == concurrent_content
    assert agent.applied_overrides == []


def test_validate_llm_overrides_yaml_reads_drafts_only_from_task_folders(
    tmp_path: Path,
) -> None:
    """Without a path the current control file is validated; a draft path must
    be in the task's folders, so it can never name the control file itself."""

    config_path = _write_config(tmp_path)
    layout = _layout(config_path)
    layout.ensure_directories()
    layout.llm_overrides_path.write_text(
        "agent_types:\n  TeamArchitect:\n    supports_image_input: probably\n",
        encoding="utf-8",
    )
    # The task works for user_1 (its signed context), so a relative path is in
    # that person's folder.
    layout.person_dir("user_1").mkdir(parents=True, exist_ok=True)
    draft = layout.person_dir("user_1") / "draft_overrides.yaml"
    draft.write_text(
        "default:\n  provider: litellm\n  model_id: openrouter/draft-model\n",
        encoding="utf-8",
    )
    set_agent_ref(_fake_agent(config_path))
    try:
        current = json.loads(validate_llm_overrides_yaml._tool_func())
        from_draft = json.loads(
            validate_llm_overrides_yaml._tool_func(path="draft_overrides.yaml")
        )
        control = json.loads(
            validate_llm_overrides_yaml._tool_func(path=str(layout.llm_overrides_path))
        )
        outside = json.loads(
            validate_llm_overrides_yaml._tool_func(path=str(tmp_path / "elsewhere.yaml"))
        )
    finally:
        _agent_ctx.set(None)

    assert current["valid"] is False
    assert current["source"] == "current_file"
    assert current["target_path"] == str(layout.llm_overrides_path)
    assert from_draft["valid"] is True
    assert from_draft["target_path"] == str(draft)
    for refused in (control, outside):
        assert refused["valid"] is False
        assert "LLM override draft must be in this task's folders" in refused["error"]
    assert "Team control files cannot be opened through generic tools" in control["error"]


def test_staging_a_model_that_does_not_answer_stages_nothing(tmp_path: Path) -> None:
    """Owner's decision 2026-10-10: try the model once, and ask only when it answered."""

    config_path = _write_config(tmp_path)
    override_path = _overrides_path(config_path)
    override_path.parent.mkdir(parents=True, exist_ok=True)
    original = b"default: {provider: litellm, model_id: old/model}\n"
    override_path.write_bytes(original)
    agent = _fake_agent(config_path)
    agent.probe_error = RuntimeError("model anthropic/claude-haiku-5-5 not found on this endpoint")
    plan_dir = config_path.parent / "runtime" / "settings_change_plans"
    set_agent_ref(agent)
    try:
        plan = json.loads(
            plan_runtime_settings_change._tool_func(
                [
                    {"path": "current_agent.llm.model_id", "value": "claude-haiku-5-5"},
                    {"path": "current_agent.llm.reasoning_effort", "value": "high"},
                ],
                reason="The person asked for Haiku with high effort.",
            )
        )
    finally:
        _agent_ctx.set(None)

    assert "change_id" not in plan
    assert "did not answer its test call, so nothing was staged" in plan["error"]
    assert "not found on this endpoint" in plan["error"]
    assert agent.probed_profiles[0]["model_id"] == "claude-haiku-5-5"
    assert agent.probed_profiles[0]["reasoning_effort"] == "high"
    assert not plan_dir.exists() or not any(plan_dir.iterdir())
    assert override_path.read_bytes() == original
    assert agent.model_id == "old/model"


def test_baseline_apply_refuses_an_edit_during_its_model_test(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    concurrent = config_path.read_bytes() + b"\n# concurrent operator edit\n"
    agent = _fake_agent(config_path)
    set_agent_ref(agent)
    try:
        plan = json.loads(plan_runtime_setting_change._tool_func(
            path="llm.model_id", value="candidate/baseline", target_scope="team"
        ))
        agent.probe_callback = lambda: config_path.write_bytes(concurrent)
        refused = json.loads(_apply_settings_change(plan["change_id"], confirmed=True))
    finally:
        _agent_ctx.set(None)

    assert "source changed after planning" in refused["error"]
    assert config_path.read_bytes() == concurrent
    assert not list(config_path.parent.glob("instance_config.yaml.bak.*"))


class _PausingToolCall:
    """A Strands tool context whose interrupt pauses until a response is set."""

    def __init__(self) -> None:
        self.tool_use = {"toolUseId": "tooluse_person_approval", "name": "apply_change"}
        self.response = None
        self.reasons: list[dict] = []

    def interrupt(self, name, reason=None):
        if self.response is not None:
            return self.response
        self.reasons.append(reason)
        raise InterruptException(Interrupt(id=f"interrupt-{name}", name=name, reason=reason))


def _authorization_on(agent) -> None:
    agent.authorization_config = {"enabled": True, "cedar_binary_path": str(CEDAR_BINARY)}
    access_runtime._runtime_access.cache_clear()


@pytest.mark.skipif(not CEDAR_BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_runtime_settings_with_authorization_on_wait_for_a_person_then_apply_once(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    agent = _fake_agent(config_path)
    _authorization_on(agent)
    set_agent_ref(agent)
    call = _PausingToolCall()
    try:
        plan = json.loads(
            plan_runtime_settings_change._tool_func(
                [
                    {"path": "agent.debug.context_dump.enabled", "value": True},
                    {"path": "agent.debug.context_dump.mode", "value": "always"},
                ],
                reason="Temporarily capture debug context dumps.",
            )
        )
        with pytest.raises(InterruptException):
            asyncio.run(apply_change._tool_func(plan["change_id"], "Capture dumps", call, confirmed=True))
        requests = access_runtime.runtime_requests(agent)
        request = requests.service.store.get_request(call.reasons[0]["access_request_id"])
        requests.decide(request.request_id, PersonPrincipal("user_1", "test_team", ("owner",)), AccessReviewChoice.APPROVE)
        call.response = {"kind": "access_request_decision", "status": "granted"}
        applied = tool_json(asyncio.run(apply_change._tool_func(plan["change_id"], "Capture dumps", call)))
        again = tool_json(asyncio.run(apply_change._tool_func(plan["change_id"], "Capture dumps", call)))
    finally:
        _agent_ctx.set(None)

    assert plan["decision_class"] == "user_authorized"
    assert plan["authority_mode"] == "person_approval"
    assert request.kind.value == "change" and request.change.owner_person_id == "user_1"
    assert any("agent.debug.context_dump.mode" in line and "'always'" in line for line in request.change.effect)
    # The chat headline is written from the plan's values; the effect lines keep the full detail.
    assert request.change.summary == "Turn context dumps on; set the context dump mode to always. Takes effect now."
    assert applied["status"] == "applied", applied
    assert applied["approval"] == {
        "mode": "person_approval",
        "approved_by": "user_1",
        "approved_at_utc": applied["approval"]["approved_at_utc"],
        "access_request_id": request.request_id,
    }
    assert again["status"] == "refused" and "already applied" in again["reason"]
    saved = GatewayInstanceConfig.load(config_path)
    assert saved.agent.debug["context_dump"]["mode"] == "always"


@pytest.mark.skipif(not CEDAR_BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_runtime_settings_denied_change_is_not_applied(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, heartbeat_enabled=False)
    agent = _fake_agent(config_path)
    _authorization_on(agent)
    set_agent_ref(agent)
    call = _PausingToolCall()
    try:
        plan = json.loads(
            plan_runtime_setting_change._tool_func(path="heartbeat.enabled", value=True, reason="Enable heartbeat.")
        )
        with pytest.raises(InterruptException):
            asyncio.run(apply_change._tool_func(plan["change_id"], "Enable heartbeat", call))
        requests = access_runtime.runtime_requests(agent)
        request_id = call.reasons[0]["access_request_id"]
        with pytest.raises(HandDownRefused, match="approved as it is or denied"):
            requests.decide(request_id, PersonPrincipal("user_1", "test_team", ("owner",)), AccessReviewChoice.APPROVE_READ)
        requests.decide(request_id, PersonPrincipal("user_1", "test_team", ("owner",)), AccessReviewChoice.DENY)
        call.response = {"kind": "access_request_decision", "status": "denied"}
        result = tool_json(asyncio.run(apply_change._tool_func(plan["change_id"], "Enable heartbeat", call)))
    finally:
        _agent_ctx.set(None)

    assert result["status"] == "denied"
    assert GatewayInstanceConfig.load(config_path).heartbeat.enabled is False


@pytest.mark.skipif(not CEDAR_BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_runtime_settings_rejects_authorization_mode_change_after_staging(
    tmp_path: Path,
) -> None:
    config_path = _write_config(tmp_path)
    agent = _fake_agent(config_path)
    set_agent_ref(agent)
    try:
        plan = json.loads(
            plan_runtime_setting_change._tool_func(
                path="delivery.default_target.chat_id",
                value="new-recipient",
                reason="Mode-binding regression test.",
            )
        )
        _authorization_on(agent)
        result = json.loads(_apply_settings_change(plan["change_id"], confirmed=True))
    finally:
        _agent_ctx.set(None)

    assert "turned on or off after planning" in result["error"]
    assert (
        GatewayInstanceConfig.load(config_path).delivery.default_target.chat_id
        != "new-recipient"
    )


def test_runtime_settings_reject_operator_owned_setting(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    set_agent_ref(_fake_agent(config_path))
    try:
        result = json.loads(
            plan_runtime_settings_change._tool_func(
                [
                    {
                        "path": "tool_policy.scratch_retention_days",
                        "value": 0,
                    }
                ],
                reason="Try to keep every scratch file forever.",
            )
        )
    finally:
        _agent_ctx.set(None)

    # What maintenance deletes from people's folders is the operator's choice.
    assert "operator-only" in result["error"]
    assert "how long scratch files are kept" in result["error"]


REMOVED_CONCURRENCY_SETTING = "agent.max_concurrent_top_level_tasks"


def test_runtime_settings_stale_source_is_rejected_before_write(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, heartbeat_enabled=False)
    set_agent_ref(_fake_agent(config_path))
    try:
        plan = json.loads(
            plan_runtime_setting_change._tool_func(
                path="heartbeat.enabled",
                value=True,
                reason="Stale-plan test.",
            )
        )
        config_path.write_text(
            config_path.read_text(encoding="utf-8") + "\n# independent operator edit\n",
            encoding="utf-8",
        )
        result = json.loads(
            _apply_settings_change(plan["change_id"], confirmed=True)
        )
    finally:
        _agent_ctx.set(None)

    assert "source changed after planning" in result["error"]
    assert GatewayInstanceConfig.load(config_path).heartbeat.enabled is False


def test_runtime_settings_tampered_plan_is_rejected(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, heartbeat_enabled=False)
    set_agent_ref(_fake_agent(config_path))
    try:
        plan = json.loads(
            plan_runtime_setting_change._tool_func(
                path="heartbeat.enabled",
                value=True,
                reason="Tamper test.",
            )
        )
        plan_path = Path(plan["plan_path"])
        plan_path.chmod(0o644)
        tampered = json.loads(plan_path.read_text(encoding="utf-8"))
        tampered["changes"][0]["value"] = False
        plan_path.write_text(json.dumps(tampered), encoding="utf-8")
        result = json.loads(
            _apply_settings_change(plan["change_id"], confirmed=True)
        )
    finally:
        _agent_ctx.set(None)

    assert "digest mismatch" in result["error"]


def test_runtime_settings_receipt_prevents_replay(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, heartbeat_enabled=False)
    set_agent_ref(_fake_agent(config_path))
    try:
        plan = json.loads(
            plan_runtime_setting_change._tool_func(
                path="heartbeat.enabled",
                value=True,
                reason="Replay test.",
            )
        )
        applied = json.loads(
            _apply_settings_change(plan["change_id"], confirmed=True)
        )
        replay = json.loads(
            _apply_settings_change(plan["change_id"], confirmed=True)
        )
    finally:
        _agent_ctx.set(None)

    assert applied["status"] == "applied"
    assert Path(applied["receipt_path"]).is_file()
    assert applied["undo"]["kind"] == "restore_backup"
    assert replay["reason_code"] == "refused" and "already applied" in replay["error"]


@pytest.mark.parametrize(
    ("instance_root", "expected_error"),
    [
        ("other-instance", "TeamArchitect instance_root does not match the canonical instance"),
        ("", "TeamArchitect instance_root is not configured"),
    ],
)
def test_runtime_settings_reject_team_lead_soul_workspace_mismatch(
    tmp_path: Path,
    instance_root: str,
    expected_error: str,
) -> None:
    config_path = _write_config(tmp_path)
    agent = _fake_agent(config_path)
    agent.instance_root = str(tmp_path / instance_root) if instance_root else ""
    set_agent_ref(agent)
    try:
        result = json.loads(
            plan_runtime_setting_change._tool_func(
                path="team_lead.soul",
                value="new soul\n",
                target_scope="self",
            )
        )
    finally:
        _agent_ctx.set(None)

    assert expected_error in result["error"]
    assert "change_id" not in result
    assert not _layout(config_path).soul_path.exists()


def test_runtime_settings_reject_cross_source_atomic_plan(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    set_agent_ref(_fake_agent(config_path))
    try:
        result = json.loads(
            plan_runtime_settings_change._tool_func(
                [
                    {"path": "current_agent.llm.model_id", "value": "new/model"},
                    {"path": "heartbeat.enabled", "value": True},
                ],
                reason="Invalid cross-source plan.",
            )
        )
    finally:
        _agent_ctx.set(None)

    assert "one persisted source" in result["error"]


def test_runtime_settings_tools_are_manager_only() -> None:
    from custom_agents.strands_team import AGENT_TYPE_MAP

    manager_tools = AGENT_TYPE_MAP[TEAM_ARCHITECT_AGENT_TYPE]["tools"]
    manager_tool_names = {
        getattr(tool, "__name__", getattr(tool, "name", str(tool)))
        for tool in manager_tools
    }
    assert list_runtime_settings_options in manager_tools
    assert validate_llm_overrides_yaml in manager_tools
    assert plan_runtime_setting_change in manager_tools
    assert plan_runtime_settings_change in manager_tools
    assert apply_change in manager_tools
    assert plan_runtime_restart in manager_tools
    assert get_runtime_restart_status in manager_tools
    assert "request_runtime_restart" not in manager_tool_names

    # Staging and applying settings stay with the team lead. Reading the
    # options and validating override YAML are read-only tools of every
    # agent's own runtime set (catalog fn:runtime_status).
    for agent_type, config in AGENT_TYPE_MAP.items():
        if agent_type == TEAM_ARCHITECT_AGENT_TYPE:
            continue
        tools = config.get("tools", [])
        assert plan_runtime_setting_change not in tools
        assert plan_runtime_settings_change not in tools
        assert apply_change not in tools

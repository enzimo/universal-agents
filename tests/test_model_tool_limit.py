"""Raising a model's tool cap when an agent asks and an administrator allows it (custom_agents.model_tool_limit).

The real runtime settings service and apply_change. A stand-in model refuses
more tools than it takes. Staging checks the raise and sends one test request
(a refusal stages nothing), applying sends it again before anything is
written, the cap lands in LLM_OVERRIDES.yaml for that exact model and the
running agent uses it at once. The cap belongs to the model, so with
authorization on only an administrator approves it, never the person who
asked; it only raises, never for a person's own model, and TeamLead can ask
for an agent type's model on a worker's behalf.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.tool_result_support import tool_json
import yaml
from strands.models import Model

from custom_agents.tool_loading import tool_limit
from custom_tools.providers.runtime_settings import plan_runtime_setting_change
from custom_tools.runtime_context import current_task_work
from tests.task_work_support import set_agent_ref
from tests.test_runtime_settings_tools import _apply_settings_change, _fake_agent, _overrides_path, _write_config
from tests.test_runtime_settings_tools import _signed_task_contexts  # noqa: F401 - the gateway's signing keys

PATH = "model.max_tools_per_request"


class _Model(Model):
    """A provider that takes at most ``accepts`` tools in one request, or fails with ``error``."""

    config: dict = {}

    def __init__(self, accepts: int, error: Exception | None = None) -> None:
        self.accepts = accepts
        self.error = error
        self.sent: list[int] = []

    def update_config(self, **_kw) -> None: ...

    def get_config(self) -> dict:
        return {}

    async def structured_output(self, *_a, **_k):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **_kw):
        self.sent.append(len(tool_specs or []))
        if self.error is not None:
            raise self.error
        if len(tool_specs or []) > self.accepts:
            raise RuntimeError(f"Invalid 'tools': array too long. Expected at most {self.accepts}.")
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockDelta": {"delta": {"text": "OK"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.fixture
def lead(tmp_path: Path):
    config_path = _write_config(tmp_path)
    agent = _fake_agent(config_path)
    agent.model_capabilities = {}
    agent.request_timeout_seconds = 30
    agent.provider_model = _Model(accepts=200)
    agent.tested_models: list[str] = []

    def configure(profile):
        agent.tested_models.append(f"{profile.provider}/{profile.model_id}")
        return agent.provider_model

    agent._configure_model_for_profile = configure
    set_agent_ref(agent)
    yield agent, config_path
    set_agent_ref(None)


def stage(value, **extra) -> dict:
    return json.loads(plan_runtime_setting_change._tool_func(path=PATH, value=value, reason="The plan needs more tools at once.", **extra))


def saved_caps(config_path: Path) -> dict:
    path = _overrides_path(config_path)
    return (yaml.safe_load(path.read_text()) or {}).get("model_capabilities", {}) if path.exists() else {}


def test_an_agreed_raise_is_tested_again_then_saved_for_that_model(lead) -> None:
    agent, config_path = lead
    plan = stage(160)

    result = json.loads(_apply_settings_change(plan["change_id"], confirmed=True))

    assert not result.get("error"), result
    assert agent.provider_model.sent == [160, 160], "tested at staging and again right before writing"
    assert saved_caps(config_path)["litellm"]["old/model"]["max_tools_per_request"] == 160
    assert tool_limit(agent) == (160, "litellm", "old/model"), "the running agent uses it at once"
    assert result["model_tool_limit"] == {"provider": "litellm", "model_id": "old/model", "max_tools_per_request": 160}
    assert result["live_applied"] == ["model_capabilities.litellm.old/model.max_tools_per_request"]


def test_a_model_that_refuses_at_apply_time_keeps_its_cap(lead) -> None:
    agent, config_path = lead
    plan = stage(160)
    agent.provider_model = _Model(accepts=128)

    result = json.loads(_apply_settings_change(plan["change_id"], confirmed=True))

    assert result["phase"] == "preflight" and "refused a request with 160 tools" in result["error"]
    assert saved_caps(config_path) == {} and tool_limit(agent)[0] == 128


def test_a_persons_own_model_cannot_be_raised_this_way(lead) -> None:
    agent, config_path = lead
    # The turn runs on the person's own model (its work record's person_model).
    current_task_work().person_model = SimpleNamespace(
        provider="openai", profile=SimpleNamespace(model_id="own/model")
    )

    plan = stage(160)

    assert "change_id" not in plan
    assert "a person's own model (own/model via openai)" in plan["error"]
    assert agent.provider_model.sent == [] and saved_caps(config_path) == {}


def test_with_authorization_on_only_an_administrator_approves_the_raise(lead) -> None:
    from access_control.entities import PersonPrincipal
    from custom_agents import access_runtime
    from custom_messages.contracts.access_v2 import AccessReviewChoice
    from custom_tools.providers.changes import apply_change
    from custom_tools.runtime_context import _agent_ctx, bound_task_id, pending_durable_wait, task_work
    from tests.test_runtime_settings_tools import CEDAR_BINARY, _authorization_on, _PausingToolCall

    if not CEDAR_BINARY.is_file():
        pytest.skip("build ua-cedar-authorizer first (cargo build)")
    agent, _config_path = lead
    _authorization_on(agent)
    call = _PausingToolCall()
    task_id = bound_task_id() or getattr(agent, "test_task_id", "task_settings_1")
    try:
        plan = stage(160)
        with task_work(task_id, can_pause=True):
            waiting = tool_json(asyncio.run(apply_change._tool_func(plan["change_id"], "More tools at once", call)))
            wait = pending_durable_wait()
            assert wait is not None
            call.reasons.append(dict(wait.reason))
        assert waiting["status"] == "waiting", waiting
        assert agent.provider_model.sent == [160], "only the staging test before a person decides"
        requests = access_runtime.runtime_requests(agent)
        request = requests.service.store.get_request(call.reasons[0]["access_request_id"])
        asker_as_member = PersonPrincipal("user_1", "test_team", ("member",))
        assert not requests.may_decide(asker_as_member, request), "the person who asked cannot approve it"
        requests.decide(request.request_id, PersonPrincipal("admin_1", "test_team", ("owner",)), AccessReviewChoice.APPROVE)
        with task_work(task_id, can_pause=True):
            applied = tool_json(
                asyncio.run(apply_change._tool_func(plan["change_id"], "More tools at once", _PausingToolCall("tooluse_2")))
            )
    finally:
        _agent_ctx.set(None)

    assert request.change.owner_person_id is None
    assert applied["status"] == "applied", applied
    assert agent.provider_model.sent == [160, 160]
    assert tool_limit(agent)[0] == 160

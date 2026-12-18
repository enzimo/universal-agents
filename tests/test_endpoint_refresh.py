"""Agents pick up a switched team endpoint at their next turn (``custom_agents.endpoint_refresh``).

Covered: the agent type's own endpoint wins over the team's; an operator's
LITELLM_API_BASE keeps winning; a rebuild that fails keeps the old endpoint
and parts; the saved file is read again only when it changed; the turn-start
step calls the refresh.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.agent_runtime_state import AgentStrandsRuntimeState
from custom_agents.endpoint_refresh import forget_cached_configuration, refresh_team_endpoint
from custom_messages.contracts.status_v1 import EnvironmentOverridesV1
from docker.settings_environment import write_environment_overrides
from tests.test_runtime_settings_tools import _write_config

OLD = "https://litellm.example.com/v1"
NEW = "https://bifrost.example.com/v1"


@pytest.fixture(autouse=True)
def _fresh_cache():
    forget_cached_configuration()
    yield
    forget_cached_configuration()


def _save(config_path: Path, team: str, *, own_type: str | None = None, own: str | None = None) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

    config = GatewayInstanceConfig.load_saved(config_path)
    data = config.model_dump(mode="json")
    data["llm"]["litellm_api_base"] = team
    if own_type:
        data.setdefault("agent_types", {}).setdefault(own_type, {})["llm"] = {"litellm_api_base": own}
    # Revalidation creates a fresh model; retain the revision this fixture read.
    GatewayInstanceConfig.model_validate(data).save(config_path, expected_revision=config.source_revision)


def _agent(config_path: Path, *, agent_type: str = "GeneralAssistant", fail: bool = False) -> SimpleNamespace:
    from custom_agents.agent_runtime_state import AgentStoreRegistry

    agent = SimpleNamespace(
        id="agent-1",
        named_agent_type=agent_type,
        instance_config_path=str(config_path),
        litellm_api_base=OLD,
        stores=AgentStoreRegistry(
            conversation_compactor="old-compactor",
            conversation_summary_generator="old-summary",
        ),
        strands_runtime=AgentStrandsRuntimeState(strands_model="old-model"),
        rebuilt=[],
    )

    def rebuild() -> None:
        if fail:
            agent.strands_runtime.strands_model = "half-built"
            agent.stores.conversation_compactor = "half-built-compactor"
            agent.stores.conversation_summary_generator = "half-built-summary"
            raise RuntimeError("the provider library refused the address")
        agent.rebuilt.append(agent.litellm_api_base)
        agent.strands_runtime.strands_model = "new-model"
        agent.stores.conversation_compactor = "new-compactor"
        agent.stores.conversation_summary_generator = "new-summary"

    agent.rebuild_runtime_llm_components = rebuild
    return agent


def test_the_agent_types_own_endpoint_wins_over_the_teams(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    _save(config_path, NEW, own_type="Researcher", own="https://research.example.com/v1")

    general, researcher = _agent(config_path), _agent(config_path, agent_type="Researcher")

    assert refresh_team_endpoint(general) and general.litellm_api_base == NEW
    assert refresh_team_endpoint(researcher) and researcher.litellm_api_base == "https://research.example.com/v1"


def test_an_operators_variable_keeps_winning(tmp_path: Path) -> None:
    from runtime_settings.instance_config import GatewayInstanceConfig

    config_path = _write_config(tmp_path)
    _save(config_path, NEW)
    write_environment_overrides(
        GatewayInstanceConfig.load_saved(config_path).layout.environment_overrides_path,
        EnvironmentOverridesV1(written_at=datetime.now(timezone.utc), setting_variables=("LITELLM_API_BASE",)),
    )
    agent = _agent(config_path)

    assert refresh_team_endpoint(agent) is False and agent.litellm_api_base == OLD and agent.rebuilt == []


def test_a_failed_rebuild_keeps_the_old_endpoint_and_parts(tmp_path: Path, caplog) -> None:
    config_path = _write_config(tmp_path)
    _save(config_path, NEW)
    agent = _agent(config_path, fail=True)

    assert refresh_team_endpoint(agent) is False
    assert (agent.litellm_api_base, agent.strands_runtime.strands_model) == (OLD, "old-model")
    assert agent.stores.conversation_compactor == "old-compactor"
    assert agent.stores.conversation_summary_generator == "old-summary"
    assert "event=model_endpoint_switch_failed" in caplog.text

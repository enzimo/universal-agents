from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from custom_agents.agent_runtime_state import (
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
)
from custom_agents.strands_agent import UniversalAgent


def test_apply_runtime_llm_override_restores_all_model_dependent_state_on_failure() -> None:
    old_compactor = object()
    old_summary_generator = object()
    old_strands_state = AgentStrandsRuntimeState(
        strands_model=object(),
        context_engine=object(),
        context_debug_dump_plugin=object(),
        strands_agent=object(),
        strands_parts=object(),
        strands_generation=3,
        skills_fingerprint=(("skill", 1, 1),),
    )
    old_strands_snapshot = old_strands_state.snapshot_llm_components()
    agent = SimpleNamespace(
        id="agent_1",
        model_provider="litellm",
        model_id="old/model",
        supports_image_input=False,
        supports_audio_input=False,
        logger=logging.getLogger("test.runtime_model_switch"),
        stores=AgentStoreRegistry(
            conversation_compactor=old_compactor,
            conversation_summary_generator=old_summary_generator,
        ),
        strands_runtime=old_strands_state,
    )

    def _failing_rebuild() -> None:
        agent.strands_runtime.strands_model = object()
        agent.stores.conversation_compactor = object()
        agent.stores.conversation_summary_generator = object()
        agent.strands_runtime.context_engine = object()
        agent.strands_runtime.strands_agent = object()
        agent.strands_runtime.strands_parts = object()
        agent.strands_runtime.strands_generation = 99
        agent.strands_runtime.context_debug_dump_plugin = object()
        agent.strands_runtime.skills_fingerprint = (("changed", 2, 2),)
        raise RuntimeError("simulated rebuild failure")

    agent.rebuild_runtime_llm_components = _failing_rebuild

    with pytest.raises(RuntimeError, match="simulated rebuild failure"):
        UniversalAgent.apply_runtime_llm_override(
            agent,
            "litellm",
            "candidate/model",
            supports_image_input=True,
            supports_audio_input=True,
            source="test",
        )

    assert agent.model_provider == "litellm"
    assert agent.model_id == "old/model"
    assert agent.supports_image_input is False
    assert agent.supports_audio_input is False
    assert agent.stores.conversation_compactor is old_compactor
    assert agent.stores.conversation_summary_generator is old_summary_generator
    assert agent.strands_runtime.snapshot_llm_components() == old_strands_snapshot


def _running_agent(tmp_path, *, failover: bool) -> tuple[SimpleNamespace, list[int | None]]:
    """A running InternalImprovementAgent at 800,000 tokens, with the real refresh methods."""

    override = tmp_path / "LLM_OVERRIDES.yaml"
    override.write_text(
        "agent_types:\n  InternalImprovementAgent:\n    provider: litellm\n    model_id: gpt-6-luna\n"
        "    context_window_tokens: 800000\n",
        encoding="utf-8",
    )
    rebuilt_with: list[int | None] = []
    agent = SimpleNamespace(
        id="iia_1",
        team_id="team_1",
        named_agent_type="InternalImprovementAgent",
        instance_root=str(tmp_path),
        llm_override_path=str(override),
        model_provider="litellm",
        model_id="gpt-6-luna",
        strands_runtime=AgentStrandsRuntimeState(
            configured_model_provider="litellm",
            configured_model_id="gpt-6-luna",
            strands_model=object(),
            context_engine=object(),
            strands_agent=object(),
            strands_parts=object(),
            strands_generation=1,
            context_debug_dump_plugin=object(),
            skills_fingerprint=(("skill", 1, 1),),
        ),
        reasoning_effort=None,
        reasoning_summary=None,
        litellm_api_mode=None,
        context_window_tokens=800_000,
        supports_image_input=None,
        supports_audio_input=None,
        supports_file_input=None,
        model_capabilities={},
        llm_failover={"enabled": failover},
        logger=logging.getLogger("test.runtime_model_switch"),
        stores=AgentStoreRegistry(),
    )
    agent.rebuild_runtime_llm_components = lambda: rebuilt_with.append(agent.context_window_tokens)
    agent.apply_runtime_llm_profile = lambda profile, source="": UniversalAgent.apply_runtime_llm_profile(
        agent, profile, source=source
    )
    agent.apply_runtime_llm_override = lambda *args, **kwargs: UniversalAgent.apply_runtime_llm_override(
        agent, *args, **kwargs
    )
    agent.refresh_persistent_llm_override = lambda: UniversalAgent.refresh_persistent_llm_override(agent)
    return agent, rebuilt_with


@pytest.mark.parametrize("failover", [False, True])
@pytest.mark.parametrize(
    "saved,expected_window",
    [
        # TeamLead's change for another agent type (current_agent.llm.*, target_agent_type).
        (
            "agent_types:\n  InternalImprovementAgent:\n    provider: litellm\n    model_id: gpt-6-luna\n"
            "    context_window_tokens: 1050000\n",
            1_050_000,
        ),
        # TeamLead's workspace default (workspace_default.llm.*), for a type without its own entry.
        ("default:\n  provider: litellm\n  model_id: gpt-6-luna\n  context_window_tokens: 1050000\n", 1_050_000),
        (
            "agent_types:\n  InternalImprovementAgent:\n    provider: litellm\n    model_id: gpt-6-luna\n"
            "    context_window_tokens: null\n",
            None,
        ),
        ("default:\n  provider: litellm\n  model_id: gpt-6-luna\n  context_window_tokens: null\n", None),
    ],
    ids=["agent_type", "workspace_default", "clear_agent_type", "clear_workspace_default"],
)
def test_a_saved_model_change_reaches_another_running_agent_at_its_next_turn_without_a_restart(
    tmp_path, failover: bool, saved: str, expected_window: int | None
) -> None:
    # Owner's report 2026-10-11: TeamLead was told these changes need a manager restart.
    # They do not: every turn starts by reading LLM_OVERRIDES.yaml again (turn.py _prepare_turn),
    # and the agent rebuilds its model and compactor with the new window.
    from custom_agents import model_failover_runtime

    agent, rebuilt_with = _running_agent(tmp_path, failover=failover)
    (tmp_path / "LLM_OVERRIDES.yaml").write_text(saved, encoding="utf-8")

    assert agent.context_window_tokens == 800_000  # an idle agent still shows the old value
    model_failover_runtime.refresh_runtime_llm_selection(agent)

    assert agent.context_window_tokens == expected_window
    assert rebuilt_with == [expected_window]

from custom_tools.providers.changes import apply_change
from custom_tools.providers.access import ACCESS_TOOLS
from unittest.mock import MagicMock, patch

from custom_agents.access_runtime import AccessDecisionHook
from custom_agents.agent_instructions import (
    ACCESS_PROMPT_RULE,
    shared_agent_base_prompt,
)
from custom_agents.strands_team import create_strands_agent
from strands.tools.mcp import MCPClient
from custom_tools.providers.capabilities import (
    mcp_connections,
    specialist_definitions,
)
from custom_tools.providers.runtime_settings import (
    plan_runtime_setting_change,
)


def test_create_strands_agent_rejects_direct_mcp_without_instance_registry(
    tmp_path,
) -> None:
    runtime_profile = {
        "name": "skills_mcp",
        "transport": "streamable_http",
        "server_url": "http://127.0.0.1:65535/mcp",
        "tool_name_prefix": "skills_mcp",
        "include_tools": ["load_skill"],
    }
    with patch("custom_agents.strands_agent.Agent") as strands_agent_class, patch(
        "custom_agents.strands_agent.UniversalAgent._configure_model",
        return_value=MagicMock(),
    ):
        agent = create_strands_agent(
            {
                "team_id": "team_mcp_runtime",
                "role": "Specialist",
                "goal": "Use one reviewed MCP operation.",
                "backstory": "MCP runtime integration test.",
                "tools": [],
                "named_agent_type": "MCPRuntimeAgent",
                "external_mcp_servers": [runtime_profile],
                "authorization_config": {"enabled": True},
                "task_history_db_path": str(tmp_path / "task_history.db"),
                "storage_sqlite_path": str(tmp_path / "task_history.db"),
                "instance_root": str(tmp_path / "instance"),
            }
        )

    providers = [tool for tool in agent.tools if isinstance(tool, MCPClient)]
    assert providers == [], "no MCP client is built at startup; servers load before model calls"
    assert agent.mcp_configured_connection_ids == []
    assert not hasattr(agent, "mcp_profiles"), "an agent keeps no copy of the MCP profiles"
    # Brokered MCP calls are decided by the broker's access gate; the agent
    # keeps no MCP rules of its own.
    assert not hasattr(agent, "protected_capability_invocations")
    # Every function tool call is decided by the access hook on the agent's Strands agent.
    assert any(isinstance(hook, AccessDecisionHook) for hook in strands_agent_class.call_args.kwargs["hooks"])


def test_create_strands_agent_omits_optional_permission_surface_when_disabled(tmp_path) -> None:
    backstory = f"""{shared_agent_base_prompt}

## Access

- Ask with request_access.

## Protected TeamArchitect Profile

- Stage `team_lead.soul` with `plan_runtime_setting_change` and apply it with
  `apply_change` after conversational agreement.
"""
    with patch("custom_agents.strands_agent.Agent"), patch(
        "custom_agents.strands_agent.UniversalAgent._configure_model",
        return_value=MagicMock(),
    ):
        agent = create_strands_agent(
            {
                "team_id": "team_disabled",
                "role": "Manager",
                "goal": "Run the team.",
                "backstory": backstory,
                "tools": [
                    *ACCESS_TOOLS,
                    mcp_connections,
                    specialist_definitions,
                    plan_runtime_setting_change,
                    apply_change,
                ],
                "named_agent_type": "TeamArchitect",
                "is_team_lead": True,
                "authorization_config": {"enabled": False},
                "task_history_db_path": str(tmp_path / "task_history.db"),
                "storage_sqlite_path": str(tmp_path / "task_history.db"),
                "instance_root": str(tmp_path / "instance"),
            }
        )

    tool_names = {getattr(tool, "__name__", getattr(tool, "name", str(tool))) for tool in agent.tools}
    assert "mcp_connections" in tool_names
    assert "specialist_definitions" in tool_names
    assert "plan_runtime_setting_change" in tool_names
    assert "apply_change" in tool_names
    assert ACCESS_PROMPT_RULE not in agent.backstory
    assert "## Access\n" not in agent.backstory
    assert not {"request_access", "restrict_access", "list_my_access"} & tool_names
    assert "team_lead.soul" in agent.backstory
    assert "request_access" not in agent.system_prompt
    assert agent.openai_codex["base_url"] == "https://chatgpt.com/backend-api/codex"
    assert agent.xai_oauth["base_url"] == "https://api.x.ai/v1"

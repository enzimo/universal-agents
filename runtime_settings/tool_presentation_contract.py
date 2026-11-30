"""Shared names for ``agent.tool_presentation``: how an agent's tools are shown to its model.

Why: every model call carries the full definition of every tool the model can
see (about 12,000 tokens for a worker, 19,000 for the team lead), which costs
context and makes the model choose worse. The setting picks how tools are shown:

- ``index_and_scripts`` (default): only the catalog's ``always_shown`` tools
  and functions, plus the groups the agent's definition names
  (``default_tools``), keep full definitions. Every other held tool waits in a
  one-line index in the system prompt, callable in one step with ``call_tool``
  or loaded with ``use_tools`` (``custom_agents.tool_index``), and
  ``run_tool_script`` lets a short sandboxed script chain read-level tools
  without loading them.
- ``index``: the same core and one-line index, without ``run_tool_script``.
- ``full_definitions``: the model sees every tool it holds, except the
  catalog's ``on_request`` groups, which wait for ``use_tools``.

Configuration validates the value (``runtime_settings.agents``) and the agent
reads it from its tool settings (``custom_agents.tool_presentation``), so the
settings layer never imports agent code.
"""

TOOL_PRESENTATION_FULL_DEFINITIONS = "full_definitions"
TOOL_PRESENTATION_INDEX = "index"
TOOL_PRESENTATION_INDEX_AND_SCRIPTS = "index_and_scripts"
TOOL_PRESENTATIONS = (
    TOOL_PRESENTATION_FULL_DEFINITIONS,
    TOOL_PRESENTATION_INDEX,
    TOOL_PRESENTATION_INDEX_AND_SCRIPTS,
)
DEFAULT_TOOL_PRESENTATION = TOOL_PRESENTATION_INDEX_AND_SCRIPTS

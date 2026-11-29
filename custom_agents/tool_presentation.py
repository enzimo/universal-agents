"""How one agent's tools are shown to its model (``agent.tool_presentation``).

The values and their meaning are in ``runtime_settings.tool_presentation_contract``.
The setting travels with the operator's other tool settings in the agent's
``tool_filter`` (``custom_agents.strands_team``). This module answers the two
questions the rest of the runtime asks:

- which catalog tools wait to be loaded for this agent (``on_request_groups``):
  the catalog's ``on_request`` list with ``full_definitions``; with an index,
  every catalog tool that has functions, except the catalog's ``always_shown``
  tools. Their kept-shown functions (``on_request`` ``keep_shown``) stay
  shown in every setting, and functions marked ``always_shown: true`` in
  ``functions.yaml`` stay shown in index setups;
- whether the agent may run tool scripts (``scripts_enabled``), and which
  functions it is never shown without them (``withheld_functions``).

The groups an agent's definition names in ``default_tools`` stay shown in
every setting (``custom_agents.tool_loading.hidden_tool_ids``).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from typing import Any

from custom_tools.code_sandbox import tool_script_sandbox_refusal
from runtime_settings.tool_presentation_contract import (
    DEFAULT_TOOL_PRESENTATION,
    TOOL_PRESENTATION_FULL_DEFINITIONS,
    TOOL_PRESENTATION_INDEX_AND_SCRIPTS,
    TOOL_PRESENTATIONS,
)

logger = logging.getLogger(__name__)

# Built per catalog object and setting: the catalog is replaced, never changed in place, when it reloads.
# Each entry keeps its catalog alive, so a new catalog can never reuse a cached id.
_GROUPS_CACHE: dict[tuple[int, str], tuple[Any, Mapping[str, frozenset[str]]]] = {}
_LOGGED_SCRIPT_UNAVAILABLE_REASONS: set[str] = set()
_LOGGED_SCRIPT_UNAVAILABLE_LOCK = threading.Lock()


def _log_scripts_unavailable_once(reason: str) -> None:
    """Log once per refusal reason when tool scripts are treated as off on this host."""

    with _LOGGED_SCRIPT_UNAVAILABLE_LOCK:
        if reason in _LOGGED_SCRIPT_UNAVAILABLE_REASONS:
            return
        _LOGGED_SCRIPT_UNAVAILABLE_REASONS.add(reason)
    logger.warning(
        "Tool scripts are unavailable on this host and will be treated as off; agents will use the tool index directly. "
        "event=tool_scripts_unavailable reason=%s",
        reason,
    )


def presentation(agent: Any) -> str:
    """The agent's tool presentation; an unknown value is logged and treated as the default."""

    value = str((getattr(agent, "tool_filter", None) or {}).get("tool_presentation") or DEFAULT_TOOL_PRESENTATION)
    if value in TOOL_PRESENTATIONS:
        return value
    # Configuration validates the value, so this means a caller built the agent by hand.
    logger.warning(
        "An agent has an unknown tool presentation; using the default (%s). "
        "event=tool_presentation_unknown agent_id=%s value=%s",
        DEFAULT_TOOL_PRESENTATION,
        getattr(agent, "id", None),
        value,
    )
    return DEFAULT_TOOL_PRESENTATION


def index_enabled(agent: Any) -> bool:
    """Whether the agent's held tools beyond its core wait in a one-line index."""

    return presentation(agent) != TOOL_PRESENTATION_FULL_DEFINITIONS


def scripts_enabled(agent: Any) -> bool:
    """Whether the agent may call its read-level tools from ``run_tool_script``.

    Treated as off (with one logged warning per reason) when this host cannot
    provide the Landlock + seccomp socket-blocking sandbox tool scripts need.
    """

    if presentation(agent) != TOOL_PRESENTATION_INDEX_AND_SCRIPTS:
        return False
    refusal = tool_script_sandbox_refusal()
    if refusal is not None:
        _log_scripts_unavailable_once(refusal)
        return False
    return True


TOOL_SCRIPTS_TOOL_ID = "fn:tool_scripts"
CALL_TOOL_NAME = "call_tool"
DESCRIBE_TOOLS_NAME = "describe_tools"
# Index-setup helpers kept available whenever a non-empty operator allowlist is used with the tool index,
# and withheld in full_definitions where every shown tool already carries its full schema.
INDEX_MECHANISM_TOOLS = frozenset({CALL_TOOL_NAME, DESCRIBE_TOOLS_NAME})


def withheld_functions(agent: Any, catalog: Any) -> frozenset[str]:
    """Functions never shown to this agent for its tool presentation setting.

    - ``call_tool`` and ``describe_tools`` are shown only when the tool index is
      on (``index`` or ``index_and_scripts``); ``full_definitions`` withholds
      both because every shown tool already carries its full schema.
    - ``fn:tool_scripts`` functions (``run_tool_script``) are shown only when
      tool scripts are on and available on this host (``scripts_enabled``).

    Every agent holds ``fn:tool_loading`` and ``fn:tool_scripts`` by its role,
    so the setting (and host sandbox availability), not a grant, decides whether
    the model sees them; ``CallToolHook`` and ``run_tool_script`` also refuse
    when their mode is off.
    """

    withheld: set[str] = set()
    if not index_enabled(agent):
        withheld.update(INDEX_MECHANISM_TOOLS)
    if not scripts_enabled(agent):
        withheld.update(
            name for name, binding in catalog.functions.items() if binding.tool_id == TOOL_SCRIPTS_TOOL_ID
        )
    return frozenset(withheld)


def on_request_groups(agent: Any, catalog: Any) -> Mapping[str, frozenset[str]]:
    """Catalog tool id -> its kept-shown functions, for every tool that waits to be loaded for this agent."""

    configured: Mapping[str, frozenset[str]] = getattr(catalog, "on_request", {}) or {}
    mode = presentation(agent)
    if mode == TOOL_PRESENTATION_FULL_DEFINITIONS:
        return configured
    key = (id(catalog), mode)
    cached = _GROUPS_CACHE.get(key)
    if cached is not None and cached[0] is catalog:
        return cached[1]
    always_shown = frozenset(getattr(catalog, "always_shown", ()) or ())
    with_functions = {binding.tool_id for binding in catalog.functions.values()}
    always_shown_by_group: dict[str, set[str]] = {}
    for name, binding in catalog.functions.items():
        if getattr(binding, "always_shown", False):
            always_shown_by_group.setdefault(binding.tool_id, set()).add(name)
    groups = {
        tool_id: configured.get(tool_id, frozenset()) | frozenset(always_shown_by_group.get(tool_id, ()))
        for tool_id in sorted(with_functions - always_shown)
    }
    if len(_GROUPS_CACHE) > 16:  # catalogs reload rarely; keep only recent ones
        _GROUPS_CACHE.clear()
    _GROUPS_CACHE[key] = (catalog, groups)
    return groups


__all__ = [
    "CALL_TOOL_NAME",
    "DESCRIBE_TOOLS_NAME",
    "INDEX_MECHANISM_TOOLS",
    "index_enabled",
    "on_request_groups",
    "presentation",
    "scripts_enabled",
    "withheld_functions",
]

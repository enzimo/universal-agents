"""The one-line index of an agent's tools, and the exact inputs ``describe_tools`` shows.

Why: full tool definitions cost about 250 tokens each on every model call and
crowd the model's choice; a search function alone can miss a tool, and then
the model never learns it exists. With ``agent.tool_presentation`` set to
``index`` or ``index_and_scripts`` (``custom_agents.tool_presentation``), only
the core tools keep full definitions, and every other tool the agent holds is
listed here in one line: its name and the first sentence of its own
description. The list is complete for what the agent holds, so nothing it
holds depends on search to be found.

How it works:

- **What is listed.** The functions the agent holds now (with authorization on
  the grants the tool-list sync computed for the task's person, with it off
  the definition's tools) that are not shown in full. Loading a group does not
  change the index, so the system prompt stays the same while the agent loads
  and unloads groups; it changes only when what the agent holds changes.
- **Where it goes.** ``ToolIndexHook`` updates the Strands agent's system
  prompt on the first model call of an invocation (after the tool-list sync)
  and freezes it for the rest of that invocation so ``system_prompt`` stays
  byte-identical across mid-turn tool loops. Any change to held tools mid-turn
  takes effect in the index on the next invocation (while access approval tool
  results already tell the model about newly approved tools during the turn).
  Strands reads the system prompt after these hooks.
- **Using a listed function.** ``call_tool`` or a direct call by name
  (``custom_agents.tool_loading.OnRequestToolHook``) runs the function in one
  step without loading its group into later model calls; ``use_tools`` loads
  its group, and ``describe_tools`` returns the exact inputs (``signature``).
  With tool scripts, functions marked ``script`` run from ``run_tool_script``
  without loading (``script_inputs``). Nothing here gives access: the access
  hook decides every call.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from strands.hooks import (
    AfterInvocationEvent,
    BeforeInvocationEvent,
    BeforeModelCallEvent,
    HookProvider,
    HookRegistry,
)

from ua_kernel.tool_presentation_names import CALL_TOOL_NAME
from custom_agents.tool_signatures import COMPACT_SIGNATURE_MAX_ENUM, signature
from custom_messages.contracts.access_v2 import AccessLevel

logger = logging.getLogger(__name__)

# After the tool-list sync (-100) has recorded what the agent holds, before the person's model (-50).
TOOL_INDEX_HOOK_ORDER = -90.0
# The longest first sentence an index line may carry (tests/test_tool_index.py checks every tool).
MAX_INDEX_SENTENCE_CHARS = 160
# Catalog tools whose functions never run from a tool script: loading and finding
# tools, the script tool itself, and model-context loading, which only a direct
# call can hand to the model. Functions that pause the running task with a local
# Strands interrupt cannot run inside a script either; those are marked
# ``pauses_task: true`` in ``ua_definitions/access/tools/functions.yaml`` and
# excluded automatically in ``script_inputs`` (for example ``fn:wait``'s ``wait``).
SCRIPT_EXCLUDED_TOOLS = frozenset({"fn:tool_loading", "fn:tool_scripts", "fn:readonly_inspection"})
SCRIPT_EXCLUDED_FUNCTIONS = frozenset({"load_local_media_for_model_context"})

_SENTENCE_END = re.compile(r"(.+?[.!?])(?:\s|$)")


def first_sentence(description: str) -> str:
    """The first sentence of a tool's description (its first paragraph when it has no sentence end)."""

    paragraph = " ".join(str(description or "").strip().split("\n\n")[0].split())
    match = _SENTENCE_END.match(paragraph)
    return match.group(1) if match else paragraph


@dataclass(frozen=True)
class ScriptInputs:
    """The inputs a tool script may call a function with: any (``argument`` None), or these values of one argument."""

    argument: str | None = None
    values: tuple[str, ...] = ()

    def allows(self, inputs: Mapping[str, Any]) -> bool:
        return self.argument is None or inputs.get(self.argument) in self.values


def script_inputs(catalog: Any, name: str) -> ScriptInputs | None:
    """When a tool script may call this function: the inputs it may use, or None when it may not.

    A script calls only operations the catalog rates ``read``: a function with
    a fixed read level for any inputs, and an action tool only for the
    argument values whose level is read. Dispatchers (``secure_cli``,
    ``invoke_installed_permission``) are not catalog functions and never
    qualify, nor do the excluded tools and functions above.
    """

    binding = catalog.functions.get(name)
    if (
        binding is None
        or binding.tool_id in SCRIPT_EXCLUDED_TOOLS
        or name in SCRIPT_EXCLUDED_FUNCTIONS
        or getattr(binding, "pauses_task", False)
    ):
        return None
    if binding.level is not None:
        return ScriptInputs() if binding.level is AccessLevel.READ else None
    if not binding.argument:
        return None
    pauses_vals: frozenset[str] = getattr(binding, "pauses_task_values", frozenset()) or frozenset()
    values = tuple(
        sorted(
            value
            for value, level in binding.values.items()
            if level is AccessLevel.READ and str(value).lower() not in pauses_vals
        )
    )
    return ScriptInputs(binding.argument, values) if values else None


def script_note(catalog: Any, name: str) -> str:
    """How an index line marks a function a script may call: ``script`` or ``script: action=list|read``."""

    allowed = script_inputs(catalog, name)
    if allowed is None:
        return ""
    if allowed.argument is None:
        return "script"
    return f"script: {allowed.argument}={'|'.join(allowed.values)}"


INDEX_HEADER = (
    "Your other tools:",
    "Each line below is a tool function you hold whose full definition is not in your tool list. "
    f"Call it in one step with {CALL_TOOL_NAME}(name='<function>', inputs={{...}}) "
    f"(tools already in your tool list are called directly, not through {CALL_TOOL_NAME}). "
    "A line shows required inputs, key optional inputs marked '?', and '+N optional' for the rest. "
    "describe_tools(names=['<function>']) gives all optional inputs and their allowed values, "
    "and use_tools(tool_ids=['<group id>']) loads a group's full definitions.",
)
INDEX_SCRIPT_NOTE = (
    "Functions marked script also run from run_tool_script without loading: use it to chain several "
    "lookups and return only what you need. A mark like script: action=list|read allows only those values."
)


def _by_group(catalog: Any, names: Iterable[str], tools: Mapping[str, Any]) -> dict[str, list[str]]:
    """Catalog functions among ``names`` that have a tool, by the group ``use_tools`` loads."""

    by_group: dict[str, list[str]] = {}
    for name in sorted(set(names)):
        binding = catalog.functions.get(name)
        if binding is not None and name in tools:
            by_group.setdefault(binding.tool_id, []).append(name)
    return by_group


def _group_lines(catalog: Any, tool_id: str, names: list[str], tools: Mapping[str, Any], *, scripts: bool) -> list[str]:
    tool = catalog.tools.get(tool_id)
    lines = [f"{tool_id} ({getattr(tool, 'display_name', '') or tool_id})"]
    for name in names:
        note = script_note(catalog, name) if scripts else ""
        marker = f" [{note}]" if note else ""
        binding = catalog.functions.get(name)
        key_inputs = getattr(binding, "key_inputs", ()) if binding is not None else ()
        label = signature(name, tools[name], compact=True, key_inputs=key_inputs)
        lines.append(f"- {label}{marker}: {first_sentence(_description(tools[name]))}")
    return lines


def group_index_text(
    catalog: Any, tool_id: str, names: Iterable[str], tools: Mapping[str, Any], *, scripts: bool
) -> str:
    """One group's index heading and compact function lines, or empty when no listed function exists."""

    available = [name for name in sorted(set(names)) if name in tools]
    if not available:
        return ""
    return "\n".join(_group_lines(catalog, tool_id, available, tools, scripts=scripts))


def _mcp_index_summary(description: str) -> str:
    """First sentence of an external MCP tool's description, capped to keep the index compact."""

    sentence = first_sentence(description)
    if len(sentence) <= MAX_INDEX_SENTENCE_CHARS:
        return sentence
    return sentence[: MAX_INDEX_SENTENCE_CHARS - 3].rstrip() + "..."


def _mcp_group_lines(catalog: Any, tool_id: str, tools_by_name: Mapping[str, Any]) -> list[str]:
    tool = catalog.tools.get(tool_id)
    lines = [f"{tool_id} ({getattr(tool, 'display_name', '') or tool_id})"]
    for name in sorted(tools_by_name):
        mcp_tool = tools_by_name[name]
        label = signature(name, mcp_tool, compact=True)
        summary = _mcp_index_summary(_description(mcp_tool))
        lines.append(f"- {label}: {summary}" if summary else f"- {label}")
    return lines


def mcp_group_index_text(catalog: Any, tool_id: str, tools_by_name: Mapping[str, Any]) -> str:
    """One MCP server's index heading and compact tool lines, or empty when no tool exists."""

    if not tools_by_name:
        return ""
    return "\n".join(_mcp_group_lines(catalog, tool_id, tools_by_name))


def index_text(
    catalog: Any,
    names: Iterable[str],
    tools: Mapping[str, Any],
    *,
    scripts: bool,
    mcp_tools_by_server: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """The prompt's index of the functions in ``names`` plus indexed MCP server tools, or empty."""

    by_group = _by_group(catalog, names, tools)
    mcp_groups = {
        tid: dict(server_tools)
        for tid, server_tools in sorted((mcp_tools_by_server or {}).items())
        if server_tools
    }
    if not by_group and not mcp_groups:
        return ""
    lines = [*INDEX_HEADER, *((INDEX_SCRIPT_NOTE,) if scripts else ())]
    for tool_id in sorted(by_group):
        lines.extend(_group_lines(catalog, tool_id, by_group[tool_id], tools, scripts=scripts))
    for tool_id, server_tools in mcp_groups.items():
        lines.extend(_mcp_group_lines(catalog, tool_id, server_tools))
    return "\n".join(lines)


def _description(tool: Any) -> str:
    spec = getattr(tool, "tool_spec", None) or {}
    return str(spec.get("description") or "")


def described(name: str, tool: Any, catalog: Any, *, scripts: bool) -> dict[str, Any]:
    """What ``describe_tools`` returns for one function."""

    binding = catalog.functions.get(name)
    entry: dict[str, Any] = {
        "name": name,
        "signature": signature(name, tool),
        "description": _description(tool).strip(),
        "group": binding.tool_id if binding is not None else None,
    }
    if scripts:
        note = script_note(catalog, name)
        entry["tool_script"] = note or "no: call it directly"
    return entry


class ToolIndexHook(HookProvider):
    """Apply the held-tool index on the first model call of each invocation without mutating mid-turn.

    Replaces only its own previously injected block and keeps it as the final
    system-prompt block so plugins that re-append their own block on
    ``BeforeInvocationEvent`` (such as AgentSkills' ``<available_skills>`` menu)
    stay in a deterministic order across turns (base -> skills -> tool index).
    During an active invocation, once the first model call has frozen the index,
    mid-turn holding changes are deferred to the next invocation so the cached
    system-prompt prefix remains byte-identical within the turn.
    """

    name = "tool_index"

    def __init__(self, agent: Any, parts: Any) -> None:
        self.agent = agent
        self.parts = parts
        self._text: str | None = None
        self._injected: str = ""
        self._in_invocation: bool = False
        self._applied_in_invocation: bool = False

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(BeforeInvocationEvent, self.before_invocation, order=TOOL_INDEX_HOOK_ORDER)
        registry.add_callback(AfterInvocationEvent, self.after_invocation, order=TOOL_INDEX_HOOK_ORDER)
        registry.add_callback(BeforeModelCallEvent, self.before_model_call, order=TOOL_INDEX_HOOK_ORDER)

    def before_invocation(self, event: BeforeInvocationEvent) -> None:
        del event
        self._in_invocation = True
        self._applied_in_invocation = False

    def after_invocation(self, event: AfterInvocationEvent) -> None:
        del event
        self._in_invocation = False
        self._applied_in_invocation = False

    def before_model_call(self, event: BeforeModelCallEvent) -> None:
        try:
            text = self.current_text()
            if self._in_invocation and self._applied_in_invocation:
                if text != self._text:
                    logger.info(
                        "Deferring mid-turn tool index update to keep system prompt stable. "
                        "event=tool_index_mid_turn_update_deferred agent_id=%s lines=%d",
                        getattr(self.agent, "id", None),
                        text.count("\n- "),
                    )
                return
            if self._in_invocation:
                self._applied_in_invocation = True
            if self._is_current(event.agent, text):
                return
            changed = text != self._text
            self._apply(event.agent, text)
            self._text = text
            if changed:
                logger.info(
                    "The agent's tool index changed. event=tool_index_applied agent_id=%s lines=%d",
                    getattr(self.agent, "id", None),
                    text.count("\n- "),
                )
        except Exception:  # noqa: BLE001 - the prompt keeps its last index; access still decides every call
            logger.exception(
                "Could not update the agent's tool index. event=tool_index_failed agent_id=%s",
                getattr(self.agent, "id", None),
            )

    def _is_current(self, strands_agent: Any, text: str) -> bool:
        if text != self._text:
            return False
        if not text:
            return True
        content = getattr(strands_agent, "system_prompt_content", None)
        if isinstance(content, list):
            return bool(content) and content[-1] == {"text": self._injected}
        current = str(getattr(strands_agent, "system_prompt", None) or "")
        return bool(self._injected and current.endswith(self._injected))

    def _apply(self, strands_agent: Any, text: str) -> None:
        content = getattr(strands_agent, "system_prompt_content", None)
        if isinstance(content, list):
            blocks = list(content)
            if self._injected:
                previous = {"text": self._injected}
                if previous in blocks:
                    blocks.remove(previous)
            if text:
                blocks.append({"text": text})
                self._injected = text
            else:
                self._injected = ""
            strands_agent.system_prompt = blocks
            return

        current = str(getattr(strands_agent, "system_prompt", None) or "")
        if self._injected and self._injected in current:
            had_prefix_gap = self._injected.startswith("\n\n")
            at_start = current.startswith(self._injected)
            current = current.replace(self._injected, "", 1)
            if at_start and not had_prefix_gap and current.startswith("\n\n"):
                current = current[2:]
        if text:
            block = f"\n\n{text}" if current else text
            strands_agent.system_prompt = f"{current}{block}"
            self._injected = block
        else:
            strands_agent.system_prompt = current
            self._injected = ""

    def current_text(self) -> str:
        from custom_agents._ports import TOOL_CATALOG_PORT
        from custom_agents.access_runtime import runtime_access
        from custom_agents.tool_loading import offered, shown_names
        from custom_agents.tool_presentation import scripts_enabled

        catalog = runtime_access(self.agent).catalog
        callable_now = callable_functions(self.agent, catalog, self.parts)
        # Shown in full before anything loads: the core, kept-shown functions.
        indexed = callable_now - shown_names(self.agent, catalog, callable_now, at_start=True)
        mcp_tools_by_server: dict[str, dict[str, Any]] = {}
        servers = getattr(getattr(self.parts, "sync", None), "servers", None)
        if servers is not None and callable(getattr(servers, "loaded_tool_map", None)):
            for mcp_name, (server_tool_id, mcp_tool) in servers.loaded_tool_map().items():
                if offered(self.agent, [mcp_tool]):
                    mcp_tools_by_server.setdefault(server_tool_id, {})[mcp_name] = mcp_tool
        return index_text(
            catalog,
            indexed,
            TOOL_CATALOG_PORT.require().trusted_tools(),
            scripts=scripts_enabled(self.agent),
            mcp_tools_by_server=mcp_tools_by_server,
        )


def held_functions(agent: Any, parts: Any) -> set[str]:
    """The catalog functions the agent holds now: the sync's record, else the definition's tools."""

    from ua_kernel.provider_contract import tool_name

    sync = getattr(parts, "sync", None)
    recorded = getattr(sync, "held_functions", None)
    if recorded is not None:
        return set(recorded)
    return {tool_name(tool) for tool in getattr(agent, "tools", ()) or ()}


def callable_functions(agent: Any, catalog: Any, parts: Any) -> set[str]:
    """Catalog functions this agent can call now: held, kept by tool settings, and not withheld by presentation."""

    from custom_agents.tool_loading import offered_names
    from custom_agents.tool_presentation import withheld_functions

    return offered_names(agent, held_functions(agent, parts)) - withheld_functions(agent, catalog)


__all__ = [
    "COMPACT_SIGNATURE_MAX_ENUM",
    "MAX_INDEX_SENTENCE_CHARS",
    "SCRIPT_EXCLUDED_FUNCTIONS",
    "SCRIPT_EXCLUDED_TOOLS",
    "ScriptInputs",
    "TOOL_INDEX_HOOK_ORDER",
    "ToolIndexHook",
    "callable_functions",
    "described",
    "first_sentence",
    "group_index_text",
    "held_functions",
    "index_text",
    "mcp_group_index_text",
    "script_inputs",
    "script_note",
    "signature",
]

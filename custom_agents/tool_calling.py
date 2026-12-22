"""One-step ``call_tool(name, inputs)`` rewriting for the tool index.

Why: model APIs only accept calls to tools present in the model's tool list.
With ``agent.tool_presentation`` set to ``index`` or ``index_and_scripts``,
most held tools wait in a one-line prompt index rather than carrying full
definitions on every request. ``call_tool`` is one always-shown tool in those
modes: ``CallToolHook`` rewrites ``call_tool(name=F, inputs=...)`` into a
call to ``F`` (preserving ``toolUseId``, rewriting ``event.tool_use`` to a
fresh dict, and setting ``event.selected_tool``) before any other
``BeforeToolCallEvent`` hook runs.

Because ``CallToolHook`` runs first (``CALL_TOOL_HOOK_ORDER = -200.0``, before
Strands' ``HookOrder.SDK_FIRST`` at ``-100``):

- ``OnRequestToolHook`` sees ``selected_tool`` already set for offered catalog
  functions, so it does not load the function's full group into later model
  calls, and handles unknown typos with closest real names;
- ``RuntimeSteeringPlugin`` and ``PausedToolCalls`` see ``F`` and the original
  ``toolUseId`` across approval interrupts and resumes;
- ``AccessDecisionHook`` runs last and decides ``F`` (never ``call_tool``),
  binding one-time grants to ``call_operation_id`` (which matches the original
  ``toolUseId`` in the assistant message);
- ``ChangesFirstToolExecutor`` uses ``resolve_tool_use`` to schedule
  record-changing calls made through ``call_tool`` first;
- stream and history readers (activity phase callbacks, checkpoint-only
  passes, turn work notes, tool-result artifact naming, and tool-call limit
  tracking) use ``unwrap_tool_use`` so they observe ``F`` instead of
  ``call_tool``.

Both helpers live in the leaf module ``access_catalog.tool_use_unwrap``, which
also checks the shape of every target name: ``call_tool``'s ``name`` is free
text, so only a name that looks like a tool function name is ever logged,
shown to the person or stored in task notes.

Callable target rule: ``call_tool`` resolves catalog functions (in
``catalog.functions``), catalog dispatchers (when already in the registry),
single-function catalog tool group ids (for example ``fn:calculator`` ->
``calculator``), and an active turn-decision ``StructuredOutputTool`` in the
registry. A multi-function catalog group id returns that group's compact index
lines and signatures without running anything. Recursion into ``call_tool``
(and ``use_tools``), plugin tools (such as ``skills``), MCP tools, and inactive
turn-decision tools stay refused without renaming so neither access checks nor
structured-output failure counts are affected.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from functools import partial
from typing import Any

from strands.hooks import (
    AfterInvocationEvent,
    AfterToolCallEvent,
    BeforeToolCallEvent,
    HookProvider,
    HookRegistry,
)
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from custom_agents.runtime_guardrails import STRUCTURED_OUTPUT_TOOL_NAMES
from custom_agents.tool_loading import CALL_TOOL_PLUGIN_TOOLS, group_callable_functions, offered
from custom_agents.tool_presentation import index_enabled, scripts_enabled, withheld_functions
from ua_kernel.tool_presentation_names import CALL_TOOL_NAME
from custom_agents.tool_signatures import append_signature_hint_on_error
from access_catalog.tool_use_unwrap import (
    checked_target_name,
    clear_original_tool_uses,
    discard_original_tool_use,
    record_original_tool_use,
    resolve_tool_use,
)
from ua_kernel.provider_contract import tool_name

logger = logging.getLogger(__name__)

# Functions that cannot be called through call_tool (no recursion into call_tool or loading via use_tools).
CALL_TOOL_EXCLUDED_FUNCTIONS = frozenset({CALL_TOOL_NAME, "use_tools"})
# Tool-loading helpers forwarded directly when a model wraps them in call_tool.
CALL_TOOL_TOOL_LOADING_FORWARDED = frozenset({"describe_tools", "find_tools"})
# Strictly before Strands' HookOrder.SDK_FIRST (-100), OnRequestToolHook (-10), steering (0), and AccessDecisionHook (+inf).
CALL_TOOL_HOOK_ORDER = -200.0


# -- callable target resolution -------------------------------------------------------------


def _registry_lookup(registry: Any, name: str) -> Any | None:
    if registry is None:
        return None
    tool = registry.registry.get(name)
    if tool is not None:
        return tool
    return registry.dynamic_tools.get(name)


def _is_mcp_tool(catalog: Any, registry: Any, name: str) -> bool:
    """Whether ``name`` is an MCP server tool (catalog functions take precedence over MCP prefixes)."""

    # Matches access_catalog.catalog.ToolCatalog.resolve_function: catalog functions win over MCP prefixes.
    if name in catalog.functions:
        return False
    for prefix in getattr(catalog, "mcp_prefixes", ()) or ():
        if name.startswith(f"{prefix}_"):
            return True
    reg_tool = _registry_lookup(registry, name)
    if reg_tool is None:
        return False
    if getattr(reg_tool, "tool_type", None) == "mcp" or type(reg_tool).__name__ == "MCPAgentTool":
        return True
    try:
        from strands.tools.mcp.mcp_agent_tool import MCPAgentTool

        return isinstance(reg_tool, MCPAgentTool)
    except ImportError:  # pragma: no cover - strands MCP always installed in runtime
        return False


def _is_callable_target(catalog: Any, name: str) -> bool:
    """The target set ``call_tool`` may resolve: catalog provider functions and catalog dispatchers.

    Plugin-registered tools (``CALL_TOOL_PLUGIN_TOOLS``, such as ``skills``)
    stay outside this set so they are called directly rather than through
    ``call_tool``.
    """

    if name in catalog.function_dispatchers:
        return True
    binding = catalog.functions.get(name)
    return binding is not None and binding.tool_id not in CALL_TOOL_PLUGIN_TOOLS


def _catalog_function_tool(agent: Any, name: str) -> Any | None:
    """The Strands tool for a catalog function: trusted tools with auth on, definition tools with auth off."""

    from custom_agents.access_runtime import authorization_enabled

    if authorization_enabled(getattr(agent, "authorization_config", None)):
        from custom_agents._ports import TOOL_CATALOG_PORT

        return TOOL_CATALOG_PORT.require().trusted_tools().get(name)
    return next((item for item in getattr(agent, "tools", ()) or () if tool_name(item) == name), None)


def _resolve_indexed_mcp_tool(agent: Any, registry: Any, name: str) -> tuple[Any | None, bool]:
    """Resolve an indexed MCP server tool held by ``server_loader(agent)``."""

    from custom_agents.mcp_server_tools import server_loader

    servers = server_loader(agent)
    found = servers.lookup_tool(name) if servers is not None else None
    if found is None:
        return None, False
    _server_tool_id, tool = found
    if not offered(agent, [tool]):
        return None, False
    return tool, _registry_lookup(registry, name) is not None


def _resolve_target_tool(agent: Any, catalog: Any, registry: Any, name: str) -> tuple[Any | None, bool]:
    """Resolve a target in the callable target set: ``(selected_tool, was_in_registry)``.

    Resolves catalog functions, catalog dispatchers, and indexed MCP tools held
    by ``server_loader(agent)`` (active turn-decision ``StructuredOutputTool``
    calls are handled explicitly before this helper).
    """

    if name in catalog.function_dispatchers:
        reg_tool = _registry_lookup(registry, name)
        return reg_tool, reg_tool is not None
    if name in catalog.functions:
        if name in getattr(catalog, "not_offered", ()) or name in withheld_functions(agent, catalog):
            return None, False
        reg_tool = _registry_lookup(registry, name)
        if reg_tool is not None:
            return (reg_tool, True) if offered(agent, [reg_tool]) else (None, True)
        tool = _catalog_function_tool(agent, name)
        if tool is None or not offered(agent, [tool]):
            return None, False
        return tool, False
    return _resolve_indexed_mcp_tool(agent, registry, name)


def _is_active_structured_output_tool(registry: Any, target: str) -> StructuredOutputTool | None:
    reg_tool = _registry_lookup(registry, target)
    return reg_tool if isinstance(reg_tool, StructuredOutputTool) else None


class CallToolHook(HookProvider):
    """Rewrite ``call_tool(name, inputs)`` to the real function before any other tool hook runs."""

    name = "call_tool"

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        # Calls routed through call_tool whose definition was not in the registry:
        # toolUseId -> (target_name, selected_tool). Used to append the full
        # signature when the real tool runs and returns an error.
        self._unshown_calls: dict[str, tuple[str, Any]] = {}

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before_tool_call, order=CALL_TOOL_HOOK_ORDER)
        registry.add_callback(AfterToolCallEvent, self.after_tool_call)
        registry.add_callback(AfterInvocationEvent, self.after_invocation)

    async def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        if not isinstance(event.tool_use, Mapping) or event.tool_use.get("name") != CALL_TOOL_NAME:
            return
        tool_use_id = str(event.tool_use.get("toolUseId") or "")
        if event.selected_tool is None or tool_name(event.selected_tool) != CALL_TOOL_NAME:
            # call_tool is not this agent's tool now (a block, the operator's tool_blocklist or the
            # tool-list sync removed it): leave the call as it is, and Strands answers "Unknown tool".
            logger.info(
                "call_tool was called but is not in the agent's tool list. event=call_tool_not_offered agent_id=%s "
                "tool_use_id=%s",
                getattr(self.agent, "id", None),
                tool_use_id or None,
            )
            return
        target_hint = checked_target_name(event.tool_use)
        try:
            refusal = await self._call_tool_refusal(event)
            if refusal is not None:
                event.cancel_tool = refusal
                return
            self._rewrite(event, tool_use_id)
        except Exception:  # noqa: BLE001 - one broken call must return an error result, never fail the turn
            logger.exception(
                "call_tool could not resolve its target; refusing the call. "
                "event=call_tool_failed agent_id=%s target=%s tool_use_id=%s",
                getattr(self.agent, "id", None),
                target_hint or None,
                tool_use_id or None,
            )
            event.cancel_tool = (
                f"call_tool failed while preparing {target_hint or 'the requested tool'}. "
                "Try again or inspect the tool with describe_tools."
            )

    async def _call_tool_refusal(self, event: BeforeToolCallEvent) -> str | None:
        """The access hook's refusal of call_tool itself, or None when it may run.

        The rewrite hides call_tool from AccessDecisionHook, so call_tool is
        decided here first, through the same ``decide_call`` (a block on
        ``fn:tool_loading#call_tool`` or on all of ``fn:tool_loading`` stops
        it). Its one-time uses bind to the call's id with a ``#call_tool``
        suffix, so they never meet the target's own decision.
        """

        from custom_agents.access_runtime import call_operation_id, decide_call, refusal_text

        operation_id = call_operation_id(self.agent, event)
        arguments = event.tool_use.get("input")
        decision = await asyncio.to_thread(
            partial(decide_call, operation_id=f"{operation_id}#{CALL_TOOL_NAME}" if operation_id else None),
            self.agent,
            CALL_TOOL_NAME,
            arguments if isinstance(arguments, Mapping) else None,
        )
        if decision is None or decision.allowed:
            return None
        logger.info(
            "The access decision refused call_tool itself. event=call_tool_refused agent_id=%s tool_use_id=%s",
            getattr(self.agent, "id", None),
            event.tool_use.get("toolUseId"),
        )
        return refusal_text(decision)

    def _rewrite(self, event: BeforeToolCallEvent, tool_use_id: str) -> None:
        from custom_agents.access_runtime import runtime_access

        agent_id = getattr(self.agent, "id", None)
        if not index_enabled(self.agent):
            logger.info(
                "call_tool was called while the tool index is off. event=call_tool_disabled agent_id=%s tool_use_id=%s",
                agent_id,
                tool_use_id or None,
            )
            event.cancel_tool = "call_tool is only available when the tool index is enabled; call tools directly."
            return

        resolved = self._resolve_or_cancel(event, tool_use_id)
        if resolved is None:
            return

        catalog = runtime_access(self.agent).catalog
        registry = getattr(getattr(event, "agent", None), "tool_registry", None)
        target = resolved.name

        if self._forward_structured_output(event, registry, target, resolved.inputs, tool_use_id):
            return

        unwrapped_target = self._handle_group_target(event, catalog, target, tool_use_id)
        if unwrapped_target is None:
            return
        target = unwrapped_target

        if self._cancel_disallowed_target(event, catalog, registry, target, tool_use_id):
            return

        if target in CALL_TOOL_TOOL_LOADING_FORWARDED:
            logger.info(
                "call_tool forwarded a tool-loading helper directly. "
                "event=call_tool_tool_loading_forwarded agent_id=%s target=%s tool_use_id=%s",
                agent_id,
                target,
                tool_use_id or None,
            )

        selected_tool, was_in_registry = (
            _resolve_target_tool(self.agent, catalog, registry, target)
            if (_is_callable_target(catalog, target) or self._is_indexed_mcp_target(target))
            else (None, False)
        )
        if selected_tool is None and self._cancel_unresolved(event, catalog, registry, target, tool_use_id):
            return
        # Fresh dict so agent.messages keeps the original call_tool block intact for history and interrupt resumes.
        # Record the original block dict in invocation_state so call_operation_id can still locate this
        # call's exact block index in the assistant message even when two sibling calls share a toolUseId.
        original_tool_use = event.tool_use
        rewritten = {
            "toolUseId": event.tool_use.get("toolUseId"),
            "name": target,
            "input": resolved.inputs,
        }
        event.tool_use = rewritten
        record_original_tool_use(event.invocation_state, rewritten, original_tool_use)
        event.selected_tool = selected_tool
        if selected_tool is not None and not was_in_registry and tool_use_id:
            self._unshown_calls[tool_use_id] = (target, selected_tool)

    def _resolve_or_cancel(self, event: BeforeToolCallEvent, tool_use_id: str) -> Any | None:
        agent_id = getattr(self.agent, "id", None)
        resolved = resolve_tool_use(event.tool_use)
        if resolved.error:
            logger.info(
                "call_tool received invalid inputs. event=call_tool_invalid_input agent_id=%s target=%s tool_use_id=%s error=%s",
                agent_id,
                resolved.name or None,
                tool_use_id or None,
                resolved.error,
            )
            event.cancel_tool = resolved.error
            return None
        if resolved.inputs_parsed_from_json:
            logger.info(
                "call_tool parsed JSON string inputs into an object. "
                "event=call_tool_inputs_string_parsed agent_id=%s target=%s tool_use_id=%s",
                agent_id,
                resolved.name,
                tool_use_id or None,
            )
        return resolved

    def _forward_structured_output(
        self,
        event: BeforeToolCallEvent,
        registry: Any,
        target: str,
        inputs: dict[str, Any],
        tool_use_id: str,
    ) -> bool:
        """Forward ``call_tool(name=<active StructuredOutputTool>)`` to the real turn-decision tool.

        Strands ``StructuredOutputContext.extract_result(tool_uses)`` matches
        ``tool_use["name"] == expected_tool_name`` on the original ``tool_uses``
        dicts from the assistant message, so this branch mutates ``event.tool_use``
        in place (safe because a ``StructuredOutputTool`` never pauses on an
        interrupt and ends the loop on validation).
        """

        structured_tool = _is_active_structured_output_tool(registry, target)
        if structured_tool is None:
            return False
        if isinstance(event.tool_use, dict):
            event.tool_use["name"] = target
            event.tool_use["input"] = inputs
        else:
            event.tool_use = {
                "toolUseId": event.tool_use.get("toolUseId"),
                "name": target,
                "input": inputs,
            }
        event.selected_tool = structured_tool
        logger.info(
            "call_tool forwarded inputs to the active turn-decision tool. "
            "event=call_tool_structured_output_forwarded agent_id=%s target=%s tool_use_id=%s",
            getattr(self.agent, "id", None),
            target,
            tool_use_id or None,
        )
        return True

    def _is_indexed_mcp_target(self, target: str) -> bool:
        from custom_agents.mcp_server_tools import server_loader

        servers = server_loader(self.agent)
        return servers is not None and servers.lookup_tool(target) is not None

    def _handle_group_target(
        self,
        event: BeforeToolCallEvent,
        catalog: Any,
        target: str,
        tool_use_id: str,
    ) -> str | None:
        """Handle a catalog tool group id or MCP server id passed as ``name``: unwrap 1-tool groups, expand multi-tool groups.

        Returns the target name to execute (either unchanged ``target`` or the
        single function name of ``target``), or ``None`` when ``event.cancel_tool``
        was set and processing should stop.
        """

        if target not in catalog.tools:
            return target
        agent_id = getattr(self.agent, "id", None)
        if target.startswith("mcp:"):
            from custom_agents.mcp_server_tools import server_loader
            from custom_agents.tool_index import mcp_group_index_text

            servers = server_loader(self.agent)
            mcp_tools = servers.server_tools(target) if servers is not None else {}
            offered_mcp = {n: t for n, t in mcp_tools.items() if offered(self.agent, [t])}
            if len(offered_mcp) == 1:
                fn_name = next(iter(offered_mcp))
                logger.info(
                    "call_tool unwrapped a single-tool MCP server id. "
                    "event=call_tool_mcp_group_unwrapped agent_id=%s group=%s target=%s tool_use_id=%s",
                    agent_id,
                    target,
                    fn_name,
                    tool_use_id or None,
                )
                return fn_name
            if len(offered_mcp) > 1:
                lines = mcp_group_index_text(catalog, target, offered_mcp)
                logger.info(
                    "call_tool expanded an MCP server id into its index lines. "
                    "event=call_tool_mcp_group_expanded agent_id=%s group=%s functions=%d tool_use_id=%s",
                    agent_id,
                    target,
                    len(offered_mcp),
                    tool_use_id or None,
                )
                event.cancel_tool = (
                    f"{target} is an MCP server, not a tool function name. "
                    f"Call one of its tools with {CALL_TOOL_NAME}(name='<tool>', inputs={{...}}):\n{lines}"
                )
                return None
            from ua_kernel.ports.tool_catalog import MCP_LOADS_ON_ITS_OWN

            logger.info(
                "call_tool refused an unavailable MCP server group id. event=call_tool_mcp_refused agent_id=%s target=%s tool_use_id=%s",
                agent_id,
                target,
                tool_use_id or None,
            )
            event.cancel_tool = (
                f"{target} is an MCP server with no loaded tools available right now; check find_tools or mcp_connections. {MCP_LOADS_ON_ITS_OWN}"
            )
            return None
        if target in CALL_TOOL_PLUGIN_TOOLS:
            logger.info(
                "call_tool refused a plugin tool group id. event=call_tool_not_catalog_function "
                "agent_id=%s target=%s tool_use_id=%s",
                agent_id,
                target,
                tool_use_id or None,
            )
            event.cancel_tool = f"{target} is a plugin tool group; call its tool directly, not through call_tool."
            return None
        candidates = group_callable_functions(self.agent, catalog, target)
        if not candidates:
            logger.info(
                "call_tool received a group id with no callable functions. "
                "event=call_tool_group_no_functions agent_id=%s group=%s tool_use_id=%s",
                agent_id,
                target,
                tool_use_id or None,
            )
            event.cancel_tool = (
                f"{target} is a tool group with no callable functions available to you. "
                "Use find_tools to see available tools."
            )
            return None
        if len(candidates) == 1:
            fn_name = candidates[0]
            logger.info(
                "call_tool unwrapped a single-function tool group id. "
                "event=call_tool_group_unwrapped agent_id=%s group=%s target=%s tool_use_id=%s",
                agent_id,
                target,
                fn_name,
                tool_use_id or None,
            )
            return fn_name
        from custom_agents._ports import TOOL_CATALOG_PORT
        from custom_agents.access_runtime import authorization_enabled
        from custom_agents.strands_parts import current_parts
        from custom_agents.tool_index import group_index_text, held_functions

        lines = group_index_text(
            catalog,
            target,
            candidates,
            TOOL_CATALOG_PORT.require().trusted_tools(),
            scripts=scripts_enabled(self.agent),
        )
        access_note = ""
        parts = current_parts(self.agent)
        sync = getattr(parts, "sync", None) if parts is not None else None
        if authorization_enabled(getattr(self.agent, "authorization_config", None)) and getattr(sync, "held_functions", None) is not None:
            if not (set(candidates) & held_functions(self.agent, parts)):
                access_note = (
                    f"\nNote: you do not currently hold {target}; call request_access with "
                    f"tool_id={target!r}, the level the function needs (read, write or full), "
                    "and a plain reason if you need it."
                )
        logger.info(
            "call_tool expanded a multi-function tool group id into its index lines. "
            "event=call_tool_group_expanded agent_id=%s group=%s functions=%d tool_use_id=%s",
            agent_id,
            target,
            len(candidates),
            tool_use_id or None,
        )
        event.cancel_tool = (
            f"{target} is a tool group, not a function name. "
            f"Call one of its functions with {CALL_TOOL_NAME}(name='<function>', inputs={{...}}):\n{lines}{access_note}"
        )
        return None

    def _cancel_unresolved(self, event: BeforeToolCallEvent, catalog: Any, registry: Any, target: str, tool_use_id: str) -> bool:
        """Cancel a target that resolved to no tool, unless no tool can run under its name.

        After the hooks Strands looks a call with no selected tool up again by
        name, and AccessDecisionHook does not decide a call with no tool. So a
        renamed call is left without a tool only when its name is in neither
        the registry nor the catalog: then Strands answers "Unknown tool", and
        a turn action keeps the guardrails' explanation. A catalog function the
        agent is not offered gets Strands' own answer to a direct call; a
        near-miss name gets the closest real names.
        """

        from custom_agents.tool_loading import unknown_tool_refusal

        if _is_callable_target(catalog, target) or _registry_lookup(registry, target) is not None:
            refusal: str | None = f"Unknown tool: {target}"
        else:
            refusal = unknown_tool_refusal(self.agent, registry, target)
        if refusal is None:
            return False
        logger.info(
            "call_tool's target resolved to no tool; refusing it. event=call_tool_target_unresolved agent_id=%s "
            "target=%s tool_use_id=%s",
            getattr(self.agent, "id", None),
            target,
            tool_use_id or None,
        )
        event.cancel_tool = refusal
        return True

    def _cancel_disallowed_target(
        self,
        event: BeforeToolCallEvent,
        catalog: Any,
        registry: Any,
        target: str,
        tool_use_id: str,
    ) -> bool:
        agent_id = getattr(self.agent, "id", None)
        if target in CALL_TOOL_EXCLUDED_FUNCTIONS:
            logger.info(
                "call_tool refused an excluded target. event=call_tool_excluded_target agent_id=%s target=%s tool_use_id=%s",
                agent_id,
                target,
                tool_use_id or None,
            )
            event.cancel_tool = f"{target} cannot be called through call_tool; call {target} directly."
            return True

        if _is_mcp_tool(catalog, registry, target):
            if self._is_indexed_mcp_target(target):
                return False
            logger.info(
                "call_tool refused an MCP server tool. event=call_tool_mcp_refused agent_id=%s target=%s tool_use_id=%s",
                agent_id,
                target,
                tool_use_id or None,
            )
            from ua_kernel.ports.tool_catalog import MCP_LOADS_ON_ITS_OWN

            event.cancel_tool = (
                f"{target} is an MCP server tool and cannot be called through call_tool; call {target} directly. "
                f"{MCP_LOADS_ON_ITS_OWN}"
            )
            return True

        if not _is_callable_target(catalog, target):
            in_registry = _registry_lookup(registry, target) is not None
            if in_registry or target in STRUCTURED_OUTPUT_TOOL_NAMES:
                logger.info(
                    "call_tool refused a non-catalog tool. event=call_tool_not_catalog_function "
                    "agent_id=%s target=%s tool_use_id=%s",
                    agent_id,
                    target,
                    tool_use_id or None,
                )
                if in_registry:
                    event.cancel_tool = f"{target} is already in your tool list; call it directly, not through call_tool."
                else:
                    event.cancel_tool = (
                        f"{target} is your turn-decision tool, not a catalog function; "
                        "call it directly, not through call_tool."
                    )
                return True
        return False

    def after_tool_call(self, event: AfterToolCallEvent) -> None:
        discard_original_tool_use(event.invocation_state, event.tool_use)
        tool_use_id = str(event.tool_use.get("toolUseId") or "") if isinstance(event.tool_use, Mapping) else ""
        tracked = self._unshown_calls.pop(tool_use_id, None) if tool_use_id else None
        append_signature_hint_on_error(
            self.agent,
            event,
            tracked,
            tool_use_id=tool_use_id,
            log_event="call_tool_signature_hint_failed",
        )

    def after_invocation(self, event: AfterInvocationEvent) -> None:
        clear_original_tool_uses(getattr(event, "invocation_state", None))
        self._unshown_calls.clear()


__all__ = [
    "CALL_TOOL_EXCLUDED_FUNCTIONS",
    "CALL_TOOL_HOOK_ORDER",
    "CALL_TOOL_TOOL_LOADING_FORWARDED",
    "CallToolHook",
]

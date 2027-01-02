"""Build a Strands agent with its hooks and its own tool state (``custom_agents.strands_parts``).

Each running turn calls a Strands agent of its own: the agent's main one, or
one built for a turn that runs beside it (a parallel thread's lane,
``runtime_hosting.execution_lanes``). The hooks are built per Strands agent and
find their task from the turn's work record, never from agent-wide state.

Kept outside ``UniversalAgent``, whose size is capped
(``tests/test_runtime_architecture_boundaries.py``). ``agent_class`` is the
Strands ``Agent`` class the caller names, so tests that replace it on
``custom_agents.strands_agent`` still replace it here.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, Optional

from runtime_settings.runtime_paths import agent_layout
from custom_agents.context_cache_diagnostics import register_prompt_cache_middleware
from custom_agents.context_debug_dump import register_context_debug_model_observer
from custom_agents.person_model_runtime import PersonModelHook
from custom_agents.protocol1_reconnect_barrier import ReconnectControlBarrierPlugin
from custom_agents.repeated_call_guard import RepeatedCallGuardPlugin
from custom_agents.runtime_guardrails import RuntimeGuardrailsPlugin
from runtime_settings.repeated_call_guard_contract import DEFAULT_REPEATED_CALL_GUARD
from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor
from custom_agents.strands_parts import StrandsParts
from custom_agents.task_steering_runtime import RuntimeSteeringPlugin
from custom_agents.tool_loading import LoadedTools
from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader
from custom_agents.turn_provenance import TurnProvenanceHook
from custom_agents.verified_sender import ensure_agent_identity_and_topology_prompt
from custom_agents.worker_steering_hold import WorkerSteeringHoldPlugin


def build_strands_parts(agent: Any, *, agent_class: Any, loaded: Optional[LoadedTools] = None) -> StrandsParts:
    """A Strands agent with the agent's model, tools and hooks, and its own tool state (module docstring).

    ``loaded`` carries the groups loaded for the current task over to a
    rebuilt main agent.
    """

    model = agent.strands_runtime.strands_model or agent.configure_model()
    agent.strands_runtime.strands_model = model
    # Re-read the skill folders only when they changed. Re-reading clears the
    # shared plugin's skills of every Strands agent until its next model call,
    # including turns running now in other lanes, whose Objective work checks
    # then found its required skills missing (PR #57 review). A new Strands
    # agent loads the folders itself when the plugin starts with it.
    agent.refresh_skills_plugins()

    # Prepare the full system prompt with verified self-identity and generated topology contact_text.
    full_system_prompt = ensure_agent_identity_and_topology_prompt(agent, agent.system_prompt)
    guardrails = RuntimeGuardrailsPlugin(
        structured_output_failure_threshold=agent.structured_output_failure_threshold,
        max_tool_calls=agent.max_tool_calls_per_task,
        logger_=agent.logger,
    )
    repeated_call_guard = RepeatedCallGuardPlugin(
        agent=agent,
        mode=getattr(agent, "repeated_call_guard", DEFAULT_REPEATED_CALL_GUARD),
        logger_=agent.logger,
    )
    from custom_agents.access_runtime import AccessDecisionHook

    # Always installed: it decides every function tool call, and with
    # authorization off it allows every catalog tool (access_runtime).
    # It also withdraws access requests of tasks that end first.
    access_hook = AccessDecisionHook(agent)
    from custom_agents.tool_sync import install_tool_sync, startup_tools

    # With authorization on the model sees its role's standard tools at
    # first; the rest follow the grants valid for each task's person
    # (access Phase 7). In both modes installed MCP servers load before
    # model calls, not at startup (custom_agents.tool_sync).
    model_tools = startup_tools(agent, list(agent.tools))
    parts = StrandsParts(
        agent=None,
        loaded=loaded if loaded is not None else LoadedTools(),
        sync=None,
        generation=agent.strands_runtime.strands_generation,
    )
    tool_sync = install_tool_sync(agent, model_tools, parts)
    parts.sync = tool_sync
    from custom_agents.access_runtime import runtime_access
    from custom_agents.tool_calling import CallToolHook
    from custom_agents.tool_index import ToolIndexHook
    from custom_agents.tool_input_coercion import ToolInputCoercionHook
    from custom_agents.tool_loading import OnRequestToolHook, ToolLimitHook, group_target_resolver, loadable_tools_text
    from custom_agents.tool_presentation import index_enabled

    # The groups that load on request, listed by name and purpose, cost
    # far less than their definitions in every call (custom_agents.tool_loading).
    # With a tool index (agent.tool_presentation) the index lists every held
    # tool not shown in full instead, kept current before each model call
    # (custom_agents.tool_index).
    tool_index_hook = ToolIndexHook(agent, parts) if index_enabled(agent) else None
    if tool_index_hook is None:
        loadable_text = loadable_tools_text(agent, runtime_access(agent).catalog)
        if loadable_text:
            full_system_prompt = f"{full_system_prompt}\n\n{loadable_text}"
    inner_loop_context = (
        getattr(agent.strands_runtime.context_engine, "inner_loop_context", None)
        if agent.strands_runtime.context_engine is not None
        else getattr(agent, "inner_loop_context", None)
    )
    tool_result_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=agent.max_tool_result_tokens_per_call,
        inner_loop_context=inner_loop_context,
        model=model,
        artifact_root=agent_layout(agent).tool_results_dir,
        task_manager=agent.task_manager,
        team_id=agent.team_id,
        agent_id=agent.id,
        named_agent_type=agent.named_agent_type,
        artifact_repository=getattr(agent.stores, "artifact_repository", None),
        logger_=agent.logger,
    )
    conversation_manager = (
        agent.strands_runtime.context_engine.build_inner_loop_conversation_manager(
            tool_result_offloader.storage
        )
        if agent.strands_runtime.context_engine is not None
        else None
    )
    from custom_agents import model_failover_runtime

    agent_signature = inspect.signature(agent_class)
    retry_strategy_config = model_failover_runtime.retry_strategy_config(agent)
    agent_kwargs: Dict[str, Any] = {}
    if "sort_tools" in agent_signature.parameters:
        agent_kwargs["sort_tools"] = True
    if (
        retry_strategy_config is not None
        and "retry_strategy" in agent_signature.parameters
    ):
        from strands.event_loop._retry import ModelRetryStrategy

        agent_kwargs["retry_strategy"] = ModelRetryStrategy(
            **retry_strategy_config
        )

    # Strands executes AfterToolCallEvent callbacks in reverse registration order
    # (AfterToolCallEvent.should_reverse_callbacks is True). Registering
    # TurnProvenanceHook AFTER tool_result_offloader ensures provenance inspects
    # the raw tool result before the offloader replaces it with a manifest stub.
    agent_hooks = [
        tool_result_offloader,
        TurnProvenanceHook(agent),
        guardrails,
        repeated_call_guard,
        ReconnectControlBarrierPlugin(agent),
        WorkerSteeringHoldPlugin(agent),
        RuntimeSteeringPlugin(agent),
        access_hook,
        tool_sync,
        PersonModelHook(agent),
        ToolLimitHook(agent, parts),
        OnRequestToolHook(agent, parts),
        ToolInputCoercionHook(agent),
        CallToolHook(agent),
    ]
    if tool_index_hook is not None:
        agent_hooks.append(tool_index_hook)
    if "plugins" in agent_signature.parameters:
        agent_kwargs["plugins"] = list(agent.plugins or [])
    elif agent.plugins:
        agent_hooks.extend(agent.plugins)

    # Create Strands Agent. Record changes run first in each model
    # step, and a failed one skips the step's later calls
    # (custom_agents.sdk.strands.changes_first). Both the executor and
    # CallToolHook share the same agent-aware group-id resolver.
    resolve_group_name = group_target_resolver(agent)
    parts.agent = agent_class(
        system_prompt=full_system_prompt,
        tools=model_tools,
        model=model,
        conversation_manager=conversation_manager,
        callback_handler=None,
        hooks=agent_hooks,
        tool_executor=ChangesFirstToolExecutor(
            lambda fn, args: runtime_access(agent).catalog.record_kind(fn, args),
            resolve_name=resolve_group_name,
            pauses_task_of=lambda fn, args: runtime_access(agent).catalog.pauses_task(fn, args),
        ),
        **agent_kwargs,
    )
    register_prompt_cache_middleware(
        parts.agent,
        agent=agent,
        logger_=agent.logger,
        required=callable(getattr(parts.agent, "add_middleware", None)),
    )
    if agent.strands_runtime.context_debug_dump_plugin is not None:
        register_context_debug_model_observer(
            parts.agent,
            agent.strands_runtime.context_debug_dump_plugin,
            logger=agent.logger,
        )
    return parts

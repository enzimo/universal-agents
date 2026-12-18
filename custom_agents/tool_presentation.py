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

from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT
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
    refusal = SANDBOX_WORKSPACE_IO_PORT.require().tool_script_sandbox_refusal()
    if refusal is not None:
        _log_scripts_unavailable_once(refusal)
        return False
    return True


TOOL_SCRIPTS_TOOL_ID = "fn:tool_scripts"
CALL_TOOL_NAME = "call_tool"
DESCRIBE_TOOLS_NAME = "describe_tools"
NOTIFY_USER_NAME = "notify_user"
# Index-setup helpers kept available whenever a non-empty operator allowlist is used with the tool index,
# and withheld in full_definitions where every shown tool already carries its full schema.
INDEX_MECHANISM_TOOLS = frozenset({CALL_TOOL_NAME, DESCRIBE_TOOLS_NAME})

def _lookup_thread_record(agent: Any, effective_tid: str) -> Any:
    """Resolve the active task's ``TaskThreadRecord`` via bridge ``_thread_record_store()`` or runtime store."""

    agent_id = getattr(agent, "id", None)
    bridge = agent.protocol1.work_bridge
    thread_store = None
    if bridge is not None:
        getter = getattr(bridge, "_thread_record_store", None)
        if callable(getter):
            try:
                thread_store = getter()
            except Exception as exc:
                logger.warning(
                    "Bridge _thread_record_store() failed during notify_user topology check. "
                    "event=tool_presentation_thread_store_failed agent_id=%s task_id=%s error=%s",
                    agent_id,
                    effective_tid,
                    exc,
                )
        if thread_store is None:
            thread_store = getattr(bridge, "thread_store", None)
    if thread_store is not None and callable(getattr(thread_store, "get", None)):
        try:
            record = thread_store.get(effective_tid)
            if record is not None:
                return record
        except Exception as exc:
            logger.warning(
                "ThreadRecordStore.get failed during notify_user topology check. "
                "event=tool_presentation_thread_record_failed agent_id=%s task_id=%s error=%s",
                agent_id,
                effective_tid,
                exc,
            )

    tm = getattr(agent, "task_manager", None)
    runtime_store = getattr(tm, "runtime_state_store", None) if tm is not None else None
    team_id = getattr(agent, "team_id", None)
    if (
        runtime_store is not None
        and callable(getattr(runtime_store, "get_task_thread_record", None))
        and isinstance(team_id, str)
        and team_id.strip()
        and isinstance(agent_id, str)
        and agent_id.strip()
    ):
        try:
            return runtime_store.get_task_thread_record(
                team_id=team_id.strip(),
                owner_agent_id=agent_id.strip(),
                task_id=effective_tid,
            )
        except Exception as exc:
            logger.warning(
                "RuntimeStateStore.get_task_thread_record failed during notify_user topology check. "
                "event=tool_presentation_runtime_record_failed agent_id=%s task_id=%s error=%s",
                agent_id,
                effective_tid,
                exc,
            )
    return None


def _resolve_active_task_topology(
    agent: Any,
    *,
    task_id: str | None = None,
    origin: str | None = None,
    topology: str | None = None,
    parent_task_id: str | None = None,
) -> tuple[str | None, str | None, str]:
    """Resolve ``(origin, parent_task_id, topology)`` for ``agent``'s active task from its thread record (C11, C17)."""

    from custom_agents.protocol1_routing import resolve_local_execution_task_id
    from custom_agents.thread_records import DEFAULT_THREAD_TOPOLOGY, effective_step2_topology
    from custom_agents._ports import TURN_CONTEXT_PORT

    resolved_origin = str(origin or "").strip().lower() or None
    resolved_parent = str(parent_task_id or "").strip() or None
    resolved_topology = str(topology or "").strip() or None
    if resolved_origin is not None:
        return (
            resolved_origin,
            resolved_parent,
            effective_step2_topology(resolved_topology or DEFAULT_THREAD_TOPOLOGY),
        )

    active_tid, _active_meta = TURN_CONTEXT_PORT.require().active_task_context(agent)
    effective_tid = str(task_id or active_tid or "").strip() or None
    tm = getattr(agent, "task_manager", None)
    task_info_lookup = getattr(tm, "get_task_info", None) if tm is not None else None
    if effective_tid and callable(task_info_lookup):
        effective_tid = resolve_local_execution_task_id(effective_tid, task_info_lookup=task_info_lookup)

    if not effective_tid:
        return (
            None,
            resolved_parent,
            effective_step2_topology(resolved_topology or DEFAULT_THREAD_TOPOLOGY),
        )

    thread_record = _lookup_thread_record(agent, effective_tid)
    if thread_record is not None:
        resolved_origin = str(getattr(thread_record, "origin", "") or "").strip().lower() or None
        if resolved_parent is None:
            raw_parent = getattr(thread_record, "parent_task_id", None)
            resolved_parent = str(raw_parent).strip() if isinstance(raw_parent, str) and raw_parent.strip() else None
        if resolved_topology is None:
            raw_topo = getattr(thread_record, "topology", None)
            resolved_topology = str(raw_topo).strip() if isinstance(raw_topo, str) and raw_topo.strip() else None
        return (
            resolved_origin,
            resolved_parent,
            effective_step2_topology(resolved_topology or DEFAULT_THREAD_TOPOLOGY),
        )

    # No thread record found for an active non-lead task: log clearly and inspect only parent_task_id
    # (never re-classifying schedule_run/system_work from chat/delivery_mode heuristics, C17).
    if callable(task_info_lookup):
        try:
            task_info = task_info_lookup(effective_tid)
        except Exception as exc:
            logger.warning(
                "task_manager.get_task_info failed during notify_user topology check. "
                "event=tool_presentation_task_info_failed agent_id=%s task_id=%s error=%s",
                getattr(agent, "id", None),
                effective_tid,
                exc,
            )
            task_info = None
        if task_info is not None and resolved_parent is None:
            raw_parent = getattr(getattr(task_info, "task", None), "parent_task_id", None)
            resolved_parent = str(raw_parent).strip() if isinstance(raw_parent, str) and raw_parent.strip() else None
    if resolved_parent is not None:
        resolved_origin = "delegation"
    else:
        logger.warning(
            "No TaskThreadRecord found while checking notify_user withholding for non-lead task. "
            "event=tool_presentation_thread_record_missing agent_id=%s task_id=%s",
            getattr(agent, "id", None),
            effective_tid,
        )
    return (
        resolved_origin,
        resolved_parent,
        effective_step2_topology(resolved_topology or DEFAULT_THREAD_TOPOLOGY),
    )


def topology_withheld_functions(
    agent: Any,
    *,
    task_id: str | None = None,
    origin: str | None = None,
    topology: str | None = None,
    parent_task_id: str | None = None,
) -> frozenset[str]:
    """Single task-aware predicate returning catalog functions withheld by team topology (11A.3, C11).

    In delegated worker turns (``origin == 'delegation'`` or a non-lead subtask when not top-level
    ``schedule_run`` / ``system_work``), ``notify_user`` is withheld whenever the active topology
    disallows the ``worker -> person`` edge (such as ``hub_and_spoke``). Leads and top-level
    ``schedule_run`` / ``system_work`` turns retain ``notify_user``.
    """

    if bool(getattr(agent, "is_team_lead", False)):
        return frozenset()
    resolved_origin, resolved_parent, resolved_topology = _resolve_active_task_topology(
        agent,
        task_id=task_id,
        origin=origin,
        topology=topology,
        parent_task_id=parent_task_id,
    )
    from custom_agents.protocol1_routing import is_top_level_scheduled_or_system_work
    from custom_messages.wire.topology import PERSON, edge_allowed

    if is_top_level_scheduled_or_system_work(resolved_origin, resolved_parent):
        return frozenset()
    is_delegated = resolved_origin == "delegation" or resolved_parent is not None
    if is_delegated and not edge_allowed("person.notify", resolved_topology, "worker", PERSON, given_by_person=False):
        return frozenset({NOTIFY_USER_NAME})
    return frozenset()


def withheld_functions(
    agent: Any,
    catalog: Any,
    *,
    task_id: str | None = None,
    origin: str | None = None,
    topology: str | None = None,
    parent_task_id: str | None = None,
) -> frozenset[str]:
    """Functions never shown to this agent for its tool presentation setting and active task topology.

    - ``call_tool`` and ``describe_tools`` are shown only when the tool index is
      on (``index`` or ``index_and_scripts``); ``full_definitions`` withholds
      both because every shown tool already carries its full schema.
    - ``fn:tool_scripts`` functions (``run_tool_script``) are shown only when
      tool scripts are on and available on this host (``scripts_enabled``).
    - ``notify_user`` is withheld from delegated worker turns under topologies
      disallowing ``worker -> person`` (11A.3, C11), and retained for leads and
      direct ``schedule_run`` / ``system_work`` turns.

    Every agent holds ``fn:tool_loading``, ``fn:tool_scripts``, and ``fn:user_notifications``
    by its role, so the setting, sandbox availability, and active task topology — not a
    grant — decide whether the model sees them; ``CallToolHook``, ``OnRequestToolHook``,
    ``run_tool_script``, and Layer 2/3 topology guards also enforce refusal.
    """

    withheld: set[str] = set()
    if not index_enabled(agent):
        withheld.update(INDEX_MECHANISM_TOOLS)
    if not scripts_enabled(agent):
        withheld.update(
            name for name, binding in catalog.functions.items() if binding.tool_id == TOOL_SCRIPTS_TOOL_ID
        )
    withheld.update(
        topology_withheld_functions(
            agent,
            task_id=task_id,
            origin=origin,
            topology=topology,
            parent_task_id=parent_task_id,
        )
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
    "NOTIFY_USER_NAME",
    "index_enabled",
    "on_request_groups",
    "presentation",
    "scripts_enabled",
    "topology_withheld_functions",
    "withheld_functions",
]

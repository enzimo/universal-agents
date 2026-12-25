"""Cross-layer turn-context, tool-call scope, and workspace-scope ports (P01a/b, P02a).

The process-local ``ContextVar`` storage (``_agent_ctx``, ``_task_work``,
``_active_tool_calls``, ``_IN_TOOL_SCRIPT``, ``_SCRIPT_PARENT_TOOL_USE_ID``,
``_SCRIPT_PARENT_TOOL_USE``) remains inside ``custom_tools/runtime_context.py``
and ``custom_tools/tool_script_context.py`` (A4). Only the pure data records
(``TaskWork``, ``ActiveToolCall``) and narrow ``typing.Protocol`` interfaces live
here in ``ua_kernel`` so ``custom_agents`` never imports ``custom_tools``.
"""

from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ua_kernel.instance_layout import InstanceLayout, WorkspaceScope
from ua_kernel.ports.tool_stop import ToolStopHandle


class StrandsPartsHandle(Protocol):
    """Minimal structural view of a turn's ``StrandsParts`` holder (C36, C58)."""

    agent: Any
    loaded: Any
    sync: Any
    generation: int
    replace_before_next_turn: bool


@dataclass
class TaskWork:
    """One task's handling by this agent: its model turn and the saving of its result.

    The runner creates it (``task_work``); the model turn fills in the rest
    when it starts (``custom_agents.turn_registry.start_turn``), and the
    runner reads them back afterwards, such as the turn's Strands messages.

    - ``turn_owner``: the asyncio task running the model call; a stop cancels it.
    - ``tool_stop``: the turn's stop for its tool commands (``custom_tools.tool_stop``).
    - ``strands``: the Strands agent the turn calls, with its own tool state
      (``custom_agents.strands_parts.StrandsParts``).
    - ``person_model``: the person's own model while the turn uses it
      (``custom_agents.person_model_runtime``).
    - ``context_assembly``: the turn's latest prompt assembly, for
      ``get_context_status``.
    - ``handling_finished``: the runner left its scope. Inherited timer
      callbacks may keep the record, but its SDK agent can have been reused
      by another task, so its transcript is no longer safe to archive.
    - ``request_task_id``: the person's request the turn runs for, decided once
      when it starts (``custom_agents.working_requests``), for the agent's record.
    """

    task_id: str | None
    turn_owner: asyncio.Task[Any] | None = None
    tool_stop: ToolStopHandle | None = None
    strands: StrandsPartsHandle | None = None
    person_model: Any = None
    context_assembly: Any = None
    handling_finished: bool = False
    request_task_id: str | None = None
    peer_answer_turn: bool = False


@dataclass(frozen=True)
class ActiveToolCall:
    """Per-call identity and operation id propagated from the access hook into the tool.

    Carries no authorization authority: in-tool enforcement points still evaluate
    ``AccessService`` / Cedar fresh on every check, passing ``operation_id`` so
    one-time grants already taken by this call's pre-tool hook are kept without
    spending a second use, and ``hook_consumed_grant_ids`` so unplanned
    post-spend refusals or extra consumptions are logged. Calls the hook does
    not decide (such as ``decided_elsewhere`` tools inside a ``run_tool_script``
    call) push a frame with ``operation_id=None`` so in-tool checks never
    inherit an outer call's id.
    """

    task_id: str | None
    identity_key: tuple[Any, ...] | None
    operation_id: str | None
    call_key: str
    function_name: str = ""
    hook_consumed_grant_ids: frozenset[str] = frozenset()


class TurnContextPort(Protocol):
    """Process-local agent and task-work context owned by ``custom_tools.runtime_context`` (P01a, DP7a)."""

    def get_agent_ref(self) -> Any: ...

    def set_agent_ref(self, agent: Any) -> None: ...

    def task_work(self, task_id: str | None) -> AbstractContextManager[TaskWork]: ...

    def current_task_work(self) -> TaskWork | None: ...

    def bound_task_id(self) -> str | None: ...

    def active_task_context(self, agent: Any) -> tuple[str | None, Any]: ...

    def active_signed_task_context(self, agent: Any) -> dict[str, Any] | None: ...

    def active_schedule_run(self, agent: Any) -> dict[str, Any] | None: ...

    def active_task_identity(self, agent: Any) -> dict[str, Any]: ...


class ToolCallScopePort(Protocol):
    """Active tool-call, tool-script, and trusted broker context owned by ``custom_tools`` (P02a, DP7a)."""

    def begin_active_tool_call(
        self,
        call: ActiveToolCall,
        *,
        nested: bool = False,
    ) -> ActiveToolCall: ...

    def end_active_tool_call(self, call_key: str | None = None) -> None: ...

    def drop_active_tool_calls(self) -> None: ...

    def active_tool_call(self) -> ActiveToolCall | None: ...

    def in_tool_script(self) -> bool: ...

    def script_parent_tool_use_id(self) -> str: ...

    def script_parent_tool_use(self) -> Any: ...

    def tool_script_call(
        self,
        parent_tool_use_id: str = "",
        *,
        parent_tool_use: Any = None,
    ) -> AbstractContextManager[None]: ...

    def trusted_broker_context(self, *, allow_system_work: bool = False) -> dict[str, Any] | None: ...

    def tool_script_runner_path(self) -> Path: ...


class WorkspaceScopePort(Protocol):
    """Task-scoped instance layout and workspace folder resolver owned by ``custom_tools.workspace_scope`` (P01b, DP7s)."""

    def current_instance_layout(self, agent: Any = None) -> InstanceLayout | None: ...

    def current_workspace_scope(self, agent: Any = None) -> WorkspaceScope: ...


__all__ = [
    "ActiveToolCall",
    "StrandsPartsHandle",
    "TaskWork",
    "ToolCallScopePort",
    "TurnContextPort",
    "WorkspaceScopePort",
]

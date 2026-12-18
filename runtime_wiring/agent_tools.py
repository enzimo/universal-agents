"""DPc lazy-delegating singleton adapters wiring ``custom_tools`` ports for ``custom_agents`` (CP3a)."""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from custom_agents._ports import (
    TOOL_CALL_SCOPE_PORT,
    TURN_CONTEXT_PORT,
    WORKSPACE_SCOPE_PORT,
)
from ua_kernel.instance_layout import InstanceLayout, WorkspaceScope
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.turn_context import ActiveToolCall, TaskWork


class _TurnContextAdapter:
    """Lazy-delegating DPc adapter for P01a ``TurnContextPort`` (DP7a ``custom_tools.runtime_context``)."""

    def get_agent_ref(self) -> Any:
        from custom_tools import runtime_context

        return runtime_context.get_agent_ref()

    def set_agent_ref(self, agent: Any) -> None:
        from custom_tools import runtime_context

        runtime_context.set_agent_ref(agent)

    def task_work(self, task_id: str | None) -> AbstractContextManager[TaskWork]:
        from custom_tools import runtime_context

        return runtime_context.task_work(task_id)

    def current_task_work(self) -> TaskWork | None:
        from custom_tools import runtime_context

        return runtime_context.current_task_work()

    def bound_task_id(self) -> str | None:
        from custom_tools import runtime_context

        return runtime_context.bound_task_id()

    def active_task_context(self, agent: Any) -> tuple[str | None, Any]:
        from custom_tools import runtime_context

        return runtime_context.active_task_context(agent)

    def active_signed_task_context(self, agent: Any) -> dict[str, Any] | None:
        from custom_tools import runtime_context

        return runtime_context.active_signed_task_context(agent)

    def active_schedule_run(self, agent: Any) -> dict[str, Any] | None:
        from custom_tools import runtime_context

        return runtime_context.active_schedule_run(agent)

    def active_task_identity(self, agent: Any) -> dict[str, Any]:
        from custom_tools import runtime_context

        return runtime_context.active_task_identity(agent)


class _ToolCallScopeAdapter:
    """Lazy-delegating DPc adapter for P02a ``ToolCallScopePort`` (DP7a ``custom_tools``)."""

    def begin_active_tool_call(
        self,
        call: ActiveToolCall,
        *,
        nested: bool = False,
    ) -> ActiveToolCall:
        from custom_tools import runtime_context

        return runtime_context.begin_active_tool_call(call, nested=nested)

    def end_active_tool_call(self, call_key: str | None = None) -> None:
        from custom_tools import runtime_context

        runtime_context.end_active_tool_call(call_key)

    def drop_active_tool_calls(self) -> None:
        from custom_tools import runtime_context

        runtime_context.drop_active_tool_calls()

    def active_tool_call(self) -> ActiveToolCall | None:
        from custom_tools import runtime_context

        return runtime_context.active_tool_call()

    def in_tool_script(self) -> bool:
        from custom_tools import tool_script_context

        return tool_script_context.in_tool_script()

    def script_parent_tool_use_id(self) -> str:
        from custom_tools import tool_script_context

        return tool_script_context.script_parent_tool_use_id()

    def script_parent_tool_use(self) -> Any:
        from custom_tools import tool_script_context

        return tool_script_context.script_parent_tool_use()

    def tool_script_call(
        self,
        parent_tool_use_id: str = "",
        *,
        parent_tool_use: Any = None,
    ) -> AbstractContextManager[None]:
        from custom_tools import tool_script_context

        return tool_script_context.tool_script_call(
            parent_tool_use_id,
            parent_tool_use=parent_tool_use,
        )

    def trusted_broker_context(self, *, allow_system_work: bool = False) -> dict[str, Any] | None:
        from custom_tools import secure_cli_tool

        return secure_cli_tool.trusted_broker_context(allow_system_work=allow_system_work)

    def tool_script_runner_path(self) -> Path:
        from custom_tools import tool_script_runner

        return Path(tool_script_runner.__file__)


class _WorkspaceScopeAdapter:
    """Lazy-delegating DPc adapter for P01b ``WorkspaceScopePort`` (DP7s ``custom_tools.workspace_scope``)."""

    def current_instance_layout(self, agent: Any = None) -> InstanceLayout | None:
        from custom_tools import workspace_scope

        return workspace_scope.current_instance_layout(agent)

    def current_workspace_scope(self, agent: Any = None) -> WorkspaceScope:
        from custom_tools import workspace_scope

        return workspace_scope.current_workspace_scope(agent)


_TURN_CONTEXT_ADAPTER = _TurnContextAdapter()
_TOOL_CALL_SCOPE_ADAPTER = _ToolCallScopeAdapter()
_WORKSPACE_SCOPE_ADAPTER = _WorkspaceScopeAdapter()

AGENT_TOOLS_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    TURN_CONTEXT_PORT,
    TOOL_CALL_SCOPE_PORT,
    WORKSPACE_SCOPE_PORT,
)


def wire_agent_tools_ports() -> None:
    """Bind all ``custom_agents`` -> ``custom_tools`` turn-context and scope ports."""
    TURN_CONTEXT_PORT.bind(_TURN_CONTEXT_ADAPTER)
    TOOL_CALL_SCOPE_PORT.bind(_TOOL_CALL_SCOPE_ADAPTER)
    WORKSPACE_SCOPE_PORT.bind(_WORKSPACE_SCOPE_ADAPTER)


__all__ = [
    "AGENT_TOOLS_PORT_SLOTS",
    "wire_agent_tools_ports",
]

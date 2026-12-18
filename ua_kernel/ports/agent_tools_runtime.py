"""Cohesive cross-layer port Protocols for DP5/DP7a agent-tool runtime services (CP6c)."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, Optional, Protocol

from ua_kernel.mcp_contracts import LoadFailure


class DefaultToolsCatalogPort(Protocol):
    """Port implemented by ``access_catalog.default_tools`` (DP5) for built-in default tool catalog reads."""

    def builtin_tool_catalog(self) -> Any: ...

    def default_tool_ids(self, agent_type: str, default_tools: Iterable[str], catalog: Any) -> set[str]: ...

    def default_tool_labels(self, default_tools: Iterable[str]) -> list[str]: ...


class ExecutionLanesRuntimePort(Protocol):
    """Port implemented by ``custom_agents.execution_lanes_runtime`` (DP7a) for lane resolution and Strands parts."""

    async def lane_of(self, agent: Any, task_id: Optional[str]) -> str: ...

    def strands_parts_for_lane(self, agent: Any, lane: Optional[str]) -> Any: ...


class ToolSetupRunPort(Protocol):
    """Port implemented by ``custom_agents.tool_setup_run_runtime`` (DP7a) for tool setup run lifecycle."""

    async def on_access_decided(self, agent: Any, request: Any, *, wake: bool = True) -> bool: ...

    async def resume_ended_setup_runs(
        self,
        agent: Any,
        *,
        now: float | None = None,
        at_start: bool = False,
    ) -> int: ...

    async def resume_without_paused_turn(
        self,
        agent: Any,
        task_id: str,
        steering: Any,
        *,
        why: str,
    ) -> bool: ...

    async def stage_run(
        self,
        agent: Any,
        *,
        task_id: str,
        interrupt_id: str,
        reason: dict[str, Any],
        msg_meta: Any,
    ) -> str: ...

    async def start_run(self, agent: Any, *, task_id: str, run_id: str) -> None: ...


class SkillCatalogRuntimePort(Protocol):
    """Port implemented by ``custom_agents.skill_catalog_runtime`` (DP7a) for managed skill catalog refreshes."""

    async def apply_managed_skill_catalog_change(self, agent: Any, notification: Any) -> bool: ...

    async def repair_agent_skill_catalog(self, agent: Any, *, reason: str) -> bool: ...

    async def publish_managed_skill_catalog_notification(
        self,
        agent: Any,
        result: Mapping[str, Any],
        *,
        operation: Literal["install", "uninstall"],
    ) -> Any: ...

    async def refresh_agent_skill_catalog(
        self,
        agent: Any,
        *,
        force: bool,
        reason: str,
    ) -> Any: ...


class WorkspaceArtifactStorageHandle(Protocol):
    """Narrow handle over ``custom_agents.tool_result_offloader.TaskAwareWorkspaceStorage``."""

    def identity_for(self, agent: Any) -> dict[str, Any]: ...

    def write_artifact(
        self,
        *,
        result: Any,
        identity: dict[str, Any],
        tool_name: str,
        tool_use_id: str,
        reason: str,
        details: dict[str, Any],
    ) -> dict[str, Any]: ...


class FilteredToolResultContextPort(Protocol):
    """Port implemented by ``custom_agents.filtered_tool_result_context`` (DP7a) for inner-loop context filtering."""

    def merge_inner_loop_context_config(self, config: Optional[dict[str, Any]]) -> dict[str, Any]: ...

    def create_filtered_tool_result_manager(
        self,
        *,
        config: Optional[dict[str, Any]] = None,
        storage: WorkspaceArtifactStorageHandle,
        logger_: Optional[logging.Logger] = None,
        model: Any = None,
    ) -> Any: ...


class SentFilesPort(Protocol):
    """Port implemented by ``custom_agents.sent_files_runtime`` (DP7a) for task-attachment persistence."""

    async def keep_sent_files(
        self,
        agent: Any,
        task_info: Any,
        attachments: Sequence[Any],
        decision: Any,
        *,
        message_id: str,
        message_type: str,
        subject: str,
    ) -> Optional[list[Any]]: ...

    async def keep_escalation_result_files(self, agent: Any, subtask_info: Any, result: Any) -> None: ...


class ServerFailureProtocol(Protocol):
    """Read-only view of one failed MCP server entry (``custom_agents.mcp_server_tools.ServerFailure``)."""

    @property
    def kind(self) -> LoadFailure: ...

    @property
    def first_failed_at(self) -> datetime: ...

    @property
    def error(self) -> str: ...

    def describe(self) -> str: ...


class McpServerLoaderHandle(Protocol):
    """Minimal handle over ``custom_agents.mcp_server_tools.MCPServerTools``."""

    def failures(self) -> Mapping[str, ServerFailureProtocol]: ...


class McpServerLoaderPort(Protocol):
    """Port implemented by ``custom_agents.mcp_server_tools`` (DP7a) to inspect failed MCP server loads."""

    def server_loader(self, agent: Any) -> McpServerLoaderHandle | None: ...


class ManagedExecutionControlHandle(Protocol):
    """Narrow handle over ``custom_agents.execution_control_service.ExecutionControlService`` for managed services."""

    config: Any
    actor: Any
    owner: Any
    profiles: Any
    repository: Any

    @property
    def authorization_enabled(self) -> bool: ...

    def holder(self) -> Any: ...

    def owned_revision(self, revision_id: str) -> Any: ...

    def owned_service(self, service_id: str) -> Any: ...


class SSHExecutionControlHandle(Protocol):
    """Narrow handle over ``custom_agents.execution_control_service.ExecutionControlService`` for SSH changes."""

    config: Any
    actor: Any
    owner: Any
    repository: Any

    @property
    def authorization_enabled(self) -> bool: ...

    def holder(self) -> Any: ...

    def owned_session(self, session_id: str) -> Any: ...

    def ssh_interaction(self, session_id: str) -> Any: ...

    def usable_ssh_target(self, target_id: str) -> Any: ...


class ExecutionControlServiceFactoryPort(Protocol):
    """Port implemented by ``custom_agents.execution_control_service`` (DP7a) for execution change services."""

    def create_managed_execution_control(
        self,
        agent: Any,
        *,
        config: Any = None,
    ) -> ManagedExecutionControlHandle: ...

    def create_ssh_execution_control(
        self,
        agent: Any,
        *,
        config: Any = None,
    ) -> SSHExecutionControlHandle: ...


__all__ = [
    "DefaultToolsCatalogPort",
    "ExecutionControlServiceFactoryPort",
    "ExecutionLanesRuntimePort",
    "FilteredToolResultContextPort",
    "ManagedExecutionControlHandle",
    "McpServerLoaderHandle",
    "McpServerLoaderPort",
    "SSHExecutionControlHandle",
    "SentFilesPort",
    "ServerFailureProtocol",
    "SkillCatalogRuntimePort",
    "ToolSetupRunPort",
    "WorkspaceArtifactStorageHandle",
]

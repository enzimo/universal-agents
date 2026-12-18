"""DPc lazy-delegating singleton adapters for DP5/DP7a agent-tool runtime ports (CP6c)."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Optional

from custom_agents._ports import (
    DEFAULT_TOOLS_CATALOG_PORT,
    EXECUTION_CONTROL_SERVICE_FACTORY_PORT,
    EXECUTION_LANES_RUNTIME_PORT,
    FILTERED_TOOL_RESULT_CONTEXT_PORT,
    MCP_SERVER_LOADER_PORT,
    SENT_FILES_PORT,
    SKILL_CATALOG_RUNTIME_PORT,
    SKILL_REPOSITORY_PORT,
    TOOL_SETUP_RUN_PORT,
)
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.agent_tools_runtime import (
    ManagedExecutionControlHandle,
    McpServerLoaderHandle,
    SSHExecutionControlHandle,
    WorkspaceArtifactStorageHandle,
)
from ua_kernel.ports.skill_repository import (
    SkillCandidate,
    SkillScanResult,
    SkillTreeManifest,
)


class _DefaultToolsCatalogAdapter:
    """Lazy-delegating DPc adapter for ``DefaultToolsCatalogPort`` (DP5 ``access_catalog.default_tools``)."""

    def builtin_tool_catalog(self) -> Any:
        from access_catalog.default_tools import builtin_tool_catalog

        return builtin_tool_catalog()

    def default_tool_ids(self, agent_type: str, default_tools: Iterable[str], catalog: Any) -> set[str]:
        from access_catalog.default_tools import default_tool_ids

        return default_tool_ids(agent_type, default_tools, catalog)

    def default_tool_labels(self, default_tools: Iterable[str]) -> list[str]:
        from access_catalog.default_tools import default_tool_labels

        return default_tool_labels(default_tools)


class _SkillRepositoryAdapter:
    """Lazy-delegating DPc adapter for ``SkillRepositoryPort`` (DP7a ``custom_agents.skill_repository``)."""

    def verify_sha256(self, value: str, *, field_name: str) -> str:
        from custom_agents.skill_repository import verify_sha256

        return verify_sha256(value, field_name=field_name)

    def build_skill_tree_manifest(
        self,
        skill_root: Path,
        *,
        max_files: int | None = None,
        max_total_bytes: int | None = None,
        max_single_file_bytes: int | None = None,
    ) -> SkillTreeManifest:
        from custom_agents.skill_repository import build_skill_tree_manifest

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("max_files", max_files),
                ("max_total_bytes", max_total_bytes),
                ("max_single_file_bytes", max_single_file_bytes),
            )
            if v is not None
        }
        return build_skill_tree_manifest(skill_root, **optional_kwargs)

    def clone_public_github_repository(
        self,
        repository_url: str,
        destination: Path,
        *,
        timeout_seconds: int | None = None,
        max_repository_bytes: int | None = None,
    ) -> str:
        from custom_agents.skill_repository import clone_public_github_repository

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("timeout_seconds", timeout_seconds),
                ("max_repository_bytes", max_repository_bytes),
            )
            if v is not None
        }
        return clone_public_github_repository(repository_url, destination, **optional_kwargs)

    def discover_skill_candidates(self, checkout: Path) -> tuple[SkillCandidate, ...]:
        from custom_agents.skill_repository import discover_skill_candidates

        return discover_skill_candidates(checkout)

    def select_skill_candidate(
        self,
        candidates: Sequence[SkillCandidate],
        *,
        skill_name: str = "",
        skill_path: str = "",
    ) -> SkillCandidate:
        from custom_agents.skill_repository import select_skill_candidate

        return select_skill_candidate(candidates, skill_name=skill_name, skill_path=skill_path)

    def copy_skill_to_quarantine(self, source: Path, destination: Path) -> SkillTreeManifest:
        from custom_agents.skill_repository import copy_skill_to_quarantine

        return copy_skill_to_quarantine(source, destination)

    def scan_skill_with_skillspector(
        self,
        skill_root: Path,
        *,
        scanner_executable: str,
        safe_max_score: int | None = None,
        timeout_seconds: int | None = None,
        max_output_bytes: int | None = None,
    ) -> SkillScanResult:
        from custom_agents.skill_repository import scan_skill_with_skillspector

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("safe_max_score", safe_max_score),
                ("timeout_seconds", timeout_seconds),
                ("max_output_bytes", max_output_bytes),
            )
            if v is not None
        }
        return scan_skill_with_skillspector(
            skill_root,
            scanner_executable=scanner_executable,
            **optional_kwargs,
        )

    def read_skill_name(self, skill_root: Path) -> str:
        from custom_agents.skill_repository import read_skill_name

        return read_skill_name(skill_root)


class _ExecutionLanesRuntimeAdapter:
    """Lazy-delegating DPc adapter for ``ExecutionLanesRuntimePort`` (DP7a ``custom_agents.execution_lanes_runtime``)."""

    async def lane_of(self, agent: Any, task_id: Optional[str]) -> str:
        from custom_agents.execution_lanes_runtime import lane_of

        return await lane_of(agent, task_id)

    def strands_parts_for_lane(self, agent: Any, lane: Optional[str]) -> Any:
        from custom_agents.execution_lanes_runtime import strands_parts_for_lane

        return strands_parts_for_lane(agent, lane)


class _ToolSetupRunAdapter:
    """Lazy-delegating DPc adapter for ``ToolSetupRunPort`` (DP7a ``custom_agents.tool_setup_run_runtime``)."""

    async def on_access_decided(self, agent: Any, request: Any, *, wake: bool = True) -> bool:
        from custom_agents.tool_setup_run_runtime import on_access_decided

        return await on_access_decided(agent, request, wake=wake)

    async def resume_ended_setup_runs(
        self,
        agent: Any,
        *,
        now: float | None = None,
        at_start: bool = False,
    ) -> int:
        from custom_agents.tool_setup_run_runtime import resume_ended_setup_runs

        return await resume_ended_setup_runs(agent, now=now, at_start=at_start)

    async def resume_without_paused_turn(
        self,
        agent: Any,
        task_id: str,
        steering: Any,
        *,
        why: str,
    ) -> bool:
        from custom_agents.tool_setup_run_runtime import resume_without_paused_turn

        return await resume_without_paused_turn(agent, task_id, steering, why=why)

    async def stage_run(
        self,
        agent: Any,
        *,
        task_id: str,
        interrupt_id: str,
        reason: dict[str, Any],
        msg_meta: Any,
    ) -> str:
        from custom_agents.tool_setup_run_runtime import stage_run

        return await stage_run(
            agent,
            task_id=task_id,
            interrupt_id=interrupt_id,
            reason=reason,
            msg_meta=msg_meta,
        )

    async def start_run(self, agent: Any, *, task_id: str, run_id: str) -> None:
        from custom_agents.tool_setup_run_runtime import start_run

        await start_run(agent, task_id=task_id, run_id=run_id)


class _SkillCatalogRuntimeAdapter:
    """Lazy-delegating DPc adapter for ``SkillCatalogRuntimePort`` (DP7a ``custom_agents.skill_catalog_runtime``)."""

    async def apply_managed_skill_catalog_change(self, agent: Any, notification: Any) -> bool:
        from custom_agents.skill_catalog_runtime import apply_managed_skill_catalog_change

        return await apply_managed_skill_catalog_change(agent, notification)

    async def repair_agent_skill_catalog(self, agent: Any, *, reason: str) -> bool:
        from custom_agents.skill_catalog_runtime import repair_agent_skill_catalog

        return await repair_agent_skill_catalog(agent, reason=reason)

    async def publish_managed_skill_catalog_notification(
        self,
        agent: Any,
        result: Mapping[str, Any],
        *,
        operation: Literal["install", "uninstall"],
    ) -> Any:
        from custom_agents.skill_catalog_runtime import publish_managed_skill_catalog_notification

        return await publish_managed_skill_catalog_notification(agent, result, operation=operation)

    async def refresh_agent_skill_catalog(
        self,
        agent: Any,
        *,
        force: bool,
        reason: str,
    ) -> Any:
        from custom_agents.skill_catalog_runtime import refresh_agent_skill_catalog

        return await refresh_agent_skill_catalog(agent, force=force, reason=reason)


class _FilteredToolResultContextAdapter:
    """Lazy-delegating DPc adapter for ``FilteredToolResultContextPort`` (DP7a ``custom_agents.filtered_tool_result_context``)."""

    def merge_inner_loop_context_config(self, config: Optional[dict[str, Any]]) -> dict[str, Any]:
        from custom_agents.filtered_tool_result_context import merge_inner_loop_context_config

        return merge_inner_loop_context_config(config)

    def create_filtered_tool_result_manager(
        self,
        *,
        config: Optional[dict[str, Any]] = None,
        storage: WorkspaceArtifactStorageHandle,
        logger_: Optional[logging.Logger] = None,
        model: Any = None,
    ) -> Any:
        from custom_agents.filtered_tool_result_context import FilteredToolResultConversationManager

        return FilteredToolResultConversationManager(
            config=config,
            storage=storage,
            logger_=logger_,
            model=model,
        )


class _SentFilesAdapter:
    """Lazy-delegating DPc adapter for ``SentFilesPort`` (DP7a ``custom_agents.sent_files_runtime``)."""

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
    ) -> Optional[list[Any]]:
        from custom_agents.sent_files_runtime import keep_sent_files

        return await keep_sent_files(
            agent,
            task_info,
            attachments,
            decision,
            message_id=message_id,
            message_type=message_type,
            subject=subject,
        )

    async def keep_escalation_result_files(self, agent: Any, subtask_info: Any, result: Any) -> None:
        from custom_agents.sent_files_runtime import keep_escalation_result_files

        await keep_escalation_result_files(agent, subtask_info, result)


class _McpServerLoaderAdapter:
    """Lazy-delegating DPc adapter for ``McpServerLoaderPort`` (DP7a ``custom_agents.mcp_server_tools``)."""

    def server_loader(self, agent: Any) -> McpServerLoaderHandle | None:
        from custom_agents.mcp_server_tools import server_loader

        return server_loader(agent)


class _ExecutionControlServiceFactoryAdapter:
    """Lazy-delegating DPc adapter for ``ExecutionControlServiceFactoryPort`` (DP7a ``custom_agents.execution_control_service``)."""

    def create_managed_execution_control(
        self,
        agent: Any,
        *,
        config: Any = None,
    ) -> ManagedExecutionControlHandle:
        from custom_agents.execution_control_service import ExecutionControlService

        return ExecutionControlService(agent, config=config)

    def create_ssh_execution_control(
        self,
        agent: Any,
        *,
        config: Any = None,
    ) -> SSHExecutionControlHandle:
        from custom_agents.execution_control_service import ExecutionControlService

        return ExecutionControlService(agent, config=config)


_DEFAULT_TOOLS_CATALOG_ADAPTER = _DefaultToolsCatalogAdapter()
_SKILL_REPOSITORY_ADAPTER = _SkillRepositoryAdapter()
_EXECUTION_LANES_RUNTIME_ADAPTER = _ExecutionLanesRuntimeAdapter()
_TOOL_SETUP_RUN_ADAPTER = _ToolSetupRunAdapter()
_SKILL_CATALOG_RUNTIME_ADAPTER = _SkillCatalogRuntimeAdapter()
_FILTERED_TOOL_RESULT_CONTEXT_ADAPTER = _FilteredToolResultContextAdapter()
_SENT_FILES_ADAPTER = _SentFilesAdapter()
_MCP_SERVER_LOADER_ADAPTER = _McpServerLoaderAdapter()
_EXECUTION_CONTROL_SERVICE_FACTORY_ADAPTER = _ExecutionControlServiceFactoryAdapter()

AGENT_TOOLS_RUNTIME_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    DEFAULT_TOOLS_CATALOG_PORT,
    SKILL_REPOSITORY_PORT,
    EXECUTION_LANES_RUNTIME_PORT,
    TOOL_SETUP_RUN_PORT,
    SKILL_CATALOG_RUNTIME_PORT,
    FILTERED_TOOL_RESULT_CONTEXT_PORT,
    SENT_FILES_PORT,
    MCP_SERVER_LOADER_PORT,
    EXECUTION_CONTROL_SERVICE_FACTORY_PORT,
)


def wire_agent_tools_runtime_ports() -> None:
    """Bind all cohesive DP5/DP7a agent-tool runtime PortSlots with stable singletons."""
    DEFAULT_TOOLS_CATALOG_PORT.bind(_DEFAULT_TOOLS_CATALOG_ADAPTER)
    SKILL_REPOSITORY_PORT.bind(_SKILL_REPOSITORY_ADAPTER)
    EXECUTION_LANES_RUNTIME_PORT.bind(_EXECUTION_LANES_RUNTIME_ADAPTER)
    TOOL_SETUP_RUN_PORT.bind(_TOOL_SETUP_RUN_ADAPTER)
    SKILL_CATALOG_RUNTIME_PORT.bind(_SKILL_CATALOG_RUNTIME_ADAPTER)
    FILTERED_TOOL_RESULT_CONTEXT_PORT.bind(_FILTERED_TOOL_RESULT_CONTEXT_ADAPTER)
    SENT_FILES_PORT.bind(_SENT_FILES_ADAPTER)
    MCP_SERVER_LOADER_PORT.bind(_MCP_SERVER_LOADER_ADAPTER)
    EXECUTION_CONTROL_SERVICE_FACTORY_PORT.bind(_EXECUTION_CONTROL_SERVICE_FACTORY_ADAPTER)


__all__ = [
    "AGENT_TOOLS_RUNTIME_PORT_SLOTS",
    "wire_agent_tools_runtime_ports",
]

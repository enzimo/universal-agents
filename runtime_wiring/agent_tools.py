"""DPc lazy-delegating singleton adapters wiring ``custom_tools`` ports for ``custom_agents`` (CP3a-CP3bc)."""

from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from typing import Any

from assistant_gateway._ports import EXTERNAL_SKILLS_SYNC_PORT
from custom_agents._ports import (
    FOLDER_POLICY_PORT,
    GATEWAY_ATTACHMENT_READER_PORT,
    KNOWLEDGE_TOOL_PROVIDER_PORT,
    SANDBOX_WORKSPACE_IO_PORT,
    TEAM_IMPORT_REVIEW_CLEANUP_PORT,
    TOOL_CALL_SCOPE_PORT,
    TOOL_CATALOG_PORT,
    TOOL_STOP_PORT,
    TURN_CONTEXT_PORT,
    WORKSPACE_SCOPE_PORT,
)
from custom_tools._ports import (
    AGENT_CATALOG_LOOKUP_PORT,
    AGENT_TYPE_SOURCE_PORT,
    RECORD_BUSY_ENRICHMENT_PORT,
    TOOLS_TOOL_STOP_PORT,
    TOOLS_TURN_CONTEXT_PORT,
)
from ua_kernel.instance_layout import InstanceLayout, WorkspaceScope
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.agent_catalog import AgentTypeCatalogSummary
from ua_kernel.ports.folder_sandbox import FileWriteResultProtocol, PlannedFolderChecksView
from ua_kernel.ports.sandbox import SandboxedCommandProtocol
from ua_kernel.ports.skills import ExternalSkillsSyncResult
from ua_kernel.ports.team_transfer import TeamImportReviewPruneResultView
from ua_kernel.ports.tool_catalog import (
    KnowledgeActorView,
    KnowledgeServiceView,
    TeamCommsHandle,
)
from ua_kernel.ports.tool_stop import EndedGroup, ToolStopHandle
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


class _ToolStopAdapter:
    """Lazy-delegating DPc adapter for P16 ``ToolStopPort`` (DP7a ``custom_tools.tool_stop``, C38)."""

    def create_tool_stop(self, agent_id: str, task_id: str | None) -> ToolStopHandle:
        from custom_tools import tool_stop

        # Direct uncast return enforces static ToolStop -> ToolStopHandle conformance under mypy --strict (C38).
        return tool_stop.ToolStop(agent_id=agent_id, task_id=task_id)

    def tracked_tool_call(
        self,
        tool_context: Any,
        tool_name: str,
    ) -> AbstractContextManager[ToolStopHandle | None]:
        from custom_tools import tool_stop

        return tool_stop.tracked_tool_call(tool_context, tool_name)

    def start_cleanup(
        self,
        tool_stop_handle: ToolStopHandle,
        cleanup: Callable[[], Coroutine[Any, Any, None]],
    ) -> asyncio.Task[None]:
        from custom_tools import tool_stop

        if not isinstance(tool_stop_handle, tool_stop.ToolStop):
            raise TypeError(
                f"Expected custom_tools.tool_stop.ToolStop, got {type(tool_stop_handle).__name__}"
            )
        return tool_stop_handle.start_cleanup(cleanup)

    def signal_process_groups(
        self,
        tool_stop_handle: ToolStopHandle,
        sig: signal.Signals,
    ) -> tuple[EndedGroup, ...]:
        from custom_tools import tool_stop

        if not isinstance(tool_stop_handle, tool_stop.ToolStop):
            raise TypeError(
                f"Expected custom_tools.tool_stop.ToolStop, got {type(tool_stop_handle).__name__}"
            )
        return tool_stop_handle.signal_process_groups(sig)

    def live_process_groups(self, tool_stop_handle: ToolStopHandle) -> tuple[EndedGroup, ...]:
        from custom_tools import tool_stop

        if not isinstance(tool_stop_handle, tool_stop.ToolStop):
            raise TypeError(
                f"Expected custom_tools.tool_stop.ToolStop, got {type(tool_stop_handle).__name__}"
            )
        return tool_stop_handle.live_process_groups()


class _FolderPolicyAdapter:
    """Lazy-delegating DPc adapter for P18 ``FolderPolicyPort`` (DP7s ``custom_tools.path_rules``)."""

    def workspaces_root(self, agent: Any = None) -> Path:
        from custom_tools import path_rules

        return path_rules.workspaces_root(agent)

    def configured_data_folders(self, agent: Any = None) -> tuple[Any, ...]:
        from custom_tools import path_rules

        return path_rules.configured_data_folders(agent)

    def lazy_data_folders(self, agent: Any = None) -> Callable[[], tuple[Any, ...]]:
        from custom_tools import path_rules

        return path_rules.lazy_data_folders(agent)

    def is_same_or_child(self, path: Path, parent: Path) -> bool:
        from custom_tools import path_rules

        return path_rules.is_same_or_child(path, parent)

    def resolve_in_scope(self, path: str | Path, scope: WorkspaceScope) -> Path:
        from custom_tools import path_rules

        return path_rules.resolve_in_scope(path, scope)

    def resolve_shell_work_dir_in_scope(
        self,
        base_dir: str | Path,
        override: str | None,
        *,
        scope: WorkspaceScope,
        layout: InstanceLayout | None,
        data_folders: Any,
        shares_decided: bool = False,
    ) -> str:
        from custom_tools import path_rules

        return path_rules.resolve_shell_work_dir_in_scope(
            base_dir,
            override,
            scope=scope,
            layout=layout,
            data_folders=data_folders,
            shares_decided=shares_decided,
        )

    def validate_shell_command_path_tokens_in_scope(
        self,
        command: str,
        *,
        cwd: str,
        scope: WorkspaceScope,
        layout: InstanceLayout | None,
        data_folders: Any,
        shares_decided: bool = False,
    ) -> None:
        from custom_tools import path_rules

        path_rules.validate_shell_command_path_tokens_in_scope(
            command,
            cwd=cwd,
            scope=scope,
            layout=layout,
            data_folders=data_folders,
            shares_decided=shares_decided,
        )

    def resolve_python_env_path_in_scope(
        self,
        env_dir: Path,
        raw_path: str | None,
        *,
        default: str,
        scope: WorkspaceScope,
        layout: InstanceLayout | None,
        data_folders: Any,
        for_write: bool = False,
        shares_decided: bool = False,
    ) -> Path:
        from custom_tools import path_rules

        return path_rules.resolve_python_env_path_in_scope(
            env_dir,
            raw_path,
            default=default,
            scope=scope,
            layout=layout,
            data_folders=data_folders,
            for_write=for_write,
            shares_decided=shares_decided,
        )

    def inspect_python_source_in_scope(
        self,
        source: str,
        *,
        path: str | None = None,
        base_dir: Path | None = None,
        scope: WorkspaceScope | None = None,
        layout: InstanceLayout | None = None,
    ) -> dict[str, Any]:
        from custom_tools import path_rules

        return path_rules.inspect_python_source_in_scope(
            source,
            path=path,
            base_dir=base_dir,
            scope=scope,
            layout=layout,
        )

    def plan_folder_checks_detailed(
        self,
        raw_items: Sequence[tuple[str | Path, bool, bool | None]],
        *,
        scope: WorkspaceScope,
        layout: InstanceLayout | None,
        data_folders: tuple[Any, ...],
        shares_decided: bool = True,
    ) -> PlannedFolderChecksView:
        from custom_tools import path_rules

        return path_rules.plan_folder_checks_detailed(
            raw_items,
            scope=scope,
            layout=layout,
            data_folders=data_folders,
            shares_decided=shares_decided,
        )


class _SandboxWorkspaceIOAdapter:
    """Lazy-delegating DPc adapter for P19 ``SandboxWorkspaceIOPort`` (DP7s ``custom_tools``)."""

    def ensure_allowed_path(
        self,
        path: str,
        *,
        for_write: bool = False,
        agent: Any = None,
        data_folders: Any = None,
    ) -> Path:
        from custom_tools import path_policy

        return path_policy.ensure_allowed_path(
            path,
            for_write=for_write,
            agent=agent,
            data_folders=data_folders,
        )

    def readable_skill_dir(self, resolved: Path, agent: Any = None) -> Path | None:
        from custom_tools import path_policy

        return path_policy.readable_skill_dir(resolved, agent=agent)

    def file_status(self, raw: str | Path, *, agent: Any = None) -> tuple[Any, os.stat_result | None]:
        from custom_tools import file_access

        return file_access.status(raw, agent=agent)

    def file_inspect_regular(self, raw: str | Path, *, agent: Any = None, include_one_time: bool = True) -> tuple[Any, os.stat_result]:
        from custom_tools import file_access

        return file_access.inspect_regular_file(raw, agent=agent, include_one_time=include_one_time)

    def file_read_bytes(self, raw: str | Path, *, max_bytes: int | None = None, agent: Any = None, include_one_time: bool = True) -> tuple[Any, bytes]:
        from custom_tools import file_access

        return file_access.read_bytes(raw, max_bytes=max_bytes, agent=agent, include_one_time=include_one_time)

    def file_write_bytes(
        self,
        raw: str | Path,
        data: bytes,
        *,
        create_directories: bool = True,
        agent: Any = None,
    ) -> FileWriteResultProtocol:
        from custom_tools import file_access

        return file_access.write_bytes(
            raw,
            data,
            create_directories=create_directories,
            agent=agent,
        )

    def prepare_sandboxed_command(
        self,
        argv: tuple[str, ...],
        *,
        task_roots: Sequence[str],
        env: Mapping[str, str],
        settings_env: Mapping[str, str] | None = None,
        network: bool,
        read_only_roots: Sequence[str] = (),
        granted_read_roots: Sequence[str] = (),
        unconfined: bool = False,
        scratch_dir: str | None = None,
        block_sockets: bool = False,
    ) -> SandboxedCommandProtocol:
        from custom_tools import code_sandbox

        return code_sandbox.prepare_sandboxed_command(
            argv,
            task_roots=task_roots,
            env=env,
            settings_env=settings_env,
            network=network,
            read_only_roots=read_only_roots,
            granted_read_roots=granted_read_roots,
            unconfined=unconfined,
            scratch_dir=scratch_dir,
            block_sockets=block_sockets,
        )

    def tool_script_sandbox_refusal(self, env: Mapping[str, str] | None = None) -> str | None:
        from custom_tools import code_sandbox

        return code_sandbox.tool_script_sandbox_refusal(env)

    def delete_person_sandbox(
        self,
        openshell: str,
        person_id: str,
        env: Mapping[str, str],
    ) -> bool:
        from custom_tools import openshell_sandboxes

        return openshell_sandboxes.delete_person_sandbox(openshell, person_id, env)


class _ToolCatalogAdapter:
    """Lazy-delegating DPc adapter for P17b/P27d ``ToolCatalogPort`` (DP7a ``custom_tools``)."""

    def trusted_tools(self) -> Mapping[str, Any]:
        from custom_tools import tool_lookup

        return tool_lookup.trusted_tools()

    def all_provider_tools(self) -> tuple[Any, ...]:
        from custom_tools import registry

        return tuple(registry.ALL_PROVIDER_TOOLS)

    def load_skill_tool_groups(self, agent: Any, skill_name: str, metadata: Any) -> str:
        from custom_tools.providers import tool_loading

        return tool_loading.load_skill_tool_groups(agent, skill_name, metadata)

    def skill_tools_fallback_note(self, agent: Any, tool_ids: list[str]) -> str:
        from custom_tools.providers import tool_loading

        return tool_loading.skill_tools_fallback_note(agent, tool_ids)

    def create_team_comms(self) -> TeamCommsHandle:
        from custom_tools import comms_tools

        return comms_tools.TeamComms()

    def build_runtime_pressure_snapshot(self, agent: Any, task_id: str) -> dict[str, Any]:
        from custom_tools.providers import diagnostics

        return diagnostics.build_runtime_pressure_snapshot(agent, task_id)

    def build_runtime_pressure_snapshot_async(
        self,
        agent: Any,
        task_id: str,
    ) -> Awaitable[dict[str, Any]]:
        from custom_tools.providers import diagnostics

        return diagnostics.build_runtime_pressure_snapshot_async(agent, task_id)

    def call_execution_ssh_broker_sync(
        self,
        action: str,
        payload: Mapping[str, Any],
        *,
        reason: str,
        timeout_seconds: float = 60.0,
    ) -> dict[str, Any]:
        from custom_tools import broker_execution_ssh

        return broker_execution_ssh.call_execution_ssh_broker_sync(
            action,
            payload,
            reason=reason,
            timeout_seconds=timeout_seconds,
        )

    def current_agent_type_map(self) -> Mapping[str, dict[str, Any]]:
        from custom_tools import agent_team_port

        return agent_team_port.current_agent_type_map()


class _KnowledgeToolProviderAdapter:
    """Lazy-delegating DPc adapter for P35d ``KnowledgeToolProviderPort`` (DP7a ``custom_tools.providers.knowledge``)."""

    def knowledge_actor(self, agent: Any) -> KnowledgeActorView:
        from custom_tools.providers import knowledge

        return knowledge.knowledge_actor(agent)

    def knowledge_service(self, agent: Any) -> KnowledgeServiceView:
        from custom_tools.providers import knowledge

        return knowledge.knowledge_service(agent)

    def knowledge_write_tool_name(self) -> str:
        from custom_tools.providers import knowledge

        return str(knowledge.knowledge_write.tool_name)


class _GatewayAttachmentReaderAdapter:
    """Lazy-delegating DPc adapter for ``GatewayAttachmentReaderPort`` (DP1 ``assistant_gateway.attachments``)."""

    def read_outgoing_attachment_bytes(
        self,
        attachment: Any,
        *,
        config: Any,
        person_id: str | None,
    ) -> tuple[bytes, str, str, str]:
        from assistant_gateway import attachments

        return attachments.read_outgoing_attachment_bytes(
            attachment,
            config=config,
            person_id=person_id,
        )


class _TeamImportReviewCleanupAdapter:
    """Lazy-delegating DPc adapter for ``TeamImportReviewCleanupPort`` (DP10 ``team_transfer.review_cleanup``)."""

    def prune_finished_team_import_reviews(
        self,
        layout: InstanceLayout,
        *,
        retention_days: int | None = None,
        now: float | None = None,
    ) -> TeamImportReviewPruneResultView:
        from team_transfer import review_cleanup

        if retention_days is None:
            return review_cleanup.prune_finished_team_import_reviews(layout, now=now)
        return review_cleanup.prune_finished_team_import_reviews(
            layout,
            retention_days=retention_days,
            now=now,
        )


class _RecordBusyEnrichmentAdapter:
    """Lazy-delegating DPc adapter for ``RecordBusyEnrichmentPort`` (DP12 ``custom_agents.record_busy_enrichment``)."""

    def refusal_details(
        self,
        agent: Any,
        reason: Any,
        details: Mapping[str, Any],
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        from custom_agents import record_busy_enrichment

        return record_busy_enrichment.refusal_details(agent, reason, details, task_id=task_id)

    def check_writable_folder_claims(
        self,
        agent: Any,
        scope: Any,
        *,
        tool_id: str,
        unconfined: bool = False,
        data_folders: tuple[Any, ...] = (),
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        from custom_agents import record_busy_enrichment

        return record_busy_enrichment.check_writable_folder_claims(
            agent,
            scope,
            tool_id=tool_id,
            unconfined=unconfined,
            data_folders=data_folders,
            now=now,
        )


class _ExternalSkillsSyncAdapter:
    """Lazy-delegating DPc adapter for ``ExternalSkillsSyncPort`` (DP7a ``custom_agents.external_skills``)."""

    def sync_external_skill_repositories(
        self,
        repositories: Iterable[str],
        destination: str | Path,
    ) -> ExternalSkillsSyncResult:
        from custom_agents import external_skills

        return external_skills.sync_external_skill_repositories(repositories, destination)


def _lazy_lookup_agent_type_summary(
    additional_paths: Iterable[str | Path],
    *,
    agent_type: str,
    include_configured: bool,
) -> AgentTypeCatalogSummary | None:
    from custom_agents.agent_catalog import lookup_agent_type_summary

    return lookup_agent_type_summary(
        additional_paths,
        agent_type=agent_type,
        include_configured=include_configured,
    )


def _lazy_load_agent_type_map() -> Mapping[str, dict[str, Any]]:
    from custom_agents.agent_catalog import load_agent_type_map

    return load_agent_type_map()


_TURN_CONTEXT_ADAPTER = _TurnContextAdapter()
_TOOL_CALL_SCOPE_ADAPTER = _ToolCallScopeAdapter()
_WORKSPACE_SCOPE_ADAPTER = _WorkspaceScopeAdapter()
_TOOL_STOP_ADAPTER = _ToolStopAdapter()
_FOLDER_POLICY_ADAPTER = _FolderPolicyAdapter()
_SANDBOX_WORKSPACE_IO_ADAPTER = _SandboxWorkspaceIOAdapter()
_TOOL_CATALOG_ADAPTER = _ToolCatalogAdapter()
_KNOWLEDGE_TOOL_PROVIDER_ADAPTER = _KnowledgeToolProviderAdapter()
_GATEWAY_ATTACHMENT_READER_ADAPTER = _GatewayAttachmentReaderAdapter()
_TEAM_IMPORT_REVIEW_CLEANUP_ADAPTER = _TeamImportReviewCleanupAdapter()
_RECORD_BUSY_ENRICHMENT_ADAPTER = _RecordBusyEnrichmentAdapter()
_EXTERNAL_SKILLS_SYNC_ADAPTER = _ExternalSkillsSyncAdapter()

_AGENT_TOOLS_BINDINGS: tuple[tuple[PortSlot[Any], Any], ...] = (
    (TURN_CONTEXT_PORT, _TURN_CONTEXT_ADAPTER),
    (TOOL_CALL_SCOPE_PORT, _TOOL_CALL_SCOPE_ADAPTER),
    (WORKSPACE_SCOPE_PORT, _WORKSPACE_SCOPE_ADAPTER),
    (TOOL_STOP_PORT, _TOOL_STOP_ADAPTER),
    (FOLDER_POLICY_PORT, _FOLDER_POLICY_ADAPTER),
    (SANDBOX_WORKSPACE_IO_PORT, _SANDBOX_WORKSPACE_IO_ADAPTER),
    (TOOL_CATALOG_PORT, _TOOL_CATALOG_ADAPTER),
    (KNOWLEDGE_TOOL_PROVIDER_PORT, _KNOWLEDGE_TOOL_PROVIDER_ADAPTER),
    (GATEWAY_ATTACHMENT_READER_PORT, _GATEWAY_ATTACHMENT_READER_ADAPTER),
    (TEAM_IMPORT_REVIEW_CLEANUP_PORT, _TEAM_IMPORT_REVIEW_CLEANUP_ADAPTER),
    # Relocated from custom_agents/agent_catalog.py and custom_agents/strands_team.py (A2, C39).
    (AGENT_CATALOG_LOOKUP_PORT, _lazy_lookup_agent_type_summary),
    (AGENT_TYPE_SOURCE_PORT, _lazy_load_agent_type_map),
    (TOOLS_TURN_CONTEXT_PORT, _TURN_CONTEXT_ADAPTER),
    (TOOLS_TOOL_STOP_PORT, _TOOL_STOP_ADAPTER),
    (RECORD_BUSY_ENRICHMENT_PORT, _RECORD_BUSY_ENRICHMENT_ADAPTER),
    (EXTERNAL_SKILLS_SYNC_PORT, _EXTERNAL_SKILLS_SYNC_ADAPTER),
)

AGENT_TOOLS_PORT_SLOTS: tuple[PortSlot[Any], ...] = tuple(
    slot for slot, _ in _AGENT_TOOLS_BINDINGS
)


def wire_agent_tools_ports(kind: ProcessKind | None = None) -> None:
    """Bind ``custom_agents`` <-> ``custom_tools``, CP4, and CP5 PortSlots required for ``kind``."""
    for slot, adapter in _AGENT_TOOLS_BINDINGS:
        if kind is None or kind in slot.required_for:
            slot.bind(adapter)


__all__ = [
    "AGENT_TOOLS_PORT_SLOTS",
    "wire_agent_tools_ports",
]

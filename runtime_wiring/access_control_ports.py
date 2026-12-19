"""DPc lazy-delegating singleton adapters for DP5 ``access_control._ports`` slots.

Separated from ``custom_agents`` wiring modules so ``ProcessKind.BROKER`` can bind its
required ``access_control.*`` slots without importing ``custom_agents`` or any other
runtime-host package at startup (Fix Round 1, F1).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from access_catalog.skill_manifest import SkillScanResult
from access_control._ports import (
    EXECUTION_CONTROL_SERVICE_FACTORY_PORT,
    HISTORY_CLEANUP_PORT,
    PEOPLE_DIRECTORY_LOOKUP_PORT,
    RUNTIME_RESTART_SERVICE_PORT,
    RUNTIME_SETTINGS_SERVICE_PORT,
    SKILL_ACQUISITION_PORT,
)
from access_control.change_service_ports import ChangeServiceHandle
from access_control.execution_control_port import (
    ManagedExecutionControlHandle,
    SSHExecutionControlHandle,
)
from access_control.people_directory import PeopleDirectory
from runtime_settings.instance_config import GatewayInstanceConfig
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind


class _HistoryCleanupAdapter:
    """Lazy-delegating DPc adapter for ``HistoryCleanupPort`` (DP8 ``custom_agents.history_cleanup``)."""

    def create_history_cleanup_service(self, agent: Any) -> ChangeServiceHandle:
        from custom_agents.history_cleanup import HistoryCleanupService

        return HistoryCleanupService(agent)


class _RuntimeRestartServiceAdapter:
    """Lazy-delegating DPc adapter for ``RuntimeRestartServicePort`` (DP9s ``custom_agents.runtime_restart_service``)."""

    def create_runtime_restart_service(self, agent: Any) -> ChangeServiceHandle:
        from custom_agents.runtime_restart_service import RuntimeRestartService

        return RuntimeRestartService(agent)


class _RuntimeSettingsServiceAdapter:
    """Lazy-delegating DPc adapter for ``RuntimeSettingsServicePort`` (DP9s ``custom_agents.runtime_settings_service``)."""

    def create_runtime_settings_service(self, agent: Any) -> ChangeServiceHandle:
        from custom_agents.runtime_settings_service import RuntimeSettingsService

        return RuntimeSettingsService(agent)


class _ExecutionControlServiceFactoryAdapter:
    """Lazy-delegating DPc adapter for ``ExecutionControlServiceFactoryPort`` (DP7a ``custom_agents.execution_control_service``)."""

    def create_managed_execution_control(
        self,
        agent: Any,
        *,
        config: GatewayInstanceConfig | None = None,
    ) -> ManagedExecutionControlHandle:
        from custom_agents.execution_control_service import ExecutionControlService

        return ExecutionControlService(agent, config=config)

    def create_ssh_execution_control(
        self,
        agent: Any,
        *,
        config: GatewayInstanceConfig | None = None,
    ) -> SSHExecutionControlHandle:
        from custom_agents.execution_control_service import ExecutionControlService

        return ExecutionControlService(agent, config=config)


class _PeopleDirectoryLookupAdapter:
    """Lazy-delegating DPc adapter for ``PeopleDirectoryLookupPort`` (DP4 ``custom_agents.task_context_runtime``)."""

    def people_directory(self, agent: Any) -> PeopleDirectory:
        from custom_agents.task_context_runtime import people_directory

        return people_directory(agent)


class _SkillAcquisitionAdapter:
    """Lazy-delegating DPc adapter for ``SkillAcquisitionPort`` (DP7a ``custom_agents.skill_repository``)."""

    def clone_public_github_repository(
        self,
        repository_url: str,
        destination: Path,
        *,
        timeout_seconds: int | None = None,
        max_repository_bytes: int | None = None,
    ) -> str:
        from custom_agents import skill_repository

        kwargs: dict[str, Any] = {}
        if timeout_seconds is not None:
            kwargs["timeout_seconds"] = timeout_seconds
        if max_repository_bytes is not None:
            kwargs["max_repository_bytes"] = max_repository_bytes
        return skill_repository.clone_public_github_repository(
            repository_url, destination, **kwargs
        )

    def scan_skill_with_skillspector(
        self,
        skill_root: Path,
        *,
        scanner_executable: str,
        safe_max_score: int | None = None,
        timeout_seconds: int | None = None,
        max_output_bytes: int | None = None,
    ) -> SkillScanResult:
        from custom_agents import skill_repository

        kwargs: dict[str, Any] = {}
        if safe_max_score is not None:
            kwargs["safe_max_score"] = safe_max_score
        if timeout_seconds is not None:
            kwargs["timeout_seconds"] = timeout_seconds
        if max_output_bytes is not None:
            kwargs["max_output_bytes"] = max_output_bytes
        return skill_repository.scan_skill_with_skillspector(
            skill_root,
            scanner_executable=scanner_executable,
            **kwargs,
        )


_HISTORY_CLEANUP_ADAPTER = _HistoryCleanupAdapter()
_RUNTIME_RESTART_SERVICE_ADAPTER = _RuntimeRestartServiceAdapter()
_RUNTIME_SETTINGS_SERVICE_ADAPTER = _RuntimeSettingsServiceAdapter()
_EXECUTION_CONTROL_SERVICE_FACTORY_ADAPTER = _ExecutionControlServiceFactoryAdapter()
_PEOPLE_DIRECTORY_LOOKUP_ADAPTER = _PeopleDirectoryLookupAdapter()
_SKILL_ACQUISITION_ADAPTER = _SkillAcquisitionAdapter()

_ACCESS_CONTROL_BINDINGS: tuple[tuple[PortSlot[Any], Any], ...] = (
    (HISTORY_CLEANUP_PORT, _HISTORY_CLEANUP_ADAPTER),
    (RUNTIME_RESTART_SERVICE_PORT, _RUNTIME_RESTART_SERVICE_ADAPTER),
    (RUNTIME_SETTINGS_SERVICE_PORT, _RUNTIME_SETTINGS_SERVICE_ADAPTER),
    (EXECUTION_CONTROL_SERVICE_FACTORY_PORT, _EXECUTION_CONTROL_SERVICE_FACTORY_ADAPTER),
    (PEOPLE_DIRECTORY_LOOKUP_PORT, _PEOPLE_DIRECTORY_LOOKUP_ADAPTER),
    (SKILL_ACQUISITION_PORT, _SKILL_ACQUISITION_ADAPTER),
)

ACCESS_CONTROL_PORT_SLOTS: tuple[PortSlot[Any], ...] = tuple(
    slot for slot, _ in _ACCESS_CONTROL_BINDINGS
)


def wire_access_control_ports(kind: ProcessKind | None = None) -> None:
    """Bind ``access_control._ports`` slots required for ``kind`` (or all when ``kind`` is ``None``)."""
    for slot, adapter in _ACCESS_CONTROL_BINDINGS:
        if kind is None or kind in slot.required_for:
            slot.bind(adapter)


__all__ = [
    "ACCESS_CONTROL_PORT_SLOTS",
    "wire_access_control_ports",
]

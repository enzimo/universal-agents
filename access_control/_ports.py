"""Consumer-layer fail-closed PortSlots owned by ``access_control`` (DP5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from access_catalog.skill_manifest import SkillScanResult
from access_control.change_service_ports import (
    HistoryCleanupPort,
    RuntimeRestartServicePort,
    RuntimeSettingsServicePort,
)
from access_control.execution_control_port import ExecutionControlServiceFactoryPort
from access_control.people_directory import PeopleDirectory
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind
from ua_kernel.ports.mcp_registry import McpRecordValidationPort


class PeopleDirectoryLookupPort(Protocol):
    """Port implemented by ``custom_agents.task_context_runtime`` (DP2t) for people-directory lookup."""

    def people_directory(self, agent: Any) -> PeopleDirectory: ...


class SkillAcquisitionPort(Protocol):
    """Port implemented by ``custom_agents.skill_repository`` (DP7a) for OS-process git clone and SkillSpector scanning."""

    def clone_public_github_repository(
        self,
        repository_url: str,
        destination: Path,
        *,
        timeout_seconds: int | None = None,
        max_repository_bytes: int | None = None,
    ) -> str: ...

    def scan_skill_with_skillspector(
        self,
        skill_root: Path,
        *,
        scanner_executable: str,
        safe_max_score: int | None = None,
        timeout_seconds: int | None = None,
        max_output_bytes: int | None = None,
    ) -> SkillScanResult: ...

MCP_RECORD_VALIDATION_PORT: PortSlot[McpRecordValidationPort] = PortSlot(
    "access_control.mcp_record_validation",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

EXECUTION_CONTROL_SERVICE_FACTORY_PORT: PortSlot[ExecutionControlServiceFactoryPort] = PortSlot(
    "access_control.execution_control_service_factory",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

HISTORY_CLEANUP_PORT: PortSlot[HistoryCleanupPort] = PortSlot(
    "access_control.history_cleanup",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

RUNTIME_RESTART_SERVICE_PORT: PortSlot[RuntimeRestartServicePort] = PortSlot(
    "access_control.runtime_restart_service",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

RUNTIME_SETTINGS_SERVICE_PORT: PortSlot[RuntimeSettingsServicePort] = PortSlot(
    "access_control.runtime_settings_service",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

PEOPLE_DIRECTORY_LOOKUP_PORT: PortSlot[PeopleDirectoryLookupPort] = PortSlot(
    "access_control.people_directory_lookup",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

SKILL_ACQUISITION_PORT: PortSlot[SkillAcquisitionPort] = PortSlot(
    "access_control.skill_acquisition",
    required_for=frozenset(
        {
            ProcessKind.ADAPTER_HOST,
            ProcessKind.AGENT,
            ProcessKind.BROKER,
            ProcessKind.CLI,
            ProcessKind.EXECUTION_CONTROLLER,
            ProcessKind.GATEWAY,
            ProcessKind.LAUNCHER,
            ProcessKind.MCP_SERVER,
            ProcessKind.OPERATOR_SCRIPT,
            ProcessKind.TEAM_SERVICES,
            ProcessKind.TEAM_TRANSFER,
            ProcessKind.UPGRADE_CHILD,
        }
    ),
)

__all__ = [
    "EXECUTION_CONTROL_SERVICE_FACTORY_PORT",
    "HISTORY_CLEANUP_PORT",
    "MCP_RECORD_VALIDATION_PORT",
    "PEOPLE_DIRECTORY_LOOKUP_PORT",
    "PeopleDirectoryLookupPort",
    "RUNTIME_RESTART_SERVICE_PORT",
    "RUNTIME_SETTINGS_SERVICE_PORT",
    "SKILL_ACQUISITION_PORT",
    "SkillAcquisitionPort",
]

"""Narrow, cohesive cross-layer ``typing.Protocol`` ports and frozen DTOs.

Every Protocol in this package obeys invariants enforced by
``tests/test_runtime_architecture_boundaries.py``:
- at most 10 combined members (own + inherited);
- zero leading-underscore private attribute or method names;
- zero upward project imports (runtime or ``TYPE_CHECKING``);
- zero module-level mutable state (``PortSlot`` instances live only in their
  consumer packages, never at module scope in ``ua_kernel``).
"""

from __future__ import annotations

from ua_kernel.ports.catalog import AccessCatalogPort, InstanceAgentCatalogPort
from ua_kernel.ports.config_providers import (
    ChannelSecretEntry,
    InteractiveAppsCatalogPort,
    StartupAgentEntry,
    StartupAgentsSnapshot,
    TeamCompositionPort,
)
from ua_kernel.ports.credentials import BrokerCredentialResolutionPort
from ua_kernel.ports.errors import ProcessKind, UnwiredPortError
from ua_kernel.ports.identity import (
    REFUSAL_BAD_AUTHORITY,
    AuthorityTokenVerifierProtocol,
    AuthorityVerifierPort,
    IdentityRejected,
)
from ua_kernel.ports.installed_cli import InstalledCliRunnerPort
from ua_kernel.ports.mcp_registry import (
    McpActiveConnectionsPort,
    McpApprovalRecordProtocol,
    McpConnectionDescriptorProtocol,
    McpConnectionRecordProtocol,
    McpConnectionStoreProtocol,
    McpCredentialInjectionProtocol,
    McpRecordPathsPort,
    McpRecordValidationPort,
)
from ua_kernel.ports.model_runtime import ModelRuntimeRefreshPort
from ua_kernel.ports.sandbox import CodeSandboxPort, SandboxedCommandProtocol
from ua_kernel.ports.team_transfer import (
    TeamImportGuardPort,
    TeamTransferBrokerPort,
    TransferSectionSummary,
)
from ua_kernel.ports.upgrades import (
    UPGRADE_PHASE_ORDER,
    UpgradePhase,
    UpgradeRegistryPort,
    UpgradeStep,
    UpgradeStepContext,
    UpgradeStepResult,
)

__all__ = [
    "AccessCatalogPort",
    "AuthorityTokenVerifierProtocol",
    "AuthorityVerifierPort",
    "BrokerCredentialResolutionPort",
    "ChannelSecretEntry",
    "CodeSandboxPort",
    "IdentityRejected",
    "InstalledCliRunnerPort",
    "InstanceAgentCatalogPort",
    "InteractiveAppsCatalogPort",
    "McpActiveConnectionsPort",
    "McpApprovalRecordProtocol",
    "McpConnectionDescriptorProtocol",
    "McpConnectionRecordProtocol",
    "McpConnectionStoreProtocol",
    "McpCredentialInjectionProtocol",
    "McpRecordPathsPort",
    "McpRecordValidationPort",
    "ModelRuntimeRefreshPort",
    "ProcessKind",
    "REFUSAL_BAD_AUTHORITY",
    "SandboxedCommandProtocol",
    "StartupAgentEntry",
    "StartupAgentsSnapshot",
    "TeamCompositionPort",
    "TeamImportGuardPort",
    "TeamTransferBrokerPort",
    "TransferSectionSummary",
    "UPGRADE_PHASE_ORDER",
    "UnwiredPortError",
    "UpgradePhase",
    "UpgradeRegistryPort",
    "UpgradeStep",
    "UpgradeStepContext",
    "UpgradeStepResult",
]

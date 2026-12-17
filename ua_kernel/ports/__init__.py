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

from ua_kernel.ports.catalog import AccessCatalogPort
from ua_kernel.ports.config_providers import (
    ChannelSecretEntry,
    InteractiveAppsCatalogPort,
    StartupAgentEntry,
    StartupAgentsSnapshot,
    TeamCompositionPort,
)
from ua_kernel.ports.errors import ProcessKind, UnwiredPortError
from ua_kernel.ports.identity import (
    REFUSAL_BAD_AUTHORITY,
    AuthorityTokenVerifierProtocol,
    AuthorityVerifierPort,
    IdentityRejected,
)
from ua_kernel.ports.mcp_registry import McpRegistryPort
from ua_kernel.ports.team_transfer import TeamImportGuardPort

__all__ = [
    "AccessCatalogPort",
    "AuthorityTokenVerifierProtocol",
    "AuthorityVerifierPort",
    "ChannelSecretEntry",
    "IdentityRejected",
    "InteractiveAppsCatalogPort",
    "McpRegistryPort",
    "ProcessKind",
    "REFUSAL_BAD_AUTHORITY",
    "StartupAgentEntry",
    "StartupAgentsSnapshot",
    "TeamCompositionPort",
    "TeamImportGuardPort",
    "UnwiredPortError",
]

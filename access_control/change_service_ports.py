"""Strictly-typed DP5 port Protocols for staged change-approval services (C58, CP6d).

Lives in ``access_control`` (DP5) so ``ChangeServiceHandle`` carries exact
``ChangeProposalV1`` and ``ChangeApproval`` types with zero ``Any`` erasure.
"""

from __future__ import annotations

from typing import Any, Protocol

from access_control.changes import ChangeApproval
from custom_messages.contracts.access_v2 import ChangeProposalV1


class ChangeServiceHandle(Protocol):
    """Common handle for staged-change services (describe + apply)."""

    def describe(self, change_id: str) -> ChangeProposalV1: ...

    def apply(self, change_id: str, approval: ChangeApproval) -> dict[str, Any]: ...


class HistoryCleanupPort(Protocol):
    """Port implemented by ``custom_agents.history_cleanup`` (DP8) for staged history cleanup."""

    def create_history_cleanup_service(self, agent: Any) -> ChangeServiceHandle: ...


class RuntimeRestartServicePort(Protocol):
    """Port implemented by ``custom_agents.runtime_restart_service`` (DP9s) for staged runtime restarts."""

    def create_runtime_restart_service(self, agent: Any) -> ChangeServiceHandle: ...


class RuntimeSettingsServicePort(Protocol):
    """Port implemented by ``custom_agents.runtime_settings_service`` (DP9s) for staged runtime setting changes."""

    def create_runtime_settings_service(self, agent: Any) -> ChangeServiceHandle: ...


__all__ = [
    "ChangeServiceHandle",
    "HistoryCleanupPort",
    "RuntimeRestartServicePort",
    "RuntimeSettingsServicePort",
]

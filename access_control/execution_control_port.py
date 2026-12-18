"""Strictly-typed DP5 port Protocol for ``custom_agents.execution_control_service`` (C58).

Lives in ``access_control`` (DP5) so every handle member carries its exact contract type
(``custom_messages.contracts.execution_v1``, ``storage.execution_control_repository``,
``runtime_settings.instance_config``, ``access_control.entities``) with zero ``Any``
return erasure and zero upward imports.
"""

from __future__ import annotations

from typing import Any, Protocol

from access_control.entities import AgentPrincipal, PersonPrincipal
from custom_messages.contracts.execution_v1 import (
    AccessHolderV1,
    EnrolledSSHTargetV1,
    ExecutionProfileV1,
    ExecutionRevisionV1,
    InteractiveSessionV1,
    ManagedServiceV1,
    OwnerScopeV1,
    SSHInteractionRecordV1,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.execution_control_repository import ExecutionControlRepository


class ActingAgentProtocol(Protocol):
    """Structural view of ``custom_agents.access_runtime.ActingAgent``."""

    @property
    def agent(self) -> AgentPrincipal: ...

    @property
    def person(self) -> PersonPrincipal | None: ...

    @property
    def task_id(self) -> str | None: ...

    @property
    def person_id(self) -> str | None: ...


class ExecutionProfileRegistryHandle(Protocol):
    """Narrow handle over ``runtime_hosting.profiles.ExecutionProfileRegistry``."""

    def require(self, *, profile_id: str, profile_digest: str) -> ExecutionProfileV1: ...


class ManagedExecutionControlHandle(Protocol):
    """Narrow handle over ``custom_agents.execution_control_service.ExecutionControlService`` for managed services."""

    @property
    def config(self) -> GatewayInstanceConfig: ...

    @property
    def actor(self) -> ActingAgentProtocol: ...

    @property
    def owner(self) -> OwnerScopeV1: ...

    @property
    def profiles(self) -> ExecutionProfileRegistryHandle: ...

    @property
    def repository(self) -> ExecutionControlRepository: ...

    @property
    def authorization_enabled(self) -> bool: ...

    def holder(self) -> AccessHolderV1: ...

    def owned_revision(self, revision_id: str) -> ExecutionRevisionV1: ...

    def owned_service(self, service_id: str) -> ManagedServiceV1: ...


class SSHExecutionControlHandle(Protocol):
    """Narrow handle over ``custom_agents.execution_control_service.ExecutionControlService`` for SSH changes."""

    @property
    def config(self) -> GatewayInstanceConfig: ...

    @property
    def actor(self) -> ActingAgentProtocol: ...

    @property
    def owner(self) -> OwnerScopeV1: ...

    @property
    def repository(self) -> ExecutionControlRepository: ...

    @property
    def authorization_enabled(self) -> bool: ...

    def holder(self) -> AccessHolderV1: ...

    def owned_session(self, session_id: str) -> InteractiveSessionV1: ...

    def ssh_interaction(self, session_id: str) -> SSHInteractionRecordV1 | None: ...

    def usable_ssh_target(self, target_id: str) -> EnrolledSSHTargetV1: ...


class ExecutionControlServiceFactoryPort(Protocol):
    """Port implemented by ``custom_agents.execution_control_service`` (DP7a) for execution change services."""

    def create_managed_execution_control(
        self,
        agent: Any,
        *,
        config: GatewayInstanceConfig | None = None,
    ) -> ManagedExecutionControlHandle: ...

    def create_ssh_execution_control(
        self,
        agent: Any,
        *,
        config: GatewayInstanceConfig | None = None,
    ) -> SSHExecutionControlHandle: ...


__all__ = [
    "ActingAgentProtocol",
    "ExecutionControlServiceFactoryPort",
    "ExecutionProfileRegistryHandle",
    "ManagedExecutionControlHandle",
    "SSHExecutionControlHandle",
]

"""Pluggable external team adapters (A2A 1.0 primary, ACP slot reserved)."""

from external_adapters.a2a import (
    A2A_TO_UA_STATE,
    UA_TO_A2A_STATE,
    A2AEdgeAdapter,
    AgentCardError,
    build_published_agent_card,
    canonical_agent_card_sha256,
    fetch_and_pin_agent_card,
    validate_agent_card,
)
from external_adapters.base import (
    AdapterProtocol,
    AdapterRegistry,
    ExternalPartyAgreement,
    ExternalTaskRequest,
    ExternalTaskResult,
    ExternalTeamAdapter,
    build_outside_agent_task_request,
    check_outside_party_standing_access,
)


def default_adapter_registry() -> AdapterRegistry:
    registry = AdapterRegistry()
    registry.register("a2a", A2AEdgeAdapter)
    return registry

__all__ = [
    "A2AEdgeAdapter",
    "A2A_TO_UA_STATE",
    "AdapterProtocol",
    "AdapterRegistry",
    "AgentCardError",
    "ExternalPartyAgreement",
    "ExternalTaskRequest",
    "ExternalTaskResult",
    "ExternalTeamAdapter",
    "UA_TO_A2A_STATE",
    "build_outside_agent_task_request",
    "build_published_agent_card",
    "canonical_agent_card_sha256",
    "check_outside_party_standing_access",
    "default_adapter_registry",
    "fetch_and_pin_agent_card",
    "validate_agent_card",
]

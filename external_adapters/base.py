"""Pluggable external team adapter boundary (A2A 1.0 primary, ACP slot reserved).

Security invariants:
- An external party's task works for the verified outside party named in its pinned
  ``ExternalPartyAgreement``, NEVER for a local person, and carries NO person authority token.
- The adapter sets ``work.origin = "outside_agent"`` and ``work.outside_party`` strictly
  from the verified connection/agreement; untrusted payload fields never decide identity.
- Inbound and outbound external traffic crosses the team boundary only through TeamLead
  (or team services), matching Protocol 1 ``_verify_outside_boundary``.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Optional, Protocol, Sequence, runtime_checkable

AdapterProtocol = Literal["a2a", "acp"]
AdapterDirection = Literal["inbound", "outbound", "bidirectional"]


def hash_bearer_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExternalPartyAgreement:
    """Admin-approved pinned agreement for an outside team or coding-agent peer."""

    peer_id: str
    adapter_id: str
    protocol: AdapterProtocol
    display_name: str
    agent_card_url: str
    agent_card_sha256: str
    direction: AdapterDirection
    teams: frozenset[str]
    standing_tools: frozenset[str] = frozenset()
    endpoint_url: str = ""
    inbound_token_sha256: Optional[str] = None
    outbound_bearer_token: Optional[str] = None
    active: bool = True

    def allows_inbound(self, team_id: str) -> bool:
        return self.active and self.direction in {"inbound", "bidirectional"} and team_id in self.teams

    def allows_outbound(self, team_id: str) -> bool:
        return self.active and self.direction in {"outbound", "bidirectional"} and team_id in self.teams

    def verify_inbound_token(self, token: str) -> bool:
        if not self.inbound_token_sha256 or not token:
            return False
        return hmac.compare_digest(self.inbound_token_sha256, hash_bearer_token(token))


@dataclass(frozen=True)
class ExternalTaskRequest:
    task_id: str
    team_id: str
    instructions: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExternalTaskResult:
    task_id: str
    state: str
    answer: str = ""
    error: Optional[str] = None
    artifacts: tuple[Mapping[str, Any], ...] = ()
    question: Optional[str] = None


@runtime_checkable
class ExternalTeamAdapter(Protocol):
    """Pluggable protocol implemented by A2A 1.0 (and future optional ACP adapters)."""

    protocol: AdapterProtocol

    async def send_task(
        self,
        agreement: ExternalPartyAgreement,
        request: ExternalTaskRequest,
    ) -> ExternalTaskResult: ...

    async def get_task(
        self,
        agreement: ExternalPartyAgreement,
        task_id: str,
    ) -> ExternalTaskResult: ...

    async def cancel_task(
        self,
        agreement: ExternalPartyAgreement,
        task_id: str,
    ) -> ExternalTaskResult: ...


class AdapterRegistry:
    """Registry of external team protocol adapters (ships with ``a2a``; reserves ``acp`` slot)."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., ExternalTeamAdapter]] = {}

    def register(self, protocol: AdapterProtocol, factory: Callable[..., ExternalTeamAdapter]) -> None:
        if protocol not in {"a2a", "acp"}:
            raise ValueError(f"Unsupported external adapter protocol: {protocol!r}")
        self._factories[protocol] = factory

    def registered_protocols(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def create(self, protocol: AdapterProtocol, **kwargs: Any) -> ExternalTeamAdapter:
        factory = self._factories.get(protocol)
        if factory is None:
            if protocol == "acp":
                raise LookupError(
                    "No ACP external adapter plugin is registered; register an ExternalTeamAdapter "
                    "for protocol 'acp' via AdapterRegistry.register('acp', factory)."
                )
            raise LookupError(f"No external adapter registered for protocol {protocol!r}.")
        return factory(**kwargs)


def build_outside_agent_task_request(
    *,
    agreement: ExternalPartyAgreement,
    task_id: str,
    lead_agent_id: str,
    instructions: str,
    reply_edge_id: str,
) -> dict[str, Any]:
    """Construct a Protocol 1.2 ``task.request`` body strictly from a verified external agreement.

    Never copies ``origin`` or ``outside_party`` from untrusted payloads and never attaches
    a person authority token.
    """

    return {
        "task_id": task_id,
        "target": {"kind": "agent", "id": lead_agent_id},
        "work": {
            "origin": "outside_agent",
            "reply_to": {"target": "edge", "id": reply_edge_id},
            "root_task_id": task_id,
            "topology": "hub_and_spoke",
            "outside_party": {
                "adapter_id": agreement.adapter_id,
                "party_id": agreement.peer_id,
                "protocol": agreement.protocol,
                "display_name": agreement.display_name,
            },
        },
        "instructions": instructions,
    }


def check_outside_party_standing_access(
    agreement: ExternalPartyAgreement,
    *,
    team_id: str,
    requested_tools: Sequence[str] = (),
) -> Optional[str]:
    """Verify an inbound outside-party request fits the administrator's standing grants."""

    if not agreement.active:
        return f"External peer {agreement.peer_id!r} is not active."
    if not agreement.allows_inbound(team_id):
        return f"External peer {agreement.peer_id!r} is not allowed to submit tasks to team {team_id!r}."
    disallowed = [t for t in requested_tools if t not in agreement.standing_tools]
    if disallowed:
        return (
            f"External peer {agreement.peer_id!r} lacks standing grant for tool(s): "
            f"{', '.join(sorted(disallowed))}."
        )
    return None


def default_adapter_registry() -> AdapterRegistry:
    from external_adapters.a2a import A2AEdgeAdapter

    registry = AdapterRegistry()
    registry.register("a2a", A2AEdgeAdapter)
    return registry


__all__ = [
    "AdapterDirection",
    "AdapterProtocol",
    "AdapterRegistry",
    "ExternalPartyAgreement",
    "ExternalTaskRequest",
    "ExternalTaskResult",
    "ExternalTeamAdapter",
    "build_outside_agent_task_request",
    "check_outside_party_standing_access",
    "default_adapter_registry",
    "hash_bearer_token",
]

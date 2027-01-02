"""Phase 7 peer-exchange and nested-delegation validation and helpers (11A.2, 13F).

Provides the single shared validation and builder logic used by:
- Layer 2 (outbound publish gate in ``custom_agents.protocol1_routing``)
- Layer 3 (inbound agent admission in ``custom_agents.protocol1_routing``)
- Team services custody admission (``team_services.custody``)

Enforces every Phase 7 safety invariant:
1. Peer exchanges (``same_type_peers``, ``all_peers``) stay within one ``root_task_id``,
   carry a verified ``peer_edge``, only allow ``input`` or ``coordination`` question
   purposes (never access, budget, scope, setup, help, or outside_help), and under
   ``same_type_peers`` enforce ``sender_agent_type == target_agent_type``.
2. Nested delegation (``nested``) enforces lead-rooted, cycle-free ``nested_chain``,
   ``max_depth``, ``max_children``, ``allowed_agent_types``, and strict non-widening of
   parent ``delegation_limits``.
3. Person-involving needs under ``nested`` always escalate to ``top_lead_from_nested_chain``
   rather than directly to a gateway route.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

PEER_TOPOLOGIES = frozenset({"same_type_peers", "all_peers"})
PEER_QUESTION_PURPOSES = frozenset({"input", "coordination"})
PERSON_ESCALATION_PURPOSES = frozenset({"setup", "scope", "budget", "outside_help"})

MAX_NESTED_DEPTH = 8
MAX_NESTED_CHILDREN = 32


@dataclass(frozen=True)
class DelegationLimits:
    """Bounds set by the team lead (or narrowed by a delegating worker) for nested delegation."""

    max_depth: int
    max_children: int
    allowed_agent_types: Optional[tuple[str, ...]] = None

    @classmethod
    def from_mapping(cls, raw: Optional[Mapping[str, Any]]) -> Optional["DelegationLimits"]:
        if not isinstance(raw, Mapping):
            return None
        raw_depth = raw.get("max_depth")
        raw_children = raw.get("max_children")
        if (
            not isinstance(raw_depth, int)
            or isinstance(raw_depth, bool)
            or not isinstance(raw_children, int)
            or isinstance(raw_children, bool)
        ):
            return None
        max_depth = raw_depth
        max_children = raw_children
        if not (1 <= max_depth <= MAX_NESTED_DEPTH):
            return None
        if not (1 <= max_children <= MAX_NESTED_CHILDREN):
            return None
        raw_types = raw.get("allowed_agent_types")
        allowed: Optional[tuple[str, ...]] = None
        if raw_types is not None:
            if not isinstance(raw_types, list) or not raw_types:
                return None
            cleaned = [str(t).strip() for t in raw_types if isinstance(t, str) and t.strip()]
            if len(cleaned) != len(raw_types) or len(set(cleaned)) != len(cleaned):
                return None
            allowed = tuple(cleaned)
        return cls(max_depth=max_depth, max_children=max_children, allowed_agent_types=allowed)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "max_depth": self.max_depth,
            "max_children": self.max_children,
        }
        if self.allowed_agent_types is not None:
            out["allowed_agent_types"] = list(self.allowed_agent_types)
        return out


@dataclass(frozen=True)
class NestedChainEntry:
    """One ancestor entry in a Protocol 1.3 ``work.nested_chain``."""

    task_id: str
    agent_id: str
    agent_type: str
    agent_role: str  # "lead" | "worker"

    def to_dict(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "agent_role": self.agent_role,
        }


def validate_child_limits(
    parent: DelegationLimits,
    child: Optional[DelegationLimits],
) -> Optional[str]:
    """Ensure a nested worker's child ``delegation_limits`` never widens its parent's bounds."""

    if child is None:
        return None
    if child.max_depth > parent.max_depth:
        return (
            f"Child delegation_limits.max_depth ({child.max_depth}) cannot exceed "
            f"parent max_depth ({parent.max_depth})."
        )
    if child.max_children > parent.max_children:
        return (
            f"Child delegation_limits.max_children ({child.max_children}) cannot exceed "
            f"parent max_children ({parent.max_children})."
        )
    if parent.allowed_agent_types is not None:
        parent_set = set(parent.allowed_agent_types)
        if child.allowed_agent_types is None:
            return "Child delegation_limits cannot remove parent allowed_agent_types restriction."
        extra = sorted(set(child.allowed_agent_types) - parent_set)
        if extra:
            return f"Child delegation_limits.allowed_agent_types cannot add disallowed types: {', '.join(extra)}."
    return None


def narrow_delegation_limits(
    parent: DelegationLimits,
    *,
    requested_max_depth: Optional[int] = None,
    requested_max_children: Optional[int] = None,
    requested_allowed_types: Optional[Sequence[str]] = None,
) -> DelegationLimits:
    """Return narrowed ``DelegationLimits`` bounded strictly within ``parent``."""

    depth = parent.max_depth if requested_max_depth is None else min(parent.max_depth, max(1, int(requested_max_depth)))
    children = (
        parent.max_children
        if requested_max_children is None
        else min(parent.max_children, max(1, int(requested_max_children)))
    )
    if requested_allowed_types is not None:
        req_clean = tuple(dict.fromkeys(str(t).strip() for t in requested_allowed_types if str(t).strip()))
        if parent.allowed_agent_types is not None:
            parent_set = set(parent.allowed_agent_types)
            req_clean = tuple(t for t in req_clean if t in parent_set)
        if not req_clean:
            raise ValueError("Narrowed allowed_agent_types must leave at least one permitted agent type.")
        allowed: Optional[tuple[str, ...]] = req_clean
    else:
        allowed = parent.allowed_agent_types
    return DelegationLimits(max_depth=depth, max_children=children, allowed_agent_types=allowed)


def extend_nested_chain(
    parent_chain: Optional[Sequence[Mapping[str, Any]]],
    *,
    parent_task_id: str,
    parent_agent_id: str,
    parent_agent_type: str,
    parent_agent_role: str,
) -> list[dict[str, str]]:
    """Append the current delegator to ``parent_chain`` for a child ``nested`` task."""

    chain = [
        {
            "task_id": str(entry["task_id"]),
            "agent_id": str(entry["agent_id"]),
            "agent_type": str(entry["agent_type"]),
            "agent_role": str(entry["agent_role"]),
        }
        for entry in (parent_chain or ())
    ]
    chain.append(
        NestedChainEntry(
            task_id=parent_task_id,
            agent_id=parent_agent_id,
            agent_type=parent_agent_type,
            agent_role=parent_agent_role,
        ).to_dict()
    )
    return chain


def top_lead_from_nested_chain(chain: Optional[Sequence[Mapping[str, Any]]]) -> Optional[str]:
    """Return the top team lead's ``agent_id`` from a valid lead-rooted ``nested_chain``."""

    if not chain or not isinstance(chain[0], Mapping):
        return None
    if chain[0].get("agent_role") != "lead":
        return None
    lead_id = str(chain[0].get("agent_id") or "").strip()
    return lead_id or None


def needs_top_lead_escalation(body: Mapping[str, Any]) -> bool:
    """Return True if a ``task.question`` involves the person or team-level scope/budget/outside help."""

    if str(body.get("can_answer") or "").strip() == "person":
        return True
    purpose = body.get("purpose")
    purpose_type = str(purpose.get("type") or "").strip() if isinstance(purpose, Mapping) else ""
    return purpose_type in PERSON_ESCALATION_PURPOSES


def validate_nested_delegation(
    work: Mapping[str, Any],
    *,
    task_id: str,
    issuer_agent: str,
    issuer_role: str,
    target_kind: str,
    target_id: str,
    target_agent_type: Optional[str] = None,
    parent_limits: Optional[DelegationLimits] = None,
    active_children_count: int = 0,
) -> Optional[str]:
    """Validate a Protocol 1.3 ``nested`` delegation ``task.request``; return error string or None."""

    if str(work.get("topology") or "").strip() != "nested":
        return "Nested worker delegation requires work.topology == 'nested'."

    raw_chain = work.get("nested_chain")
    if not isinstance(raw_chain, list) or not raw_chain:
        return "Nested worker delegation requires a non-empty work.nested_chain."

    first = raw_chain[0]
    if not isinstance(first, Mapping) or first.get("agent_role") != "lead":
        return "work.nested_chain must start at the team lead."

    last = raw_chain[-1]
    if not isinstance(last, Mapping) or str(last.get("agent_id") or "").strip() != issuer_agent:
        return "work.nested_chain must end with the delegating issuer agent."
    if issuer_role == "worker" and str(last.get("agent_role") or "").strip() != "worker":
        return "work.nested_chain last entry must record agent_role='worker' for worker delegation."

    parent_task_id = str(work.get("parent_task_id") or "").strip()
    if parent_task_id and str(last.get("task_id") or "").strip() != parent_task_id:
        return "work.nested_chain last entry task_id must match work.parent_task_id."

    seen_tasks: set[str] = set()
    seen_agents: set[str] = set()
    for entry in raw_chain:
        if not isinstance(entry, Mapping):
            return "work.nested_chain contains a malformed entry."
        etid = str(entry.get("task_id") or "").strip()
        eaid = str(entry.get("agent_id") or "").strip()
        if not etid or etid == task_id or etid in seen_tasks:
            return "work.nested_chain contains a duplicate or cyclic task_id."
        seen_tasks.add(etid)
        if not eaid or (target_kind == "agent" and eaid == target_id) or eaid in seen_agents:
            return "work.nested_chain contains a duplicate or cyclic agent_id."
        seen_agents.add(eaid)

    child_limits = DelegationLimits.from_mapping(work.get("delegation_limits"))
    if work.get("delegation_limits") is not None and child_limits is None:
        return "work.delegation_limits is malformed."

    effective_limits = parent_limits or child_limits
    if effective_limits is None:
        return "Nested worker delegation requires valid delegation_limits."

    if parent_limits is not None:
        widen_err = validate_child_limits(parent_limits, child_limits)
        if widen_err is not None:
            return widen_err

    effective_max_depth = (
        min(effective_limits.max_depth, child_limits.max_depth)
        if child_limits is not None
        else effective_limits.max_depth
    )
    if len(raw_chain) > effective_max_depth:
        return (
            f"Nested delegation depth ({len(raw_chain)}) exceeds "
            f"delegation_limits.max_depth ({effective_max_depth})."
        )

    if active_children_count >= effective_limits.max_children:
        return (
            f"Active nested child count ({active_children_count}) reached "
            f"delegation_limits.max_children ({effective_limits.max_children})."
        )

    effective_target_type = target_agent_type or (target_id if target_kind == "pool" else None)
    if (
        effective_limits.allowed_agent_types is not None
        and effective_target_type
        and effective_target_type not in effective_limits.allowed_agent_types
    ):
        return (
            f"Target agent type {effective_target_type!r} is not in "
            f"delegation_limits.allowed_agent_types {list(effective_limits.allowed_agent_types)!r}."
        )

    return None


def validate_peer_exchange(
    *,
    kind: str,
    body: Mapping[str, Any],
    active_topology: str,
    sender_agent_id: str,
    target_agent_id: str,
    expected_root_task_id: Optional[str] = None,
    verified_sender_agent_type: Optional[str] = None,
    verified_target_agent_type: Optional[str] = None,
) -> Optional[str]:
    """Validate a sideways colleague ``task.question`` or ``task.answer``; return error string or None."""

    if kind not in {"task.question", "task.answer"}:
        return f"Kind {kind!r} cannot travel sideways between peers."
    if active_topology not in PEER_TOPOLOGIES:
        return f"Topology {active_topology!r} does not allow sideways peer exchanges."
    if sender_agent_id and target_agent_id and sender_agent_id == target_agent_id:
        return "A peer exchange must target another agent."

    peer_edge = body.get("peer_edge")
    if not isinstance(peer_edge, Mapping):
        return f"Sideways {kind!r} requires body.peer_edge."

    claimed_topo = str(peer_edge.get("topology") or "").strip()
    if claimed_topo != active_topology:
        return (
            f"peer_edge.topology ({claimed_topo!r}) does not match "
            f"active request topology ({active_topology!r})."
        )

    claimed_root = str(peer_edge.get("root_task_id") or "").strip()
    if not claimed_root:
        return "peer_edge.root_task_id is required."
    if expected_root_task_id and claimed_root != expected_root_task_id:
        return (
            f"peer_edge.root_task_id ({claimed_root!r}) does not match "
            f"this request's root_task_id ({expected_root_task_id!r})."
        )

    sender_type = str(peer_edge.get("sender_agent_type") or "").strip()
    target_type = str(peer_edge.get("target_agent_type") or "").strip()
    if not sender_type or not target_type:
        return "peer_edge must name both sender_agent_type and target_agent_type."

    if verified_sender_agent_type and sender_type != verified_sender_agent_type:
        return (
            f"peer_edge.sender_agent_type ({sender_type!r}) does not match "
            f"verified sender type ({verified_sender_agent_type!r})."
        )
    if verified_target_agent_type and target_type != verified_target_agent_type:
        return (
            f"peer_edge.target_agent_type ({target_type!r}) does not match "
            f"verified target type ({verified_target_agent_type!r})."
        )

    if active_topology == "same_type_peers":
        eff_sender = verified_sender_agent_type or sender_type
        eff_target = verified_target_agent_type or target_type
        if eff_sender != eff_target:
            return (
                f"same_type_peers forbids cross-type peer contact "
                f"({eff_sender!r} -> {eff_target!r})."
            )

    if kind == "task.question":
        if str(body.get("can_answer") or "").strip() != "peer":
            return "Sideways task.question must set can_answer='peer'."
        purpose = body.get("purpose")
        purpose_type = str(purpose.get("type") or "").strip() if isinstance(purpose, Mapping) else ""
        if purpose_type not in PEER_QUESTION_PURPOSES:
            return (
                f"Sideways peer questions allow only input or coordination purposes "
                f"(got {purpose_type!r})."
            )

    return None


__all__ = [
    "DelegationLimits",
    "MAX_NESTED_CHILDREN",
    "MAX_NESTED_DEPTH",
    "NestedChainEntry",
    "PEER_QUESTION_PURPOSES",
    "PEER_TOPOLOGIES",
    "PERSON_ESCALATION_PURPOSES",
    "extend_nested_chain",
    "narrow_delegation_limits",
    "needs_top_lead_escalation",
    "top_lead_from_nested_chain",
    "validate_child_limits",
    "validate_nested_delegation",
    "validate_peer_exchange",
]

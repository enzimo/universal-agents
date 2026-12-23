"""Coding workload profile resolution and MemReview scoping for coding specialists.

Determines when an agent uses the ``coding`` workload profile without relying on
loose agent-name substring heuristics:
- An agent definition may declare ``workload_profile: "coding"`` (as the
  built-in ``CodeWritingAgent`` bundle does).
- When constructed directly without a catalog definition, ``CodeWritingAgent``
  defaults to ``coding``.
- Any explicit override (per-agent ``agent_types.<Type>.agent.conversation_compactor
  .options.workload_profile`` in ``instance_config.yaml``,
  ``CONTEXT_COMPACTION_WORKLOAD_PROFILE`` environment variable, a non-default
  team-wide setting such as ``objective``, or a direct ``UniversalAgent``
  constructor argument) takes precedence over auto-selection.
"""

from __future__ import annotations

from typing import Optional

from custom_agents.context_engine.context_profile import (
    CODE_WRITING_AGENT_TYPE as _CODE_WRITING_AGENT_TYPE,
    VALID_DOMAIN_PROFILES,
    normalize_domain_profile,
    resolve_domain_profile,
)

CODE_WRITING_AGENT_TYPE: str = _CODE_WRITING_AGENT_TYPE
VALID_WORKLOAD_PROFILES: frozenset[str] = VALID_DOMAIN_PROFILES


def _normalize_profile(raw: Optional[str]) -> Optional[str]:
    return normalize_domain_profile(raw)


def coding_specialist_reason(
    named_agent_type: Optional[str],
    *,
    is_team_lead: bool = False,
    agent_definition_workload_profile: Optional[str] = None,
) -> Optional[str]:
    """Return why an agent is treated as a coding specialist, or ``None`` if it is not."""
    if is_team_lead:
        return None
    declared = _normalize_profile(agent_definition_workload_profile)
    if declared is not None:
        return "definition_declares_coding" if declared == "coding" else None
    if str(named_agent_type or "").strip() == CODE_WRITING_AGENT_TYPE:
        return "coding_specialist_type"
    return None


def is_coding_specialist(
    named_agent_type: Optional[str],
    *,
    is_team_lead: bool = False,
    agent_definition_workload_profile: Optional[str] = None,
) -> bool:
    """Return True when the agent is a non-lead coding specialist."""
    return (
        coding_specialist_reason(
            named_agent_type,
            is_team_lead=is_team_lead,
            agent_definition_workload_profile=agent_definition_workload_profile,
        )
        is not None
    )


def resolve_effective_workload_profile(
    configured_profile: Optional[str],
    *,
    named_agent_type: Optional[str] = None,
    is_team_lead: bool = False,
    explicit_override: bool = False,
    agent_definition_workload_profile: Optional[str] = None,
) -> str:
    """Resolve the active domain/workload profile (``chat``, ``coding``, ``research``, ``objective``, ``operations``)."""
    return resolve_domain_profile(
        configured_profile,
        named_agent_type=named_agent_type,
        is_team_lead=is_team_lead,
        explicit_override=explicit_override,
        agent_definition_workload_profile=agent_definition_workload_profile,
    ).value


def is_coding_worker_for_memory_review(
    *,
    named_agent_type: Optional[str] = None,
    is_team_lead: bool = False,
    agent_definition_workload_profile: Optional[str] = None,
) -> bool:
    """Return True when turns belong to a non-lead coding specialist and should skip MemReviewAgent.

    Keyed on the agent's specialist identity (``CodeWritingAgent`` or an agent
    definition declaring ``workload_profile: "coding"``), not on a team-wide
    compactor ``workload_profile`` setting, so setting the team compactor to
    ``coding`` never silences memory review for non-coding workers.
    """
    return (
        coding_specialist_reason(
            named_agent_type,
            is_team_lead=is_team_lead,
            agent_definition_workload_profile=agent_definition_workload_profile,
        )
        is not None
    )


__all__ = [
    "CODE_WRITING_AGENT_TYPE",
    "VALID_WORKLOAD_PROFILES",
    "coding_specialist_reason",
    "is_coding_specialist",
    "is_coding_worker_for_memory_review",
    "resolve_effective_workload_profile",
]

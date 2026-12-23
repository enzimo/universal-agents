"""Shared context-profile constants consumed by storage SQL queries and context assembly.

Lives in ``ua_kernel`` (DK) so both ``storage`` (DS) and
``custom_agents.context_engine.context_profile`` (DP2t) derive their filtering
rules from one single source of truth.
"""

from __future__ import annotations

TEAM_LEAD_AGENT_TYPE = "TeamArchitect"
WORKER_CONVERSATION_PREFIX = "worker_conv_"
SYSTEM_AUTOMATION_DELIVERY_MODES: tuple[str, ...] = (
    "cron",
    "heartbeat",
    "memory_review",
    "internal_improvement",
    "knowledge_curation",
    "proactive",
    "scheduled",
    "system",
)

__all__ = [
    "SYSTEM_AUTOMATION_DELIVERY_MODES",
    "TEAM_LEAD_AGENT_TYPE",
    "WORKER_CONVERSATION_PREFIX",
]

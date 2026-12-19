"""Pure resolved telemetry visibility and task lineage value type (DK, CP6d)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TelemetryContext:
    """Resolved verified visibility, ownership, and task lineage for one turn or tool call."""

    visibility_scope: str = "private_unowned"
    owner_canonical_user_id: Optional[str] = None
    team_id: Optional[str] = None
    conversation_id: Optional[str] = None
    top_level_task_id: Optional[str] = None
    task_id: Optional[str] = None
    parent_task_id: Optional[str] = None
    objective_id: Optional[str] = None
    schedule_id: Optional[str] = None
    agent_id: Optional[str] = None
    agent_name: Optional[str] = None
    named_agent_type: Optional[str] = None


__all__ = ["TelemetryContext"]

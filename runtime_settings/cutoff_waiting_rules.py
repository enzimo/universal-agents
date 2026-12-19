"""Pure settings resolvers for cut-off waiting, checkpoints, and deadline actions.

Single canonical home used by ``pending_report_runtime``, ``subtask_watchdog_runtime``,
``protocol1_work``, and ``turn_action_outbox_runtime`` so ``UniversalAgent`` fields
and config/settings dicts agree without routing pure settings resolution through a
runtime port (C65).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from default_values import (
    AGENT_DEFAULTS,
    MAX_CHECKPOINT_INTERVAL_SECONDS,
    MAX_UNREACHABLE_OVERDUE_SECONDS,
    MIN_CHECKPOINT_INTERVAL_SECONDS,
    MIN_UNREACHABLE_OVERDUE_SECONDS,
    VALID_CUTOFF_DEADLINE_ACTIONS,
)


def resolve_cutoff_waiting_settings(agent: Any) -> tuple[int, int, str]:
    """Resolve ``(unreachable_overdue_seconds, checkpoint_interval_seconds, cutoff_deadline_action)`` from ``agent``.

    Single canonical resolver used by both ``subtask_watchdog_runtime`` and
    ``pending_report_runtime`` so ``UniversalAgent`` fields and config/settings dicts agree.
    """

    overdue: Optional[int] = None
    checkpoint: Optional[int] = None
    action: Optional[str] = None
    if agent is not None:
        sources = (
            agent,
            getattr(agent, "config", None),
            getattr(agent, "agent_settings", None),
            getattr(agent, "team_settings", None),
            getattr(agent, "team_config", None),
            getattr(agent, "runtime_settings", None),
        )
        for source in sources:
            if source is None:
                continue
            if isinstance(source, Mapping):
                raw_o = source.get("unreachable_overdue_seconds")
                raw_c = source.get("checkpoint_interval_seconds")
                raw_a = source.get("cutoff_deadline_action")
            else:
                raw_o = getattr(source, "unreachable_overdue_seconds", None)
                raw_c = getattr(source, "checkpoint_interval_seconds", None)
                raw_a = getattr(source, "cutoff_deadline_action", None)
            if overdue is None and isinstance(raw_o, int) and not isinstance(raw_o, bool) and raw_o > 0:
                overdue = max(MIN_UNREACHABLE_OVERDUE_SECONDS, min(int(raw_o), MAX_UNREACHABLE_OVERDUE_SECONDS))
            if checkpoint is None and isinstance(raw_c, int) and not isinstance(raw_c, bool) and raw_c > 0:
                checkpoint = max(MIN_CHECKPOINT_INTERVAL_SECONDS, min(int(raw_c), MAX_CHECKPOINT_INTERVAL_SECONDS))
            if action is None and isinstance(raw_a, str) and raw_a.strip() in VALID_CUTOFF_DEADLINE_ACTIONS:
                action = raw_a.strip()
            if overdue is not None and checkpoint is not None and action is not None:
                break
    return (
        overdue if overdue is not None else int(AGENT_DEFAULTS.unreachable_overdue_seconds.value),
        checkpoint if checkpoint is not None else int(AGENT_DEFAULTS.checkpoint_interval_seconds.value),
        action if action is not None else str(AGENT_DEFAULTS.cutoff_deadline_action.value),
    )


def resolve_checkpoint_interval_seconds(agent: Any, override: Optional[int] = None) -> int:
    """Resolve ``checkpoint_interval_seconds`` clamped to ``[MIN, MAX_CHECKPOINT_INTERVAL_SECONDS]`` (<= 5m)."""

    if isinstance(override, int) and not isinstance(override, bool):
        return max(MIN_CHECKPOINT_INTERVAL_SECONDS, min(MAX_CHECKPOINT_INTERVAL_SECONDS, int(override)))
    return resolve_cutoff_waiting_settings(agent)[1]


def resolve_cutoff_deadline_action(agent: Any, override: Optional[str] = None) -> str:
    """Resolve the team default ``cutoff_deadline_action`` (``partial_result`` | ``continue`` | ``stop``)."""

    if isinstance(override, str) and override.strip() in VALID_CUTOFF_DEADLINE_ACTIONS:
        return override.strip()
    return resolve_cutoff_waiting_settings(agent)[2]


__all__ = [
    "resolve_checkpoint_interval_seconds",
    "resolve_cutoff_deadline_action",
    "resolve_cutoff_waiting_settings",
]

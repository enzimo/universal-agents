"""Pure Objective work session completion error type (DT)."""

from __future__ import annotations

from custom_messages.records.objectives import ObjectiveWorkSession


class ObjectiveWorkCompletionError(RuntimeError):
    """A saved session cannot be finalized safely; preserve its durable work."""

    def __init__(
        self,
        reason: str,
        detail: str,
        session: ObjectiveWorkSession,
        schedule_id: str | None = None,
    ) -> None:
        self.reason = reason
        self.session_id = session.session_id
        self.objective_id = session.objective_id
        self.schedule_id = schedule_id
        super().__init__(
            f"This Objective work session could not be finalized: {detail} "
            "Saved checkpoints were kept. "
            "Review the Objective's work policy and recurring schedule before resuming it."
        )


__all__ = ["ObjectiveWorkCompletionError"]

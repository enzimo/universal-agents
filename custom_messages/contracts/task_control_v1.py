"""Pure owner-scoped task-control command and summary models (DT)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from custom_messages.contracts.control_v1 import (
    RuntimeWorkCancellationReceipt,
    RuntimeWorkSummary,
)
from id_generation import new_id


class FinishedTaskSummary(BaseModel):
    """Summary of one archived finished task returned by task-control inventory queries."""

    task_id: str
    state: str
    problem_statement: str
    owner_agent_id: str | None = None
    owner_agent_name: str | None = None
    finished_at: str | None = None
    answer: str = ""


class TaskControlCommand(BaseModel):
    """An internal task operation on the agent's loop; never a durable message."""

    command_id: str = Field(default_factory=lambda: new_id("task_control"))
    action: Literal["list_tasks", "list_finished_tasks", "remove_task", "purge_tasks"]
    scope: Literal["user"] = "user"
    target_task_id: str | None = None
    inventory_digest: str | None = None
    task_offset: int = Field(default=0, ge=0)
    task_limit: int = Field(default=20, ge=1, le=20)
    reason: str = "Task removal requested by its authenticated owner."
    roots: list[RuntimeWorkSummary] = Field(default_factory=list)
    cancellation_receipts: list[RuntimeWorkCancellationReceipt] = Field(default_factory=list)
    finished_tasks: list[FinishedTaskSummary] = Field(default_factory=list)
    task_total: int = 0
    queued_task_count: int = 0
    current_task_count: int = 0
    success: bool | None = None
    message: str = ""


__all__ = [
    "FinishedTaskSummary",
    "TaskControlCommand",
]

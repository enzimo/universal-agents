"""Saved-work custody types and errors shared across runtime persistence and recovery."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class RuntimeRecoveryConflict(RuntimeError):
    """A source changed or another runtime completed this recovery first."""


class CustodyStore(StrEnum):
    TASK_RUNTIME = "task_runtime"
    DEFERRED_MESSAGES = "deferred_messages"


class RuntimeCustodyLost(RuntimeRecoveryConflict):
    """The saving agent no longer holds its task row or the dispatched message.

    Takeover deletes the previous owner's row atomically with giving the work
    to its new owner. Writes expecting that row are refused before any effect.
    A deferred dispatch also needs its exact message: a newly created row for
    later messages cannot authorize transferred work. Transaction owners decide
    when a complete durable effect may consume that message.
    """

    def __init__(
        self,
        owner_agent_id: str,
        store: CustodyStore,
        *,
        lost_task_ids: tuple[str, ...] = (),
    ) -> None:
        if lost_task_ids:
            detail = f"Saved {store.value} task(s) {list(lost_task_ids)} of {owner_agent_id} now belong to another agent."
        else:
            detail = f"Saved {store.value} of {owner_agent_id} now belongs to another agent."
        super().__init__(detail)
        self.owner_agent_id = owner_agent_id
        self.store = store
        self.lost_task_ids: tuple[str, ...] = tuple(str(tid) for tid in lost_task_ids if tid)


@dataclass(frozen=True)
class DeferredMessageClaim:
    """The exact inbox message a trusted transaction completes."""

    owner_agent_id: str
    message_id: str


def deferred_message_id(item: Any) -> str | None:
    """The message id of one stored deferred envelope."""
    header = item.get("msg_header") if isinstance(item, dict) else None
    value = header.get("message_id") if isinstance(header, dict) else None
    return value if isinstance(value, str) else None

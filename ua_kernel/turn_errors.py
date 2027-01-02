"""Shared turn-lifecycle exceptions (``TurnActionRefused``, ``TurnEnded``, ``ModelReplyUnfinished``).

Why ``TurnActionRefused`` is terminal: the outbox's model recovery runs the task
again with a recovery note, and each such turn records a new action batch. The
recovery limit counts attempts per batch, so it never stopped a refusal that
the next turn's same decision meets again: a task whose final answer the access
workflow refused kept running model turns for as long as the model kept
answering the same way (found 2026-11-16 while fixing the held-answer stop).

What happens: the outbox records the refused action ``failed_terminal``
without automatic retry, model recovery or isolated recovery
(``turn_action_outbox_runtime._schedule_turn_action_recovery``), and the error
ends the turn. Every place that runs a turn's actions ends the task through
``turn_failure_runtime.fail_task_after_turn_error``: the turn runners and the
outbox's retry of an interrupted batch. The task fails, its conversation turn
closes, and its requester reads ``requester_message``.

Raise ``TurnActionRefused`` only when another attempt would meet the same refusal
(``access_workflow_runtime.WorkflowCompletionRefused``).
"""

from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType


class TurnActionRefused(RuntimeError):
    """Trusted code refused this turn action for good; another model turn would meet the same refusal.

    ``str(error)`` is the plain statement kept in records; ``requester_message``
    is what the task's requester reads, the same statement unless a subclass
    adds to it.
    """

    @property
    def requester_message(self) -> str:
        return str(self)


class TurnEnded(RuntimeError):
    """The bound task's model turn ended or was asked to stop (or none runs), so its work did not run to the end."""


_REPLY_FILTERED_MESSAGE = (
    "The model provider's safety filter stopped the reply before it was complete, so the reply was not used. "
    "Rephrase the request and send it again."
)
_REPLY_OUT_OF_ROOM_MESSAGE = (
    "The model ran out of room before its reply was complete, so the reply was not used. "
    "Retry with a smaller request or split it into steps."
)
_REPLY_OUTPUT_LIMIT_MESSAGE = (
    "The model reached its output limit before completing this request. "
    "Please retry with a smaller request or split it into steps."
)
_REPLY_MALFORMED_MESSAGE = (
    "The model's reply was broken, so the reply was not used. Send the request again."
)
OUTPUT_LIMIT_STOP_REASON = "max_tokens"
# The Strands stop reasons of a reply the provider ended early.
UNFINISHED_REPLY_MESSAGES = MappingProxyType({
    "content_filtered": _REPLY_FILTERED_MESSAGE,
    OUTPUT_LIMIT_STOP_REASON: _REPLY_OUTPUT_LIMIT_MESSAGE,
    "guardrail_intervened": _REPLY_FILTERED_MESSAGE,
    "refusal": _REPLY_FILTERED_MESSAGE,
    "model_context_window_exceeded": _REPLY_OUT_OF_ROOM_MESSAGE,
    # Bedrock's own reasons, which Strands passes on as they are.
    "malformed_model_output": _REPLY_MALFORMED_MESSAGE,
    "malformed_tool_use": _REPLY_MALFORMED_MESSAGE,
})


class ModelReplyUnfinished(RuntimeError):
    """The provider stopped the model's reply early (``stop_reason``), so what arrived is not an answer.

    ``str(error)`` is the plain statement the requester reads. It is also how
    the model learns in its next turn that its tool calls were cut off: the
    conversation keeps a failed task's error, while the Strands messages of the
    failed turn are cleared.
    """

    def __init__(self, stop_reason: str, cut_off_tools: Sequence[str] = ()) -> None:
        message = UNFINISHED_REPLY_MESSAGES[stop_reason]
        if cut_off_tools:
            message += f" These tool calls did not run: {', '.join(cut_off_tools)}."
        super().__init__(message)
        self.stop_reason = stop_reason


class TurnActionRecoveryScheduled(RuntimeError):
    """Raised when runtime action execution has been durably paused for recovery."""


class PeerQuestionRetryDeferred(RuntimeError):
    """Raised when a peer-question turn is waiting for its backoff retry deadline."""

    def __init__(self, delay_seconds: float, message: str = "Peer question retry deferred") -> None:
        super().__init__(message)
        self.delay_seconds = max(0.0, float(delay_seconds))


__all__ = [
    "OUTPUT_LIMIT_STOP_REASON",
    "UNFINISHED_REPLY_MESSAGES",
    "ModelReplyUnfinished",
    "PeerQuestionRetryDeferred",
    "TurnActionRecoveryScheduled",
    "TurnActionRefused",
    "TurnEnded",
]

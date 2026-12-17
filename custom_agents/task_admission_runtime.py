"""Report admission failures without waiting for the agent's model execution slot."""

from functools import partial
from typing import Any

from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ProgressState


QUEUE_RECOVERY_MESSAGE = (
    "Open Settings → Tasks to review and remove unwanted tasks or purge waiting and "
    "queued work. Then send your message again."
)


def _admission_status(manager: Any, task_id: str) -> tuple[bool, bool, int]:
    """Read capacity and prior custody on the serialized task operations lane."""
    known = (
        manager.get_task_info(task_id) is not None
        or manager.get_task_from_db(
            task_id,
            owner_agent_id=manager.identity.owner_agent_id,
        )
        is not None
    )
    return known, manager.is_buffer_full(), manager.get_max_queued_top_level_tasks()


async def report_failed_admission(
    agent: Any,
    task: Task,
    header: Any,
    meta: Any,
    *,
    conversation_admitted: bool = False,
) -> None:
    known, full, limit = await agent.task_manager.operations_runtime.run(
        partial(_admission_status, agent.task_manager),
        task.task_id,
    )
    if known:
        return  # A competing delivery already admitted or completed this task.
    message = (
        f"Your message was not queued because the agent's task queue is full ({limit} tasks). "
        if full
        else "Your message could not be queued. "
    )
    agent.logger.warning(
        "Task admission rejected. event=task_admission_rejected task_id=%s capacity_full=%s limit=%s",
        task.task_id,
        full,
        limit,
    )
    message += QUEUE_RECOVERY_MESSAGE
    if conversation_admitted and agent.stores.conversation_store is not None:
        # Context validation created this turn before the final admission check.
        # Do not leave its history claiming acceptance after a capacity race.
        await agent.task_manager.operations_runtime.run(
            agent.stores.conversation_store.update_turn_completion,
            task_id=task.task_id,
            task_status=ProgressState.FAILED.value,
            final_answer_text=message,
            turn_summary_text=message,
        )
    await agent._send_task_error_response(task, header, meta, message)

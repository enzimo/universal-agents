"""Leaf helpers for reading task-history answer files and attaching them to delegated results."""

from __future__ import annotations

import logging
from typing import Any, Protocol

from pydantic import ValidationError

from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.task_v1 import Task, entry_written_by_this_task
from custom_messages.enums import MessageMetaType
from ua_kernel.agent_roles import TaskLookup, TaskQueueStats

logger = logging.getLogger(__name__)

# The task-history event that records the files a task accepted with a
# guidance or an answer, and the ``details`` key holding them (full
# ``UserTaskAttachment`` dumps). Written only by ``task_files_details``.
TASK_FILES_EVENT = "task_files_accepted"
TASK_FILES_KEY = "task_files"
# The ``message_type`` of a files entry for a person's answer to a question
# (``TaskQuery``); guidance and interrupt answers use their steering type.
QUESTION_ANSWER_MESSAGE_TYPE = "question_answer"


class _AnswerFilesTaskManager(TaskLookup, TaskQueueStats, Protocol):
    pass


class _AnswerFilesAgent(Protocol):
    @property
    def task_manager(self) -> _AnswerFilesTaskManager: ...
    @property
    def logger(self) -> logging.Logger: ...


def written_by_this_task(entry: Any, details: dict[str, Any], event: str = TASK_FILES_EVENT) -> bool:
    """An ``event`` entry this task's runtime wrote (``task_files_details``, ``admit_request_files``).

    Delegates to ``entry_written_by_this_task`` so bubbled subtask copies never
    count as this task's own files or not-kept counts.
    """
    return entry_written_by_this_task(entry, details=details, events=event)


def recorded_files(task_id: str, items: Any) -> list[UserTaskAttachment]:
    """The records in one files entry's ``TASK_FILES_KEY`` value; unreadable ones are logged and skipped.

    Only ``task_files_details`` writes them, so an unreadable value is a
    defect worth a warning.
    """
    if items is None:
        return []
    if not isinstance(items, list):
        logger.warning(
            "A task-history file entry was unreadable and was skipped. "
            "event=task_files_entry_unreadable task_id=%s reason=not_a_list",
            task_id,
        )
        return []
    records: list[UserTaskAttachment] = []
    for item in items:
        try:
            records.append(UserTaskAttachment.model_validate(item))
        except ValidationError:
            logger.warning(
                "A task-history file record was unreadable and was skipped. "
                "event=task_files_entry_unreadable task_id=%s attachment_id=%s",
                task_id,
                item.get("attachment_id") if isinstance(item, dict) else None,
            )
    return records


def answer_files(task: Any) -> tuple[UserTaskAttachment, ...]:
    """The files people's answers to the task's questions brought, as kept for it, one per id, in arrival order.

    Read from the files entries this task's runtime wrote for answers
    (``QUESTION_ANSWER_MESSAGE_TYPE``); never its request's files or a
    guidance's. A delegated task's result carries exactly these to the agent
    that delegated it (``answer_files_helpers.result_with_answer_files``).
    """
    unique: dict[str, UserTaskAttachment] = {}
    for entry in list(task.execution_history or []):
        details = getattr(entry, "details", None) or {}
        if written_by_this_task(entry, details) and details.get("message_type") == QUESTION_ANSWER_MESSAGE_TYPE:
            for attachment in recorded_files(task.task_id, details.get(TASK_FILES_KEY)):
                unique.setdefault(attachment.attachment_id, attachment)
    return tuple(unique.values())


async def result_with_answer_files(agent: _AnswerFilesAgent, content: Any, incoming: Any) -> Any:
    """``content`` with the files people's answers brought to the delegated task it is the result of.

    Only for a ``Task`` response to a delegated task (``incoming`` has a
    parent): the team lead's result for a worker's escalation carries the
    files of the person's answers to its questions (``answer_files``), read
    from the task's history when the result is sent, never chosen by the
    model, and nothing else. Any other content is returned unchanged; a
    request's own result goes to the gateway without files.
    """
    if not (
        isinstance(content, Task)
        and content.task_type == MessageMetaType.RESPONSE
        and isinstance(incoming, Task)
        and incoming.parent_task_id is not None
    ):
        return content
    task_manager = agent.task_manager
    task_info = await task_manager.operations_runtime.run(task_manager.get_task_info, incoming.task_id)
    files = list(answer_files(task_info.task)) if task_info is not None else []
    if not files:
        return content
    agent.logger.info(
        "A delegated task's result carries the files a person sent with answers to its questions. "
        "event=delegated_result_answer_files task_id=%s parent_task_id=%s attachment_ids=%s",
        incoming.task_id,
        incoming.parent_task_id,
        ",".join(attachment.attachment_id for attachment in files),
    )
    return content.model_copy(update={"attachments": files})


__all__ = [
    "QUESTION_ANSWER_MESSAGE_TYPE",
    "TASK_FILES_EVENT",
    "TASK_FILES_KEY",
    "answer_files",
    "recorded_files",
    "result_with_answer_files",
    "written_by_this_task",
]

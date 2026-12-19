"""Runtime record/value classes used by TaskManager."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Optional, Sequence

from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskHistoryEntry
from custom_messages.enums import ProgressState
from custom_messages.records.reviews import AfterActionReportReviewBatchRecord, AfterActionReportReviewRecord



def task_answer_text(answer: TaskAnswer | str | None) -> str:
    """The text of a task's answer, given as a structured TaskAnswer or as a string."""

    if isinstance(answer, TaskAnswer):
        return str(answer.answer or "")
    if answer is None:
        return ""
    return str(answer)


class TaskInfo:
    """Helper class to store Task along with its metadata and state.

    ``owner_person_id`` is the person the task verifiably works for, decided
    once when the task is admitted and kept with the task (runtime snapshot
    included); None means work for nobody, or nothing proved a person. It
    comes only from the task's signed context or schedule run identity
    (``access_runtime.verified_meta_person_id`` at admission), never from the
    ``canonical_user_id`` a message's gateway context names. Subtasks and
    tasks the manager makes from another task (plan steps, recovery and
    Objective tasks) inherit their source task's owner. The archived task row,
    Objectives, solution variations, task controls and a person's departure
    all read this one field. Deciding at admission also keeps the owner when
    the signed context later expires (``access_control.identity``).
    """

    def __init__(
        self,
        task: Task,
        header: MessageHeader,
        meta: MessageMeta,
        *,
        owner_person_id: Optional[str],
        protocol1_custody: bool = False,
        protocol1_root_task_id: Optional[str] = None,
        protocol1_origin: Optional[str] = None,
        awaiting_custody: bool = False,
        awaiting_custody_since: Optional[str] = None,
        custody_token: Optional[int] = None,
        custody_sequence: int = 0,
        custody_window: Optional[Mapping[str, Any]] = None,
        takeover_from_agent_id: Optional[str] = None,
        fail_stale_on_custody_confirmed: bool = False,
        received_request_attachments: Optional[Sequence[UserTaskAttachment]] = None,
    ):
        self.task = task
        self.header = header
        self.meta = meta
        self.owner_person_id = owner_person_id
        self.state = ProgressState.ACCEPTED
        self.restored_runtime_updated_at: Optional[str] = None
        self.protocol1_custody: bool = bool(protocol1_custody)
        self.protocol1_root_task_id: Optional[str] = (
            str(protocol1_root_task_id).strip() or None if protocol1_root_task_id is not None else None
        )
        self.protocol1_origin: Optional[str] = (
            str(protocol1_origin).strip() or None if protocol1_origin is not None else None
        )
        self.awaiting_custody: bool = bool(awaiting_custody)
        self.awaiting_custody_since: Optional[str] = awaiting_custody_since
        self.custody_token: Optional[int] = int(custody_token) if custody_token is not None else None
        self.custody_sequence: int = max(0, int(custody_sequence))
        self.custody_window: Optional[dict[str, Any]] = dict(custody_window) if custody_window is not None else None
        self.takeover_from_agent_id: Optional[str] = (
            str(takeover_from_agent_id).strip() or None if takeover_from_agent_id is not None else None
        )
        self.fail_stale_on_custody_confirmed: bool = bool(fail_stale_on_custody_confirmed)
        self.received_request_attachments: Optional[list[UserTaskAttachment]] = (
            list(received_request_attachments) if received_request_attachments is not None else None
        )
        self.needs_takeover_transition: bool = False
        if not self.task.task_state:
            self.task.task_state = []
        self.task.task_state.append((self.state, datetime.now(timezone.utc).isoformat()))
        if not self.task.execution_history:
            self.task.execution_history = []
        self._logger = logging.getLogger(__name__)

    @classmethod
    def from_snapshot(
        cls,
        task: Task,
        header: MessageHeader,
        meta: MessageMeta,
        state: ProgressState,
        owner_person_id: Optional[str],
        restored_runtime_updated_at: Optional[str] = None,
        *,
        protocol1_custody: bool = False,
        protocol1_root_task_id: Optional[str] = None,
        protocol1_origin: Optional[str] = None,
        awaiting_custody: bool = False,
        awaiting_custody_since: Optional[str] = None,
        custody_token: Optional[int] = None,
        custody_sequence: int = 0,
        custody_window: Optional[Mapping[str, Any]] = None,
        takeover_from_agent_id: Optional[str] = None,
        fail_stale_on_custody_confirmed: bool = False,
        received_request_attachments: Optional[Sequence[UserTaskAttachment]] = None,
    ) -> "TaskInfo":
        """Rebuild TaskInfo without mutating the restored task history/state.

        The owner is the one recorded at admission; it is never re-derived
        from the restored message.
        """
        instance = cls.__new__(cls)
        instance.task = task
        instance.header = header
        instance.meta = meta
        instance.owner_person_id = owner_person_id
        instance.state = state
        instance.restored_runtime_updated_at = restored_runtime_updated_at
        instance.protocol1_custody = bool(protocol1_custody)
        instance.protocol1_root_task_id = (
            str(protocol1_root_task_id).strip() or None if protocol1_root_task_id is not None else None
        )
        instance.protocol1_origin = (
            str(protocol1_origin).strip() or None if protocol1_origin is not None else None
        )
        instance.awaiting_custody = bool(awaiting_custody)
        instance.awaiting_custody_since = awaiting_custody_since
        instance.custody_token = int(custody_token) if custody_token is not None else None
        instance.custody_sequence = max(0, int(custody_sequence))
        instance.custody_window = dict(custody_window) if custody_window is not None else None
        instance.takeover_from_agent_id = (
            str(takeover_from_agent_id).strip() or None if takeover_from_agent_id is not None else None
        )
        instance.fail_stale_on_custody_confirmed = bool(fail_stale_on_custody_confirmed)
        instance.received_request_attachments = (
            list(received_request_attachments) if received_request_attachments is not None else None
        )
        instance.needs_takeover_transition = False
        if not instance.task.task_state:
            instance.task.task_state = []
        if not instance.task.execution_history:
            instance.task.execution_history = []
        instance._logger = logging.getLogger(__name__)
        return instance

    def update_state(self, state: ProgressState, timestamp: str):
        """Updates the task state and appends to history."""
        self.state = state
        self.task.task_state.append((state, timestamp))
        self._logger.info(f"Task {self.task.task_id} state updated to {state}")


@dataclass(frozen=True)
class ReportedWorkIdentity:
    """Whom the work an after-action report describes was for.

    Built only from verified identity
    (``custom_agents.after_action_report_identity.reported_work_identity``).
    ``person_id`` None means work for nobody (system work). Reviews and
    batches store it, batches are kept per person, and the scheduled review
    works for that person.
    """

    person_id: Optional[str]


@dataclass
class AfterActionReportRecordResult:
    """Runtime outcome for recording an AfterActionReport."""

    target_task_id: str
    history_entry: Optional[TaskHistoryEntry] = None
    review: Optional[AfterActionReportReviewRecord] = None
    batch: Optional[AfterActionReportReviewBatchRecord] = None
    accepted: bool = False
    stale: bool = False
    schedule_required: bool = False
    reason: Optional[str] = None


@dataclass(frozen=True)
class LeftOutDelegation:
    """A delegated task recovery left out with its parent; its worker should stop.

    Another agent holds or finished the parent and runs it with delegations of
    its own; this one would answer a requester that is gone
    (``orphaned_subtasks.stop_left_out_delegations``).
    """

    parent_task_id: str
    task_info: TaskInfo


@dataclass(frozen=True)
class WaitLogSpec:
    """Logging names for one kind of locally-ended wait (setup run or timed wait)."""

    label: str
    dropped_event: str


@dataclass(frozen=True, slots=True)
class TerminalizationOutcome:
    """Result of a caller-side terminalization call or post-error recovery."""

    terminalized: bool
    archived: bool = False
    custody_lost: bool = False
    aar_batches: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ReworkMarker:
    """Dependent parts of a task marked for rework when an assumption is corrected (11A.10)."""

    assumption_id: str
    affects: tuple[str, ...]
    correction_text: str
    marked_at: str
    steer_id: Optional[str] = None
    resolved: bool = False


@dataclass(frozen=True)
class HopelessTimedWaitFailure:
    """Outcome of failing a WAITING timed wait whose resume time outlasts a shutdown deadline."""

    task_info: Any
    resume_at: str
    message: str
    pending_subtasks: tuple[Any, ...] = ()


@dataclass(frozen=True)
class TimedWaitDecision:
    """Decision for one timed-wait interrupt, separated from the write and post-WAITING effects."""

    action: Literal["record", "restore", "defer", "refuse", "skip"]
    task_id: str
    interrupt_id: str
    record: dict[str, Any] | None = None
    history_details: dict[str, Any] | None = None
    refusal: str | None = None


"""The requester's view of the tasks it delegated: published, taken, ended.

Delegated tasks wait in their worker type's shared queue until a free worker
takes one (ADR-019). Nothing probes a task while it waits: the queue holds it.
When a worker admits a task it sends ``DelegatedTaskClaimedV1`` to the
requester, which records the holder (``storage.delegated_task_repository``) and
from then on checks only that worker. Before 2026-10-04 the requester probed the
worker *type*: a task waiting behind another one was "unknown" to its worker and
was marked failed, and an idle worker's "unknown" reply could fail a task
another worker was running.

The same record drives:

- stops: a stop for a delegated task goes to the worker holding it, and a task
  no worker has taken yet is withdrawn from the queue. Stops used to be
  published into the shared queue, where whichever worker took the message
  was usually not the one holding the task;
- automatic retry: a task taken over by another worker (its worker died or lost
  its launch lease) counts one move; after
  ``agent.worker_pools.max_retries_after_worker_loss`` moves the task fails as
  ``worker_lost`` and its requester decides what to do. A worker whose process
  runs another message contract hands its tasks back without any fault
  (``custom_agents.contract_drain``): the lead saves each hand-back, with its
  cause, in the team's database before it sends the task out again, so the
  requester reads it when the next worker's claim arrives, records the move and
  does not count it;
- inspection, progress notes and the worker pool controller.

All functions are trusted runtime code; none needs a model turn or the
execution slot.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Optional, Sequence

from id_generation import new_id

from custom_messages.contracts.delegated_work_v1 import (
    DelegatedTaskClaimedV1,
    TaskFailureCategory,
    TaskFailureV1,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.enums import (
    ProgressState,
    RequesterType,
    TaskHistoryImportance,
    TaskHistoryType,
)
from storage.delegated_task_repository import (
    DELEGATED_CANCELLED,
    DELEGATED_FAILED,
    DELEGATED_FINISHED,
    DELEGATED_FINISHED_PARTIALLY,
    OPEN_DELEGATED_STATUSES,
    DelegatedTaskRecordV1,
    DelegatedTaskRepository,
    DelegationWaitV1,
)

logger = logging.getLogger(__name__)

TASK_ALREADY_ENDED_REASON = (
    "The request that delegated this task no longer needs it, so this work was stopped."
)
NEVER_PUBLISHED_REASON = (
    "This delegated task could not be sent to a worker, so it was stopped. "
    "The request continues without it."
)
_OPEN_SUBTASK_STATES = frozenset({
    ProgressState.ACCEPTED,
    ProgressState.IN_PROGRESS,
    ProgressState.WAITING,
    ProgressState.PAUSED,
    ProgressState.RETRYING,
    ProgressState.UNDEFINED,
    ProgressState.NOT_STARTED,
})
_TERMINAL_TO_STATUS = {
    ProgressState.COMPLETED: DELEGATED_FINISHED,
    ProgressState.PARTIAL: DELEGATED_FINISHED_PARTIALLY,
    ProgressState.FAILED: DELEGATED_FAILED,
    ProgressState.CANCELLED: DELEGATED_CANCELLED,
    ProgressState.ABANDONED: DELEGATED_CANCELLED,
}


def delegated_tasks(agent: Any) -> DelegatedTaskRepository:
    """This agent's repository for delegated-task records (created once)."""

    repository = getattr(agent, "_delegated_task_repository", None)
    if repository is None:
        repository = DelegatedTaskRepository(agent.task_manager.storage_settings)
        agent._delegated_task_repository = repository
    return repository


# -- publication (requester) ------------------------------------------------------


def record_publication(
    agent: Any,
    *,
    subtask_id: str,
    parent_task_id: str,
    named_agent_type: Optional[str],
    target_agent_name: Optional[str],
    publish_sequence: Optional[int],
) -> DelegatedTaskRecordV1:
    """Record a delegated task before it is published. Runs on the task lane.

    The publish call returns after the stream stored the task, and a free
    worker may already have taken it and sent its claim by then; the record
    must exist first so that claim is never overwritten (see
    ``DelegatedTaskRepository.record_published``). ``record_publish_sequence``
    adds the stream sequence afterwards.
    """

    manager = agent.task_manager
    root = manager.runtime_operations_coordinator.resolve_root_task_id(parent_task_id) or parent_task_id
    return delegated_tasks(agent).record_published(
        team_id=str(agent.team_id),
        task_id=subtask_id,
        parent_task_id=parent_task_id,
        root_task_id=root,
        requester_agent_id=str(agent.id),
        named_agent_type=named_agent_type,
        target_agent_name=target_agent_name,
        publish_sequence=publish_sequence,
    )


def record_publish_sequence(agent: Any, *, subtask_id: str, publish_sequence: Optional[int]) -> None:
    """Store the stream sequence of a published delegated task (to withdraw it). Task lane."""

    delegated_tasks(agent).set_publish_sequence(
        team_id=str(agent.team_id), task_id=subtask_id, publish_sequence=publish_sequence
    )


def delegation_holder(agent: Any, subtask_id: str) -> Optional[str]:
    """The worker that claimed a delegated task, or None while no worker holds it. Task lane."""

    record = delegated_tasks(agent).get(str(agent.team_id), subtask_id)
    return record.holder_agent_id if record is not None else None


def pending_delegation_parents(agent: Any) -> set[str]:
    """Parents this runtime still waits for, independent of its agent id before recovery. Task lane."""

    manager = agent.task_manager
    return {
        parent for subtask in manager.get_pending_subtasks()
        if (parent := manager.get_parent_task_id(subtask.task.task_id))
    }


def open_delegations_for_owned_parents(agent: Any) -> tuple[DelegatedTaskRecordV1, ...]:
    """Read the current runtime's pending work by parent, never by a previous requester's id. Task lane."""

    return delegated_tasks(agent).list_open_for_parents(str(agent.team_id), pending_delegation_parents(agent))


def waits_for_owned_parents(agent: Any) -> tuple[DelegationWaitV1, ...]:
    """The waits (check-back times, last progress) of the parents this runtime waits for. Task lane."""

    return delegated_tasks(agent).waits_for_parents(str(agent.team_id), pending_delegation_parents(agent))


def current_holders(agent: Any, parent_task_id: str, subtask_ids: Sequence[str]) -> dict[str, str]:
    """The worker holding each of these delegated subtasks now, by subtask id. Task lane.

    Team-wide task custody first: it names the agent whose saved work holds the
    subtask, also before that worker's claim reached this requester and after a
    takeover whose claim is not recorded yet. Then, for subtasks custody does not
    name, the parent's delegated-task records looked up by team and parent, whoever
    wrote them: a lead restarted with a new id still finds the records its earlier
    self wrote (``requester_agent_id`` is that old id). A subtask no worker holds is
    left out. Raises when either store cannot be read.
    """

    team_id = str(agent.team_id)
    wanted = list(dict.fromkeys(subtask_ids))
    custody = agent.task_manager.runtime_state_store.get_task_custody(team_id, wanted)
    holders = {task_id: row.holder_agent_id for task_id, row in custody.items() if row.holder_agent_id}
    if len(holders) < len(wanted):
        for record in delegated_tasks(agent).list_for_parent(team_id, parent_task_id):
            if record.task_id in wanted and record.task_id not in holders and record.holder_agent_id:
                holders[record.task_id] = record.holder_agent_id
    return holders


class DelegatedTaskClaimPending(RuntimeError):
    """Keep a result in broker custody until its worker's claim can be recorded."""


def _persisted_result_holder(agent: Any, task_id: str, parent_id: str | None) -> tuple[bool, str | None]:
    """Read active custody first, then the archive written before custody release.

    These are the same lifecycle records admission uses. A lost or delayed
    claim must not discard a result, and an old claim cannot overrule takeover.
    """
    manager = agent.task_manager
    custody = manager.runtime_state_store.get_task_custody(str(agent.team_id), [task_id]).get(task_id)
    if custody is not None:
        return True, custody.holder_agent_id
    storage_settings = getattr(manager, "storage_settings", None)
    if storage_settings is not None:
        from storage.team_custody_repository import TeamCustodyRepository

        team_custody = TeamCustodyRepository(storage_settings).get(str(agent.team_id), task_id)
        if team_custody is not None and team_custody.holder_agent_id:
            return True, team_custody.holder_agent_id
    archived = manager.get_task_from_db(task_id, include_all_agents=True)
    if archived is not None:
        matches = (
            archived["team_id"] == agent.team_id
            and archived["main_task"].parent_task_id == parent_id
        )
        return True, archived["owner_agent_id"] if matches else None
    return False, None


def task_response_matches_holder(
    agent: Any, task_info: Any, response: Any, sender_id: Optional[str]
) -> bool:
    """Check reply linkage and the recorded recipient before a result changes state.

    Active custody and the completed archive prove admitted work's holder.
    A rejection before admission has only its recorded claim. A claim still
    awaiting processing retains the result for transport retry.
    """

    record = delegated_tasks(agent).get(str(agent.team_id), response.task_id)
    claimed_sender = record.holder_agent_id if record is not None else None
    expected_parent = task_info.task.parent_task_id
    persisted, expected_sender = _persisted_result_holder(agent, response.task_id, expected_parent)
    if not persisted:
        expected_sender = claimed_sender
    if not persisted and record is None:
        recipient_name = getattr(task_info.meta, "to_agent_name", None)
        expected_sender = agent.runtime_housekeeping.agent_id_by_name.get(
            recipient_name
        )
    if (
        not persisted and record is not None and not expected_sender
        and sender_id and expected_parent == response.parent_task_id
    ):
        agent.logger.warning(
            "Retained a delegated result until its worker claim is recorded. "
            "event=delegated_task_result_waiting_for_claim agent_id=%s task_id=%s sender=%s",
            agent.id, response.task_id, sender_id,
        )
        raise DelegatedTaskClaimPending(response.task_id)
    if (
        expected_parent == response.parent_task_id
        and expected_sender
        and expected_sender == sender_id
    ):
        if persisted and claimed_sender != expected_sender:
            agent.logger.warning(
                "Verified a result using task custody while its admission claim was missing or delayed. "
                "event=delegated_task_claim_missing_at_result agent_id=%s task_id=%s sender=%s recorded_holder=%s",
                agent.id, response.task_id, sender_id, claimed_sender,
            )
        return True
    agent.logger.warning(
        "Ignored a delegated result whose sender or parent does not match the held task. "
        "event=delegated_task_response_rejected agent_id=%s task_id=%s sender=%s "
        "expected_sender=%s parent_task_id=%s expected_parent_task_id=%s",
        agent.id,
        response.task_id,
        sender_id,
        expected_sender,
        response.parent_task_id,
        expected_parent,
    )
    return False


def record_check_back(agent: Any, *, parent_task_id: str, minutes: float) -> None:
    """Remember when the requester's model wants to look at this request again.

    Runs on the task lane. The requester's runtime wakes the parent task at
    that time with the counts so far (``delegation_wake``), even when delegated
    tasks are still running.
    """

    at = datetime.now(timezone.utc) + timedelta(minutes=float(minutes))
    delegated_tasks(agent).set_check_back(
        team_id=str(agent.team_id),
        parent_task_id=parent_task_id,
        requester_agent_id=str(agent.id),
        at=at,
    )


def register_delegated_task_endings(agent: Any) -> None:
    """Close a delegated task's record when its local subtask record ends.

    A task-terminal callback (``TaskManager.add_task_terminal_callback``): it
    runs after the state change is saved, on the task lane, for every path that
    ends a subtask (a worker's result, a timeout, a stop, a parent ending).
    """

    callback = getattr(agent, "_delegated_task_end_callback", None)
    if callback is None:

        def callback(task_id: str, state: Any, timestamp: str) -> None:
            manager = agent.task_manager
            if task_id not in manager.task_state.subtask_to_parent_map:
                return
            status = _TERMINAL_TO_STATUS.get(state)
            if status is None:
                return
            info = manager.get_task_info(task_id)
            failure = getattr(getattr(info, "task", None), "failure", None)
            delegated_tasks(agent).mark_closed(
                team_id=str(agent.team_id),
                task_id=task_id,
                status=status,
                failure_category=getattr(getattr(failure, "category", None), "value", None),
            )

        def archive_callback(parent_task_id: str, _status: str) -> None:
            manager = agent.task_manager
            team_id = getattr(agent, "team_id", None)
            if not team_id or getattr(manager, "storage_settings", None) is None:
                return
            repo = delegated_tasks(agent)
            open_records = repo.list_open_for_parents(str(team_id), (parent_task_id,))
            for record in open_records:
                if record.status not in OPEN_DELEGATED_STATUSES:
                    continue
                subtask_info = manager.get_task_info(record.task_id)
                subtask_state = getattr(subtask_info, "state", None) if subtask_info is not None else None
                mapped = (
                    _TERMINAL_TO_STATUS.get(subtask_state)
                    if isinstance(subtask_state, ProgressState)
                    else None
                )
                closing_status = mapped or DELEGATED_CANCELLED
                failure = getattr(getattr(subtask_info, "task", None), "failure", None)
                repo.mark_closed(
                    team_id=str(team_id),
                    task_id=record.task_id,
                    status=closing_status,
                    failure_category=getattr(getattr(failure, "category", None), "value", None),
                )

        setattr(callback, "_archive_callback", archive_callback)
        agent._delegated_task_end_callback = callback
    agent.task_manager.add_task_terminal_callback(callback)
    archive_cb = getattr(callback, "_archive_callback", None)
    if callable(archive_cb):
        from storage.task_manager_ports import add_task_archive_callback

        add_task_archive_callback(agent.task_manager, archive_cb)


@dataclass(frozen=True)
class UnpublishedDelegationOutcome:
    """What ``end_unpublished_delegation`` did with a delegation the outbox gave up publishing."""

    ended: bool = False
    # A worker holds the task: the publish went through and only its acknowledgement was lost.
    claimed_by: Optional[str] = None


def end_unpublished_delegation(
    agent: Any, *, subtask_id: str, parent_task_id: str, error: str
) -> UnpublishedDelegationOutcome:
    """Fail a delegated task whose publication was given up, unless a worker holds it.

    Runs on the task lane when the delegation's outbox action leaves automatic
    retry (model recovery, isolated recovery or a terminal failure) without
    having published. Its record was written before publishing, so without
    this it stayed "queued" for ever: the watchdog does not check queued
    tasks, and the parent's answer waited on it (2026-10-17). A record with a
    holder shows the publish reached NATS and a worker took the task, so it is
    left running and reported as claimed. Otherwise the cancellation record
    makes a worker refuse the task if the publish did reach NATS after all,
    and the delegated record is closed as failed. The parent is not resumed
    here: the outbox recovery that follows runs its next turn.
    """

    manager = agent.task_manager
    holder = delegation_holder(agent, subtask_id)
    if holder:
        return UnpublishedDelegationOutcome(claimed_by=holder)
    now = datetime.now(timezone.utc).isoformat()
    if manager.identity.team_id:
        manager.record_execution_graph_cancelled(
            root_task_id=subtask_id,
            task_ids=[subtask_id],
            canonical_user_id=None,
            command_id=f"delegation_not_published:{subtask_id}",
            reason=NEVER_PUBLISHED_REASON,
            cancelled_at=now,
        )
    if not manager.runtime_operations_coordinator.try_transition_task_state(
        subtask_id,
        allowed_from=set(_OPEN_SUBTASK_STATES),
        to_state=ProgressState.FAILED,
        timestamp=now,
        reason=NEVER_PUBLISHED_REASON,
        source="delegation_not_published",
    ):
        return UnpublishedDelegationOutcome()
    from custom_messages.records.task_results import TaskResultUpdate

    info = manager.get_task_info(subtask_id)
    errors = list(getattr(getattr(info, "task", None), "errors", None) or [])
    manager.update_task_result(subtask_id, TaskResultUpdate(errors=[*errors, NEVER_PUBLISHED_REASON]))
    manager.bubble_subtask_result(parent_task_id, subtask_id)
    delegated_tasks(agent).mark_closed(
        team_id=str(agent.team_id), task_id=subtask_id, status=DELEGATED_FAILED
    )
    manager.append_history_entry(
        parent_task_id,
        f"Delegated task {subtask_id} could not be sent to a worker and was stopped.",
        entry_type=TaskHistoryType.SUBTASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=now,
        related_task_id=subtask_id,
        details={"event": "delegated_task_never_published", "error": error},
    )
    return UnpublishedDelegationOutcome(ended=True)


# -- claims (worker) ---------------------------------------------------------------


async def send_task_claim(
    agent: Any,
    *,
    task_id: str,
    parent_task_id: Optional[str],
    header: Any,
    meta: Any,
    recovered: bool = False,
    required: bool = False,
    routing_key: Optional[str] = None,
) -> bool:
    """Tell a delegated task's requester that this worker holds it.

    Only for delegated work whose requester is another agent and expects a
    response; the claim goes to the task's reply route.
    """

    route = routing_key or getattr(header, "response_routing_key", None)
    if (
        not parent_task_id
        or not route
        or route == agent.id
        or getattr(meta, "manager_escalation", None) is not None
        or getattr(meta, "requester_type", None) != RequesterType.AGENT_REQUESTER
        or not getattr(meta, "is_response_requested", True)
    ):
        return False
    claim = DelegatedTaskClaimedV1(
        # Each admission is a new event, even if this worker held the task
        # earlier. Reusing a task/worker key suppresses real moves in JetStream.
        claim_id=new_id("claim"),
        team_id=str(agent.team_id),
        task_id=task_id,
        parent_task_id=parent_task_id,
        worker_agent_id=str(agent.id),
        worker_agent_name=getattr(agent, "name", None),
        worker_named_agent_type=getattr(agent, "named_agent_type", None),
        claimed_at_utc=datetime.now(timezone.utc),
        recovered=recovered,
    )
    envelope = MessageEnvelope(
        msg_content=claim,
        msg_header=MessageHeader(
            from_agent_id=agent.id,
            to_routing_path=route,
            response_routing_key=agent.id,
            idempotency_key=claim.claim_id,
            agent_signature="",
        ),
        msg_meta=MessageMeta(
            from_agent_name=getattr(agent, "name", None),
            msg_correlation_id=getattr(meta, "msg_correlation_id", None),
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
        ),
    )
    try:
        from custom_agents.protocol1_work import send_agent_outbound

        await send_agent_outbound(agent, message=envelope, routing_key=route)
    except Exception:
        # Admitted work has transactional custody even if its announcement
        # fails. A pre-admission rejection has no such record: its claim must
        # publish first or the original delivery must retry.
        agent.logger.warning(
            "Could not tell the requester which worker holds its task. "
            "event=delegated_task_claim_send_failed agent_id=%s task_id=%s route=%s",
            agent.id,
            task_id,
            route,
            exc_info=True,
        )
        if required:
            raise
        return False
    agent.logger.info(
        "Told the requester this worker holds its task. event=delegated_task_claim_sent "
        "agent_id=%s task_id=%s parent_task_id=%s recovered=%s",
        agent.id,
        task_id,
        parent_task_id,
        recovered,
    )
    return True


async def report_held_delegated_tasks(agent: Any) -> int:
    """After a restart or takeover, claim every delegated task this worker holds."""

    manager = agent.task_manager
    infos = await manager.operations_runtime.run(manager.get_locally_executable_task_infos)
    sent = 0
    for info in infos:
        if manager.is_terminal_state(info.state) or not info.task.parent_task_id:
            continue
        if getattr(info.meta, "manager_escalation", None) is not None:
            # Synthetic lead turns admitted from protocol 1 task.report / task.question have no
            # team_services task.request custody row and must never emit task.claimed (C31).
            continue
        if getattr(info, "protocol1_custody", False) and getattr(info, "awaiting_custody", False):
            # Protocol1CustodyCoordinator.rearm_awaiting_tasks_on_startup handles awaiting tasks
            # (emitting recovered task.claimed only when remaining ack_wait > 0, else timing out).
            continue
        if await send_task_claim(
            agent,
            task_id=info.task.task_id,
            parent_task_id=info.task.parent_task_id,
            header=info.header,
            meta=info.meta,
            recovered=True,
        ):
            sent += 1
    return sent


async def send_rejection_claim(
    agent: Any, *, task: Any, header: Any, meta: Any, routing_key: str,
) -> None:
    """Announce only unadmitted errors; saved failures already prove their holder."""
    if (
        not task.parent_task_id
        or getattr(meta, "manager_escalation", None) is not None
        or getattr(meta, "requester_type", None) != RequesterType.AGENT_REQUESTER
    ):
        return
    persisted, _ = await agent.task_manager.operations_runtime.run(
        partial(_persisted_result_holder, agent), task.task_id, task.parent_task_id,
    )
    if not persisted:
        await send_task_claim(
            agent, task_id=task.task_id, parent_task_id=task.parent_task_id,
            header=header, meta=meta, required=True, routing_key=routing_key,
        )


# -- claims (requester) ------------------------------------------------------------


async def send_worker_stop(
    agent: Any,
    *,
    worker_agent_id: Optional[str],
    task_id: str,
    reason: str,
    stop_id: Optional[str] = None,
    cascade_to_subtasks: bool = True,
) -> None:
    """Send a signed protocol 1 ``task.stop`` to the worker holding ``task_id`` (with ``work.team`` copy) or directly to ``work.team``."""

    from custom_agents.protocol1_control_work import send_protocol1_task_stop

    await send_protocol1_task_stop(
        agent,
        task_id=task_id,
        reason=reason,
        holder_agent_id=worker_agent_id,
        stop_id=stop_id,
        cascade_to_subtasks=cascade_to_subtasks,
    )


def max_retries_after_worker_loss(agent: Any) -> int:
    from custom_agents.worker_pool_settings import current_worker_pool_settings

    return current_worker_pool_settings(agent).max_retries_after_worker_loss


async def handle_delegated_task_claimed(
    agent: Any,
    *,
    claim: DelegatedTaskClaimedV1,
    msg_header: Any,
    msg_meta: Any,
) -> None:
    """Record which worker holds a task this agent delegated."""

    _ = msg_meta
    if claim.team_id != agent.team_id or msg_header.from_agent_id != claim.worker_agent_id:
        agent.logger.warning(
            "Ignored a task claim whose sender is not the claiming worker. "
            "event=delegated_task_claim_rejected agent_id=%s task_id=%s sender=%s worker=%s",
            agent.id,
            claim.task_id,
            msg_header.from_agent_id,
            claim.worker_agent_id,
        )
        return
    manager = agent.task_manager
    run = manager.operations_runtime.run
    subtask = await run(manager.get_task_info, claim.task_id)
    parent_id = await run(manager.get_parent_task_id, claim.task_id) if subtask else None
    if subtask is None or parent_id != claim.parent_task_id:
        from custom_agents.orphaned_subtasks import stop_report_for_ended_parent

        await stop_report_for_ended_parent(
            agent,
            parent_task_id=claim.parent_task_id,
            child_task_id=claim.task_id,
            msg_header=msg_header,
        )
        return
    from custom_messages.enums import is_subtask_terminal_state

    if is_subtask_terminal_state(subtask.state) or await run(
        manager.is_execution_cancelled, claim.task_id
    ):
        await send_worker_stop(
            agent,
            worker_agent_id=claim.worker_agent_id,
            task_id=claim.task_id,
            reason=TASK_ALREADY_ENDED_REASON,
        )
        agent.logger.warning(
            "A worker took a delegated task that already ended; told it to stop. "
            "event=delegated_task_claim_after_end agent_id=%s task_id=%s worker_agent_id=%s state=%s",
            agent.id,
            claim.task_id,
            claim.worker_agent_id,
            subtask.state.value,
        )
        return
    repository = delegated_tasks(agent)
    persisted, holder = await run(partial(_persisted_result_holder, agent), claim.task_id, claim.parent_task_id)
    if persisted and holder != claim.worker_agent_id:
        agent.logger.warning(
            "Ignored a claim from a worker that no longer holds this task. "
            "event=delegated_task_claim_custody_rejected agent_id=%s task_id=%s sender=%s holder=%s",
            agent.id, claim.task_id, claim.worker_agent_id, holder,
        )
        return
    handed_over_by = await run(partial(_handed_over_without_fault, agent), claim.task_id)
    outcome = await run(
        partial(
            repository.record_claim,
            team_id=str(agent.team_id),
            task_id=claim.task_id,
            worker_agent_id=claim.worker_agent_id,
            worker_agent_name=claim.worker_agent_name,
            claimed_at=claim.claimed_at_utc,
            handed_over_by=handed_over_by,
        )
    )
    if outcome.record is None:
        agent.logger.warning(
            "A delegated task had no publication record; recording it now. "
            "event=delegated_task_record_missing agent_id=%s task_id=%s",
            agent.id,
            claim.task_id,
        )
        await run(
            partial(
                record_publication,
                agent,
                subtask_id=claim.task_id,
                parent_task_id=claim.parent_task_id,
                named_agent_type=claim.worker_named_agent_type,
                target_agent_name=None,
                publish_sequence=None,
            )
        )
        outcome = await run(
            partial(
                repository.record_claim,
                team_id=str(agent.team_id),
                task_id=claim.task_id,
                worker_agent_id=claim.worker_agent_id,
                worker_agent_name=claim.worker_agent_name,
                claimed_at=claim.claimed_at_utc,
            )
        )
    record = outcome.record
    if record is None:
        return
    await _record_claim_history(agent, claim, record, moved=outcome.moved, handed_over=outcome.handed_over)
    if outcome.moved and not outcome.handed_over and record.interruptions > max_retries_after_worker_loss(agent):
        await fail_after_worker_losses(agent, subtask_id=claim.task_id, record=record)


def _handed_over_without_fault(agent: Any, task_id: str) -> frozenset[str]:
    """The workers that handed this task back because their process runs another message contract.

    The lead saves every hand-back with its cause before it sends the task out again
    (``custom_agents.worker_handback_runtime``), in the team's database, which every agent
    of the team uses; so a hand-back is saved before the next worker can claim the task.
    """

    from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_LEASE_LOST
    from storage.worker_handback_repository import WorkerHandbackRepository

    handbacks = WorkerHandbackRepository(agent.task_manager.storage_settings).list_for_task(str(agent.team_id), task_id)
    return frozenset(item.worker_agent_id for item in handbacks if item.evidence.cause != WIND_DOWN_LEASE_LOST)


async def _record_claim_history(
    agent: Any, claim: DelegatedTaskClaimedV1, record: DelegatedTaskRecordV1, *, moved: bool,
    handed_over: bool = False,
) -> None:
    worker = claim.worker_agent_name or claim.worker_agent_id
    if moved and handed_over:
        summary = (
            f"Delegated task {claim.task_id} moved to worker {worker} after its previous worker handed it "
            "back: that worker's process runs another message contract than its installation, so it takes "
            "no new work. This move does not count toward the retries after a lost worker."
        )
        agent.logger.info(
            "A delegated task moved to another worker after its worker handed it back, as its process runs "
            "another message contract. event=delegated_task_moved agent_id=%s task_id=%s worker_agent_id=%s "
            "handed_over=True moves=%s limit=%s",
            agent.id,
            claim.task_id,
            claim.worker_agent_id,
            record.interruptions,
            max_retries_after_worker_loss(agent),
        )
    elif moved:
        summary = (
            f"Delegated task {claim.task_id} moved to worker {worker} after its previous "
            f"worker was lost ({record.interruptions} time(s))."
        )
        agent.logger.warning(
            "A delegated task moved to another worker. event=delegated_task_moved agent_id=%s "
            "task_id=%s worker_agent_id=%s moves=%s limit=%s",
            agent.id,
            claim.task_id,
            claim.worker_agent_id,
            record.interruptions,
            max_retries_after_worker_loss(agent),
        )
    else:
        summary = f"Worker {worker} took delegated task {claim.task_id}."
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        claim.parent_task_id,
        summary,
        entry_type=TaskHistoryType.SUBTASK_EVENT,
        importance=TaskHistoryImportance.HIGH if moved else TaskHistoryImportance.NORMAL,
        agent_name=claim.worker_agent_name,
        agent_id=claim.worker_agent_id,
        related_task_id=claim.task_id,
        details={
            "event": "delegated_task_moved" if moved else "delegated_task_claimed",
            "worker_agent_id": claim.worker_agent_id,
            "recovered": claim.recovered,
            "moves": record.interruptions,
            "handed_over": handed_over,
        },
    )


async def fail_after_worker_losses(
    agent: Any, *, subtask_id: str, record: DelegatedTaskRecordV1
) -> None:
    """Stop a task that kept losing its workers and let its requester decide."""

    from custom_messages.records.task_results import TaskResultUpdate

    manager = agent.task_manager
    run = manager.operations_runtime.run
    from custom_messages.enums import is_subtask_terminal_state

    subtask = await run(manager.get_task_info, subtask_id)
    if subtask is None or is_subtask_terminal_state(subtask.state):
        return
    limit = max_retries_after_worker_loss(agent)
    message = (
        f"Delegated task {subtask_id} was moved to another worker {record.interruptions} "
        f"times because its worker was lost (automatic retries allow {limit}); it was "
        "stopped so the requester can decide what to do."
    )
    if record.holder_agent_id:
        try:
            await send_worker_stop(
                agent,
                worker_agent_id=record.holder_agent_id,
                task_id=subtask_id,
                reason=message,
            )
        except Exception:
            agent.logger.warning(
                "Could not stop the worker holding a task that kept losing workers. "
                "event=delegated_task_stop_failed agent_id=%s task_id=%s worker_agent_id=%s",
                agent.id,
                subtask_id,
                record.holder_agent_id,
                exc_info=True,
            )
    await run(
        manager.update_task_result,
        subtask_id,
        TaskResultUpdate(
            failure=TaskFailureV1(
                category=TaskFailureCategory.WORKER_LOST, attempts=record.interruptions
            )
        ),
    )
    agent.logger.error(
        "A delegated task kept losing its workers and was stopped. "
        "event=delegated_task_worker_loss_limit agent_id=%s task_id=%s parent_task_id=%s "
        "moves=%s limit=%s holders=%s",
        agent.id,
        subtask_id,
        record.parent_task_id,
        record.interruptions,
        limit,
        ",".join(record.holders),
    )
    from custom_agents._ports import SUBTASK_WATCHDOG_RUNTIME_PORT

    await SUBTASK_WATCHDOG_RUNTIME_PORT.require().fail_subtask_and_reconcile_parent(
        agent,
        parent_task_id=record.parent_task_id,
        subtask_info=subtask,
        error_message=message,
        resume_parent=True,
        synthetic_context=message,
    )
    bridge = agent.protocol1.work_bridge
    if bridge is not None:
        from custom_agents.worker_mediation import cleanup_mediation_for_terminal_subtask

        await cleanup_mediation_for_terminal_subtask(
            bridge=bridge,
            subtask_id=subtask_id,
            reason="request_ended",
            custody_repo=getattr(bridge, "team_custody_repo", None),
        )


# -- stops (requester) -------------------------------------------------------------


def _lookup_stop_target(agent: Any, *, team_id: str, task_id: str) -> tuple[Optional[str], Optional[Any]]:
    """Read authoritative team custody holder and delegated record on the task lane."""

    from custom_agents.protocol1_control_work import get_team_custody_repository

    holder_id: Optional[str] = None
    custody_repo = get_team_custody_repository(agent)
    if custody_repo is not None:
        custody_row = custody_repo.get(team_id, task_id)
        if custody_row is not None and custody_row.holder_agent_id:
            holder_id = custody_row.holder_agent_id
    record = delegated_tasks(agent).get(team_id, task_id)
    if not holder_id and record is not None and record.holder_agent_id:
        holder_id = record.holder_agent_id
    return holder_id, record


async def stop_delegated_task(
    agent: Any, *, parent_task_id: str, subtask_info: Any, reason: str
) -> bool:
    """Stop one delegated task over protocol 1 (``task.stop``, decision 53 / A1).

    - Held by a worker (or addressed to one named worker's mailbox): sends signed ``task.stop``
      to ``work.control.<holder>`` with automatic copy-first to ``work.team``.
    - Unclaimed (pool/queued task with no known holder): sends signed ``task.stop`` directly to
      ``team_services`` (``work.team``) so ``team_services`` withdraws unclaimed ``task.request``
      frames from ``UA1_POOL_WORK_<team>`` / partition streams and answers racing claimants with
      ``custody.moved(reason='withdrawn')``. Requesters never delete directly from work streams.
    """

    task_id = subtask_info.task.task_id
    holder_id, record = await agent.task_manager.operations_runtime.run(
        partial(_lookup_stop_target, agent),
        team_id=str(agent.team_id),
        task_id=task_id,
    )
    if not holder_id:
        named_worker = (getattr(record, "target_agent_name", None) if record else None) or getattr(
            subtask_info.meta, "to_agent_name", None
        )
        mailbox = getattr(subtask_info.header, "to_routing_path", None)
        if named_worker and mailbox:
            holder_id = str(mailbox)

    await send_worker_stop(
        agent,
        worker_agent_id=holder_id,
        task_id=task_id,
        reason=reason,
    )
    if holder_id is None:
        agent.logger.info(
            "Requested team_services withdrawal for an unclaimed delegated task. "
            "event=delegated_task_withdrawal_requested agent_id=%s task_id=%s parent_task_id=%s",
            agent.id,
            task_id,
            parent_task_id,
        )
    return True


__all__ = [
    "NEVER_PUBLISHED_REASON",
    "TASK_ALREADY_ENDED_REASON",
    "UnpublishedDelegationOutcome",
    "delegation_holder",
    "delegated_tasks",
    "end_unpublished_delegation",
    "fail_after_worker_losses",
    "handle_delegated_task_claimed",
    "max_retries_after_worker_loss",
    "record_check_back",
    "record_publication",
    "record_publish_sequence",
    "register_delegated_task_endings",
    "report_held_delegated_tasks",
    "send_task_claim",
    "send_worker_stop",
    "stop_delegated_task",
]

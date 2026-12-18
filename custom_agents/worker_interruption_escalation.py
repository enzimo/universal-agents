"""Stop retrying work that keeps losing its worker, and ask the TeamLead to look.

Each lost launch lease interrupts the run on that worker and the lead sends the
work out again (worker_handback_runtime). If the same work is interrupted
``max_consecutive_interruptions`` times in a row, retrying is not helping. Only
lost leases count: a worker whose process runs another message contract hands
its work back without any fault (``custom_agents.contract_drain``), so its
handbacks are left out of the streak.

- ordinary work is counted per task id; the task is cancelled with the usual
  reply to its requester (a subtask the lead delegated itself fails instead, so
  its parent turn resumes and can decide what to do);
- scheduled work is counted per schedule, across its runs, since the last run
  that finished; the interrupted run is closed and not rerun, while the
  schedule itself is left alone because pausing it is an authorized decision.

The runtime then puts an investigation task on the TeamLead's own queue with the
evidence from every interruption. The TeamLead's instructions tell it to find
the likely cause, tell the owner, and pause the schedule if it judges that best.
Escalation repeats every ``max_consecutive_interruptions`` further interruptions
of an unbroken streak, so a still-failing schedule produces bounded reminders.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, Optional

from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.routing_v1 import (
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    WIND_DOWN_LEASE_LOST,
    WorkerHandbackRecord,
)
from custom_messages.enums import MessageMetaType, RequesterType
from storage.worker_handback_repository import WorkerHandbackRepository

INTERRUPTION_REVIEW_TASK_PREFIX = "interruption_review_"
_MAX_EVIDENCE_ENTRIES = 10


@dataclass(frozen=True)
class InterruptionStreak:
    """Consecutive lost-lease interruptions of one task or one schedule."""

    scope: str  # "task" or "schedule"
    scope_id: str
    count: int
    limit: int
    handbacks: tuple[WorkerHandbackRecord, ...]
    occurrence: Any = None

    @property
    def should_escalate(self) -> bool:
        return self.count >= self.limit and self.count % self.limit == 0


def interruption_streak(
    agent: Any,
    repository: WorkerHandbackRepository,
    handback: WorkerHandbackRecord,
    limit: int,
) -> InterruptionStreak:
    """Count the unbroken streak this interrupted handback belongs to."""

    task_id = handback.handed_back.task_id
    records = getattr(agent.stores.schedule_store, "worker_records", None)
    occurrence = records.for_task(task_id, agent.team_id) if records is not None else None
    if records is None or occurrence is None:
        handbacks = _lost_leases(repository.interrupted_for_tasks(agent.team_id, frozenset({task_id})))
        return InterruptionStreak("task", task_id, len(handbacks), limit, handbacks)
    runs = records.occurrences_for_schedule(occurrence.schedule_id, agent.team_id)
    # Any run that finished (even with an error) ends the streak; superseded or
    # coalesced occurrences did not finish a run of their own.
    finished = [
        _due(run.due_at)
        for run in runs
        if run.state == "finished" and run.coalesced_into_task_id is None
    ]
    reset_at = max(finished, default=None)
    streak_task_ids = frozenset(
        run.task_id for run in runs if reset_at is None or _due(run.due_at) > reset_at
    )
    handbacks = _lost_leases(repository.interrupted_for_tasks(agent.team_id, streak_task_ids))
    return InterruptionStreak(
        "schedule", occurrence.schedule_id, len(handbacks), limit, handbacks, occurrence
    )


def _lost_leases(handbacks: tuple[WorkerHandbackRecord, ...]) -> tuple[WorkerHandbackRecord, ...]:
    """The interruptions that count (module docstring): those of workers that lost their launch lease."""

    return tuple(item for item in handbacks if item.evidence.cause == WIND_DOWN_LEASE_LOST)


def _review_task_id(handback: WorkerHandbackRecord, streak: InterruptionStreak) -> str:
    return INTERRUPTION_REVIEW_TASK_PREFIX + hashlib.sha256(
        f"{streak.scope}\x1f{streak.scope_id}\x1f{handback.handback_id}".encode("utf-8")
    ).hexdigest()[:32]


async def escalate_interruptions(
    agent: Any, handback: WorkerHandbackRecord, streak: InterruptionStreak
) -> str:
    """Stop retrying the interrupted work and give the TeamLead an investigation."""

    # Verify the handed-back task's signed context BEFORE cancelling or superseding
    # anything so a transient revocations_not_current DeferDelivery leaves the task
    # uncancelled and the handback in RECEIVED for the next sweep (C18).
    review_id = _review_task_id(handback, streak)
    review_allowed, verified_identity = await _verify_handed_back_parent_context(
        agent,
        handback.handed_back,
        review_id=review_id,
        streak=streak,
    )
    if review_allowed:
        reason = (
            f"The work was interrupted {streak.count} times in a row because the worker "
            "running it lost its launch lease. The runtime stopped retrying it and asked "
            "the TeamLead to investigate."
        )
    else:
        reason = (
            f"The work was interrupted {streak.count} times in a row because the worker "
            "running it lost its launch lease. The runtime stopped retrying it."
        )
    if streak.scope == "schedule":
        records = agent.stores.schedule_store.worker_records
        await agent.task_manager.operations_runtime.run(
            partial(records.supersede_run, handback.handed_back.task_id, agent.team_id),
            reason="interruption_limit_reached",
        )
    else:
        await _cancel_task(agent, handback, reason)
    review_opened = (
        await _open_investigation(
            agent,
            handback,
            streak,
            preverified=(review_allowed, verified_identity),
        )
        if review_allowed
        else False
    )
    if review_opened:
        agent.logger.error(
            "Work interrupted too many times in a row; stopped retrying and opened a "
            "TeamLead investigation. event=worker_interruption_escalated agent_id=%s "
            "scope=%s scope_id=%s interruptions=%s limit=%s task_id=%s",
            agent.id,
            streak.scope,
            streak.scope_id,
            streak.count,
            streak.limit,
            handback.handed_back.task_id,
        )
    else:
        agent.logger.error(
            "Work interrupted too many times in a row; stopped retrying without opening a "
            "TeamLead investigation because the handed-back task context was rejected. "
            "event=worker_interruption_escalated_without_review agent_id=%s "
            "scope=%s scope_id=%s interruptions=%s limit=%s task_id=%s",
            agent.id,
            streak.scope,
            streak.scope_id,
            streak.count,
            streak.limit,
            handback.handed_back.task_id,
        )
    return reason


async def _cancel_task(agent: Any, handback: WorkerHandbackRecord, reason: str) -> None:
    handed_back = handback.handed_back
    task_id = handed_back.task_id
    manager = agent.task_manager
    parent_id = await manager.operations_runtime.run(manager.get_parent_task_id, task_id)
    subtask = await manager.operations_runtime.run(manager.get_task_info, task_id)
    if parent_id is not None and subtask is not None:
        from custom_agents._ports import SUBTASK_WATCHDOG_RUNTIME_PORT

        # The lead's own delegation: fail it so the parent turn resumes.
        await SUBTASK_WATCHDOG_RUNTIME_PORT.require().fail_subtask_and_reconcile_parent(
            agent,
            parent_task_id=parent_id,
            subtask_info=subtask,
            error_message=reason,
            resume_parent=True,
        )
        return
    now = datetime.now(timezone.utc).isoformat()
    gateway_context = getattr(handed_back.meta, "gateway_context", None)
    # The cancellation record stops a redelivered copy from running again.
    await manager.operations_runtime.run(
        manager.record_execution_graph_cancelled,
        root_task_id=task_id,
        task_ids=[task_id],
        canonical_user_id=getattr(gateway_context, "canonical_user_id", None),
        command_id=f"interruption_limit:{handback.handback_id}",
        reason=reason,
        cancelled_at=now,
    )
    # Custody closure on team_services is performed once by worker_handback_runtime._settle
    # via _close_handback_custody (which sends the single authoritative task.stop, C59).
    await notify_requester_of_escalation(agent, handback, reason)


def _lookup_escalation_custody_row(agent: Any, task_id: str) -> Any:
    """Read the team custody row using the agent's cached repository (runs off the event loop, C61)."""

    from custom_agents.protocol1_control_work import get_team_custody_repository

    custody_repo = get_team_custody_repository(agent)
    if custody_repo is None:
        return None
    return custody_repo.get(str(getattr(agent, "team_id", "")), task_id)


async def _resolve_escalation_notify_target(
    agent: Any, handback: WorkerHandbackRecord
) -> tuple[Optional[str], Optional[str]]:
    """Resolve the gateway/edge notification route and delivery_ref from custody or task metadata (C59/C61).

    Never addresses a ``UserNotification`` (``person.notify``) to an agent id.
    """

    from custom_agents.protocol1_work import (
        _configured_gateway_response_route,
        _is_gateway_outbound_route,
    )

    handed_back = handback.handed_back
    gateway_context = getattr(handed_back.meta, "gateway_context", None)
    delivery_ref: Optional[str] = getattr(gateway_context, "delivery_ref", None)
    has_person = bool(getattr(gateway_context, "canonical_user_id", None))

    row: Any = None
    try:
        row = await asyncio.to_thread(
            _lookup_escalation_custody_row, agent, handed_back.task_id
        )
    except Exception:  # noqa: BLE001 - fall back to header/gateway metadata when store unavailable
        row = None

    if row is not None:
        if row.delivery_ref and not delivery_ref:
            delivery_ref = str(row.delivery_ref)
        if row.person_ref:
            has_person = True
        if row.requester_target == "edge" and row.requester_id:
            return f"edge:{row.requester_id}", delivery_ref
        if not has_person:
            return None, delivery_ref

    header_route = str(getattr(handed_back.header, "response_routing_key", "") or "").strip()
    if header_route and (
        header_route == "gateway" or _is_gateway_outbound_route(agent, header_route)
    ):
        return header_route, delivery_ref

    if has_person:
        bridge = agent.protocol1.work_bridge
        default_edge = str(getattr(bridge, "default_reply_edge", "") or "").strip()
        if default_edge:
            return f"edge:{default_edge}", delivery_ref
        configured = _configured_gateway_response_route(agent)
        if configured:
            return configured, delivery_ref
    return None, delivery_ref


async def notify_requester_of_escalation(
    agent: Any, handback: WorkerHandbackRecord, reason: str
) -> None:
    """Tell the person why the handed-back task was stopped without sending a non-holder task.result."""

    handed_back = handback.handed_back
    routing_key, resolved_delivery_ref = await _resolve_escalation_notify_target(agent, handback)
    if not routing_key:
        agent.logger.info(
            "Skipped escalation UserNotification because task has no person/edge route. "
            "event=worker_interruption_escalation_notify_skipped agent_id=%s task_id=%s handback_id=%s",
            getattr(agent, "id", ""),
            handed_back.task_id,
            handback.handback_id,
        )
        return
    gateway_context = getattr(handed_back.meta, "gateway_context", None)
    if gateway_context is not None:
        ctx_updates: dict[str, Any] = {
            "scheduled_job_id": None,
            "schedule_owner_agent_id": None,
            "heartbeat_source_id": None,
            "task_context": None,
            "schedule_run": None,
            "delivery_mode": "autonomous",
        }
        if resolved_delivery_ref and not getattr(gateway_context, "delivery_ref", None):
            ctx_updates["delivery_ref"] = resolved_delivery_ref
        gateway_context = gateway_context.model_copy(update=ctx_updates)
    correlation_id = f"interruption_escalation:{handback.handback_id}"
    envelope = MessageEnvelope(
        msg_content=UserNotification(
            text=reason,
            urgency="normal",
            reason="worker_interruption_escalated",
            source_task_id=handed_back.task_id,
            source_agent_id=str(getattr(agent, "id", "")),
            source_agent_name=getattr(agent, "name", None),
        ),
        msg_meta=MessageMeta(
            from_agent_name=getattr(agent, "name", None),
            msg_correlation_id=correlation_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
            conversation_id=getattr(handed_back.meta, "conversation_id", None),
            gateway_context=gateway_context,
        ),
        msg_header=MessageHeader(
            from_agent_id=str(getattr(agent, "id", "")),
            to_routing_path=str(routing_key),
            response_routing_key=str(getattr(agent, "id", "")),
            idempotency_key=correlation_id,
        ),
    )
    from custom_agents.protocol1_work import send_agent_outbound

    try:
        await send_agent_outbound(agent, message=envelope, routing_key=str(routing_key))
    except Exception:
        agent.logger.warning(
            "Could not send interruption-escalation notice to requester; custody was still closed. "
            "event=worker_interruption_escalation_notify_failed agent_id=%s task_id=%s handback_id=%s",
            getattr(agent, "id", ""),
            handed_back.task_id,
            handback.handback_id,
            exc_info=True,
        )


async def _verify_handed_back_parent_context(
    agent: Any,
    handed_back: Any,
    *,
    review_id: str,
    streak: InterruptionStreak,
) -> tuple[bool, Any]:
    """Strictly verify a handed-back worker task's signed identity before opening a review.

    Top-level handed-back tasks are checked against their own binding
    (``task_request_access`` for gateway tokens, ``scheduler_request_access`` for
    scheduler tokens/permits). Invalid, expired, or mismatched tokens are refused
    and logged; they are never downgraded to ownerless work or re-signed for another
    person. Transient ``revocations_not_current`` errors defer for retry.
    """

    from access_control.authority_verifier import REFUSAL_REVOCATIONS_NOT_CURRENT
    from ua_kernel.ports.identity import IdentityRejected
    from access_control.ownership import (
        GATEWAY_ISSUER_ROLE,
        OwnershipDecision,
        SCHEDULER_ISSUER_ROLE,
        scheduler_request_access,
        task_request_access,
    )
    from custom_agents.access_runtime import resolve_meta_identity_strict_async

    gw = getattr(handed_back.meta, "gateway_context", None)
    has_signed_identity = bool(
        gw is not None
        and (
            getattr(gw, "task_context", None) is not None
            or getattr(gw, "schedule_run", None) is not None
        )
    )
    if not has_signed_identity:
        return True, None
    stored_at = getattr(handed_back.header, "stored_at", None)
    try:
        identity = await resolve_meta_identity_strict_async(
            agent,
            handed_back.meta,
            valid_at=stored_at,
            reached_at=stored_at,
        )
    except IdentityRejected as exc:
        if exc.code == REFUSAL_REVOCATIONS_NOT_CURRENT:
            from protocol1_durable.durable_receiver import DEFAULT_REVOCATIONS_PAUSE_SECONDS
            from storage.protocol1_durable_types import DeferDelivery

            raise DeferDelivery(
                delay_seconds=DEFAULT_REVOCATIONS_PAUSE_SECONDS,
                reason=exc.code,
                progressive=True,
                max_delay_seconds=30.0,
            ) from exc
        agent.logger.warning(
            "Did not open a worker interruption review because the handed-back task's signed context "
            "did not verify. event=interruption_review_context_rejected agent_id=%s review_task_id=%s "
            "source_task_id=%s scope=%s scope_id=%s reason=%s",
            agent.id,
            review_id,
            handed_back.task_id,
            streak.scope,
            streak.scope_id,
            exc.code or str(exc),
        )
        return False, None
    except (ValueError, RuntimeError) as exc:
        agent.logger.warning(
            "Did not open a worker interruption review because the handed-back task's signed context "
            "did not verify. event=interruption_review_context_rejected agent_id=%s review_task_id=%s "
            "source_task_id=%s scope=%s scope_id=%s reason=%s",
            agent.id,
            review_id,
            handed_back.task_id,
            streak.scope,
            streak.scope_id,
            str(exc) or "invalid_context",
        )
        return False, None
    if identity is None:
        return True, None
    if handed_back.task.parent_task_id is None:
        conversation_id = getattr(handed_back.meta, "conversation_id", None)
        from_permit = bool(getattr(gw, "schedule_run", None) is not None)
        if identity.issuer == GATEWAY_ISSUER_ROLE:
            decision = task_request_access(
                sender=identity,
                task=handed_back.task,
                conversation_id=conversation_id,
            )
        elif identity.issuer == SCHEDULER_ISSUER_ROLE:
            decision = scheduler_request_access(
                sender=identity,
                task_id=handed_back.task.task_id,
                conversation_id=conversation_id,
                from_permit=from_permit,
            )
        else:
            decision = OwnershipDecision(False, "unsupported_context_issuer")
        if not decision.allowed:
            agent.logger.warning(
                "Did not open a worker interruption review because the handed-back task's signed context "
                "does not match that task. event=interruption_review_context_rejected agent_id=%s "
                "review_task_id=%s source_task_id=%s scope=%s scope_id=%s reason=%s issuer=%s",
                agent.id,
                review_id,
                handed_back.task_id,
                streak.scope,
                streak.scope_id,
                decision.reason,
                identity.issuer,
            )
            return False, None
    return True, identity


async def _open_investigation(
    agent: Any,
    handback: WorkerHandbackRecord,
    streak: InterruptionStreak,
    *,
    preverified: Optional[tuple[bool, Any]] = None,
) -> bool:
    handed_back = handback.handed_back
    evidence = _evidence(agent, handback, streak)
    review_id = _review_task_id(handback, streak)
    if preverified is not None:
        allowed, verified_identity = preverified
    else:
        allowed, verified_identity = await _verify_handed_back_parent_context(
            agent,
            handed_back,
            review_id=review_id,
            streak=streak,
        )
    if not allowed:
        return False
    # Open the review as a child task of the handed-back task so a person's verified
    # token stays bound to that person and notifies them directly rather than switching
    # to the maintenance schedule's administrator.
    task = Task(
        task_id=review_id,
        parent_task_id=handed_back.task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=_instructions(streak) + "\n\n" + json.dumps(evidence, indent=2, default=str),
    )
    gateway_context = getattr(handed_back.meta, "gateway_context", None)
    keep_person_identity = bool(
        verified_identity is not None and verified_identity.person_id is not None
    )
    review_gateway_context = None
    if gateway_context is not None:
        existing_schedule_run = getattr(gateway_context, "schedule_run", None)
        if keep_person_identity:
            cleaned_schedule_run = (
                existing_schedule_run.model_copy(update={"conversation_id": None})
                if existing_schedule_run is not None
                else None
            )
            review_gateway_context = gateway_context.model_copy(
                update={
                    "scheduled_job_id": None,
                    "schedule_run": cleaned_schedule_run,
                },
                deep=True,
            )
        else:
            review_gateway_context = gateway_context.model_copy(
                update={
                    "scheduled_job_id": None,
                    "task_context": None,
                    "schedule_run": None,
                },
                deep=True,
            )
    meta = MessageMeta(
        from_agent_name=getattr(agent, "name", None),
        requester_type=RequesterType.AGENT_REQUESTER,
        is_response_requested=False,
        # Same owner and channel for notify_user, but not the user's conversation
        # (the evidence is internal) and not the schedule's job id (the review
        # must not look like a run of that schedule to the overlap guard).
        gateway_context=review_gateway_context,
        manager_escalation=ManagerEscalationContext(
            escalation_type="manager_review",
            source_task_id=handed_back.task_id,
            source_schedule_id=streak.scope_id if streak.scope == "schedule" else None,
            source_agent_id=handback.worker_agent_id,
            source_named_agent_type=handback.worker_named_agent_type,
            original_requester=(
                "worker_schedule" if streak.scope == "schedule" else "worker_task"
            ),
        ),
    )
    if not keep_person_identity:
        # Ownerless/system work has no person to notify; attach the maintenance
        # schedule's administrator owner permit when one is configured.
        from custom_agents.internal_improvement_runtime import internal_improvement_schedule_id
        from custom_agents.task_context_runtime import sign_for_maintenance_owner

        meta = sign_for_maintenance_owner(
            agent,
            meta,
            task_id=review_id,
            maintenance_schedule_id=internal_improvement_schedule_id(str(agent.team_id)),
        )
    header = MessageHeader(
        from_agent_id=agent.id,
        to_routing_path=agent.id,
        agent_signature="",
        stored_at=getattr(handed_back.header, "stored_at", None),
    )
    # Admitted directly: a lead-authored message on its own route would be
    # dropped as a self-message by the NATS intake.
    await agent.handle_task_request(task_request=task, msg_header=header, msg_meta=meta)
    return True


def _instructions(streak: InterruptionStreak) -> str:
    subject = (
        f"scheduled job {streak.scope_id}" if streak.scope == "schedule" else f"task {streak.scope_id}"
    )
    stopped = (
        "The interrupted run was closed and will not be rerun; the schedule itself is unchanged."
        if streak.scope == "schedule"
        else "The task was cancelled and its requester was told."
    )
    return (
        f"Worker interruption review for {subject}. The workers running it lost their "
        f"launch lease {streak.count} times in a row (limit {streak.limit}), usually "
        "because a worker could not renew its lease for the whole lease period "
        f"(for example a storage outage or a stalled worker). {stopped}\n\n"
        "Investigate using the evidence below: check the recent scheduler errors, the "
        "workers' launch records, and inspect_scheduled_worker for a scheduled job. "
        "Then tell the owner with notify_user what happened, the likely cause, and "
        "what you recommend. For a scheduled job you may pause it with the guarded "
        "schedule pause tool if you judge that further runs would fail the same way; "
        "if you pause it, say so in the notice. Do not rerun the work yourself."
    )


def _evidence(
    agent: Any, handback: WorkerHandbackRecord, streak: InterruptionStreak
) -> dict[str, Any]:
    occurrence = streak.occurrence
    return {
        "kind": "worker_interruption_review",
        "scope": streak.scope,
        "scope_id": streak.scope_id,
        "interruptions_in_a_row": streak.count,
        "limit": streak.limit,
        "worker_agent_type": handback.worker_named_agent_type,
        "latest_task_id": handback.handed_back.task_id,
        "schedule_run": (
            {"due_at": occurrence.due_at, "occurrence_id": occurrence.occurrence_id}
            if occurrence is not None
            else None
        ),
        "interruptions": [
            _interruption_entry(item) for item in streak.handbacks[-_MAX_EVIDENCE_ENTRIES:]
        ],
    }


def _interruption_entry(item: WorkerHandbackRecord) -> dict[str, Any]:
    evidence = item.evidence
    return {
        "task_id": item.handed_back.task_id,
        "worker_agent_id": item.worker_agent_id,
        "launch_id": evidence.launch_id,
        "lease_expires_at_utc": evidence.lease_expires_at_utc,
        "lease_lost_at_utc": evidence.lease_lost_at_utc,
        "reason": evidence.reason,
        "recent_scheduler_errors": list(evidence.recent_scheduler_errors),
        "actions_already_sent": [
            f"{note.action_type} ({note.status}): {note.summary}".rstrip(": ")
            for note in item.handed_back.dispatched_actions
        ],
    }


def _due(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def interruption_limit(agent: Any) -> int:
    from custom_agents.agent_instantiation_service import current_worker_limits

    return int(current_worker_limits(agent).max_consecutive_interruptions)


"""TeamLead and requester handling of tasks returned via protocol 1 ``task.handback`` (Step 7b, A3).

A worker that lost its launch lease or drains on another message contract returns
unfinished/unstarted work exclusively via signed protocol 1 ``task.handback`` frames
(copy-first to ``work.team`` + primary to ``work.control.<requester>`` or
``work.control.<lead>``). The wire ``reason`` encodes ``other_message_contract`` vs
``launch_lease_lost`` so contract-drain handbacks never count toward the lost-lease
interruption limit.

Accepted handbacks are reconstructed from authoritative TeamLead/requester state
(local ``task_manager`` for delegated subtasks, ``schedule_store`` + ``team_services``
custody for scheduled worker runs, or stored records/snapshots) and persisted as
``WorkerHandbackRecord`` before any further action so redelivery and restarts are safe.

The lead then sends each returned task out again on the worker type's protocol 1 pool
with ``body.reassignment`` (``TaskRedispatchNoticeV1``) so ``team_services`` verifies
the prior-holder redispatch rule and a replacement worker knows what already ran.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Mapping, Optional

from custom_agents.protocol1_control_work import can_send_team_stop  # noqa: F401 - re-exported for callers/tests
from custom_agents.protocol1_custody_runtime import run_tm_op
from custom_agents.worker_interruption_escalation import (
    escalate_interruptions,
    interruption_limit,
    interruption_streak,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.redispatch_v1 import (
    TaskRedispatchNoticeV1,
    render_redispatch_directive,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    HANDBACK_REQUEST_FIELDS,
    HandedBackTaskV1,
    WIND_DOWN_CONFIRMATION_TIMEOUT,
    WIND_DOWN_LEASE_LOST,
    WIND_DOWN_OTHER_CONTRACT,
    WIND_DOWN_PARTITION_HANDOVER,
    WIND_DOWN_UNKNOWN,
    WorkerHandbackRecord,
    WorkerLeaseLossEvidenceV1,
    parse_handback_wire_reason,
)
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.values import parse_timestamp
from storage.protocol1_durable_types import DeliveryRefused
from id_generation import new_id
from storage.agent_launch_repository import AgentLaunchRepository
from storage.team_custody_fsm import SCHEDULE_OCCURRENCE_REQUESTER, STATE_HANDED_BACK
from storage.worker_handback_repository import (
    CLOSED_TO_PENDING_CLOSE,
    HANDBACK_STATUS_CLOSED_CANCELLED,
    HANDBACK_STATUS_CLOSED_FINISHED,
    HANDBACK_STATUS_CLOSED_MISROUTED,
    HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE,
    HANDBACK_STATUS_CLOSED_UNRECONSTRUCTABLE,
    HANDBACK_STATUS_ESCALATED,
    HANDBACK_STATUS_RECEIVED,
    HANDBACK_STATUS_REDISPATCHED,
    HANDBACK_STATUS_SUPERSEDED,
    PENDING_CLOSE_TO_CLOSED,
    WorkerHandbackRepository,
)

# Pending handbacks retried by the scheduler pass wait this long between
# attempts, so one handback that keeps failing cannot flood the log.
HANDBACK_RETRY_INTERVAL_SECONDS = 30.0
# Scheduler outcomes for top-level scheduled handback signing that cannot change on retry (C25).
_PERMANENT_SCHEDULED_SIGN_REASONS = frozenset(
    {
        "owner_inactive",
        "not_found",
        "heartbeat_item_not_found",
        "schedule_stopped",
        "scheduled_job_mismatch",
    }
)


class _PermanentScheduledAuthorityRefusal(RuntimeError):
    """Scheduler refusal for a top-level scheduled handback that will never succeed on retry (C25)."""

    def __init__(self, message: str, *, reason: str, closing_status: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.closing_status = closing_status
# Why a worker returned a task, by its evidence's cause (module docstring).
_WHY_RETURNED: dict[str, str] = {
    WIND_DOWN_LEASE_LOST: "after losing its launch lease",
    WIND_DOWN_OTHER_CONTRACT: "because its process runs another message contract than its installation",
    WIND_DOWN_PARTITION_HANDOVER: "because its partition is being handed over to another host",
    WIND_DOWN_CONFIRMATION_TIMEOUT: "after timing out waiting for custody confirmation",
    WIND_DOWN_UNKNOWN: "for an unspecified reason",
}


def _parse_authority_token_json(raw_json: Optional[str]) -> Optional[AuthorityTokenRecord]:
    if not raw_json or not isinstance(raw_json, str):
        return None
    try:
        return AuthorityTokenRecord.model_validate_json(raw_json)
    except (ValueError, TypeError):
        return None


def _is_valid_unexpired_root_task_token(token: Any, *, task_id: str, now: Optional[datetime] = None) -> bool:
    """True when ``token`` is an unexpired ``AuthorityTokenRecord`` bound to ``root_task:<task_id>``."""

    if not isinstance(token, AuthorityTokenRecord):
        return False
    bound = getattr(token, "bound_to", None)
    if getattr(bound, "type", None) != "root_task" or str(getattr(bound, "id", "") or "") != task_id:
        return False
    try:
        expires_at = parse_timestamp(str(token.expires_at))
    except (ValueError, TypeError):
        return False
    return expires_at > (now or datetime.now(timezone.utc))


async def _close_handback_custody(
    agent: Any,
    *,
    task_id: str,
    handback_id: str,
    status: str,
    reason: Optional[str] = None,
) -> None:
    """Close a handed-back task's ``team_services`` custody row via ``task.stop`` on ``work.team`` (C22, C27, C59)."""

    from custom_agents import protocol1_control_work

    if not protocol1_control_work.can_send_team_stop(agent):
        agent.logger.warning(
            "Agent is not authorized to send task.stop to close handed-back task custody; "
            "leaving custody closure to the TeamLead or team_services. "
            "event=worker_handback_custody_close_not_authorized agent_id=%s task_id=%s handback_id=%s status=%s",
            agent.id,
            task_id,
            handback_id,
            status,
        )
        return
    await protocol1_control_work.send_protocol1_task_stop(
        agent,
        task_id=task_id,
        reason=reason or f"handback_settled:{status}",
        holder_agent_id=None,
        stop_id=protocol1_control_work.deterministic_stop_id(
            task_id, command_id=f"handback:{handback_id}:{status}"
        ),
        cascade_to_subtasks=True,
    )


def _reconstruct_from_local_task(
    agent: Any,
    *,
    task_id: str,
    decoded: Any,
    custody_row: Any,
    launch: Any,
) -> Optional[tuple[Task, MessageHeader, MessageMeta, str, Optional[str], str]]:
    """Reconstruct handed-back task payload from local ``task_manager`` (delegated subtasks)."""

    task_manager = agent.task_manager
    info = task_manager.get_task_info(task_id)
    if info is None:
        return None
    clean_task = Task.model_validate(info.task.model_dump(include=HANDBACK_REQUEST_FIELDS))
    received_attachments = getattr(info, "received_request_attachments", None)
    if received_attachments is not None:
        clean_task = clean_task.model_copy(update={"attachments": list(received_attachments)})
    meta = info.meta.model_copy(deep=True)
    gw_ctx = getattr(meta, "gateway_context", None)
    if gw_ctx is None or getattr(gw_ctx, "task_context", None) is None:
        token = _parse_authority_token_json(getattr(custody_row, "authority_token_json", None))
        if token is None:
            parent_id = task_manager.get_parent_task_id(task_id) or clean_task.parent_task_id
            parent_info = task_manager.get_task_info(parent_id) if parent_id else None
            parent_gw = getattr(getattr(parent_info, "meta", None), "gateway_context", None)
            if parent_gw is not None:
                gw_ctx = parent_gw.model_copy(deep=True)
                meta = meta.model_copy(update={"gateway_context": gw_ctx})
        if token is not None:
            updated_gw = (
                gw_ctx.model_copy(update={"task_context": token}, deep=True)
                if gw_ctx is not None
                else GatewayContext(task_context=token)
            )
            meta = meta.model_copy(update={"gateway_context": updated_gw})

    delegated_type: Optional[str] = None
    try:
        from custom_agents.delegated_work_runtime import delegated_tasks

        drec = delegated_tasks(agent).get(str(agent.team_id), task_id)
        if drec is not None and drec.named_agent_type:
            delegated_type = str(drec.named_agent_type)
    except Exception as exc:  # noqa: BLE001 - lightweight test stubs
        logging.getLogger(__name__).debug("Ignoring delegated_tasks lookup error for task=%s: %s", task_id, exc)
    custody_pool = (
        str(custody_row.target_id)
        if custody_row is not None and getattr(custody_row, "target_kind", None) == "pool" and getattr(custody_row, "target_id", None)
        else None
    )
    agent_type = (
        getattr(meta, "to_named_agent_type", None)
        or delegated_type
        or getattr(decoded, "sender_agent_type", None)
        or custody_pool
        or getattr(launch, "named_agent_type", None)
    )
    if not agent_type or not str(agent_type).strip():
        agent.logger.warning(
            "Refused protocol 1 task.handback because no target worker agent_type could be resolved. "
            "event=worker_handback_missing_agent_type agent_id=%s task_id=%s handback_id=%s",
            agent.id,
            task_id,
            getattr(decoded, "handback_id", "-"),
        )
        return None
    raw_sched = getattr(getattr(meta, "gateway_context", None), "scheduled_job_id", None)
    schedule_id = str(raw_sched).strip() if isinstance(raw_sched, str) and raw_sched.strip() else None
    prior_state = info.state.value if hasattr(info.state, "value") else str(info.state)
    return clean_task, info.header, meta, str(agent_type).strip(), schedule_id, prior_state


def _reconstruct_from_schedule_store(
    agent: Any,
    *,
    task_id: str,
    decoded: Any,
    custody_row: Any,
    launch: Any,
) -> Optional[tuple[Task, MessageHeader, MessageMeta, str, Optional[str], str]]:
    """Reconstruct handed-back task payload from ``stores.schedule_store`` + ``team_services`` custody."""

    store = agent.stores.schedule_store
    records = getattr(store, "worker_records", None)
    if store is None or records is None:
        return None
    occurrence = records.for_task(task_id, str(agent.team_id))
    if occurrence is None:
        return None

    schedule_id = str(occurrence.schedule_id)
    row = store.get_row(schedule_id)
    if row is None:
        # C21: Never fabricate placeholder instructions when the schedule row is gone.
        agent.logger.warning(
            "Refused to rebuild a handed-back scheduled run because its schedule row no longer exists. "
            "event=worker_handback_schedule_missing agent_id=%s task_id=%s schedule_id=%s handback_id=%s",
            agent.id,
            task_id,
            schedule_id,
            getattr(decoded, "handback_id", "-"),
        )
        return None
    try:
        from storage.schedule_worker_repository import schedule_from_row

        sched = schedule_from_row(row)
        payload_task = sched.payload.model_copy(deep=True)
    except Exception:  # noqa: BLE001 - refuse unreadable schedule row instead of sending a placeholder
        agent.logger.warning(
            "Refused to rebuild a handed-back scheduled run because its schedule row could not be parsed. "
            "event=worker_handback_schedule_unreadable agent_id=%s task_id=%s schedule_id=%s handback_id=%s",
            agent.id,
            task_id,
            schedule_id,
            getattr(decoded, "handback_id", "-"),
            exc_info=True,
        )
        return None

    conversation_id: Optional[str] = getattr(custody_row, "conversation_id", None)
    delivery_ref: Optional[str] = getattr(custody_row, "delivery_ref", None)
    canonical_user_id: Optional[str] = None
    request_tz: Optional[str] = None
    existing_gw: Optional[GatewayContext] = None
    pmeta = sched.payload_meta
    if pmeta is not None:
        conversation_id = conversation_id or getattr(pmeta, "conversation_id", None)
        request_tz = getattr(pmeta, "request_timezone", None)
        existing_gw = getattr(pmeta, "gateway_context", None)
        if existing_gw is not None:
            delivery_ref = delivery_ref or getattr(existing_gw, "delivery_ref", None)
            canonical_user_id = getattr(existing_gw, "canonical_user_id", None)
    if not canonical_user_id and row.get("owner_canonical_user_id"):
        canonical_user_id = str(row["owner_canonical_user_id"])
    if not delivery_ref and row.get("delivery_ref"):
        delivery_ref = str(row["delivery_ref"])

    token = _parse_authority_token_json(getattr(custody_row, "authority_token_json", None))
    if existing_gw is not None:
        gw_ctx = existing_gw.model_copy(
            update={
                "scheduled_job_id": schedule_id,
                **({"delivery_ref": delivery_ref} if delivery_ref else {}),
                **({"canonical_user_id": canonical_user_id} if canonical_user_id else {}),
                **({"task_context": token} if token is not None else {}),
            },
            deep=True,
        )
    else:
        gw_ctx = GatewayContext(
            scheduled_job_id=schedule_id,
            delivery_ref=delivery_ref,
            canonical_user_id=canonical_user_id,
            task_context=token,
        )

    agent_type = (
        getattr(occurrence, "named_agent_type", None)
        or getattr(decoded, "sender_agent_type", None)
        or getattr(launch, "named_agent_type", None)
    )
    if not agent_type or not str(agent_type).strip():
        agent.logger.warning(
            "Refused protocol 1 scheduled task.handback because no target worker agent_type could be resolved. "
            "event=worker_handback_missing_agent_type agent_id=%s task_id=%s schedule_id=%s handback_id=%s",
            agent.id,
            task_id,
            schedule_id,
            getattr(decoded, "handback_id", "-"),
        )
        return None
    resolved_agent_type = str(agent_type).strip()
    if (
        custody_row is not None
        and getattr(custody_row, "requester_target", None) == "edge"
        and getattr(custody_row, "requester_id", None)
        and custody_row.requester_id != SCHEDULE_OCCURRENCE_REQUESTER
    ):
        reply_route = f"edge:{custody_row.requester_id}"
    else:
        reply_route = str(agent.id)

    task = Task.model_validate(
        payload_task.model_dump(include=set(HANDBACK_REQUEST_FIELDS))
        | {"task_id": task_id}
    )
    header = MessageHeader(
        from_agent_id=str(agent.id),
        to_routing_path=f"{agent.team_id}_{resolved_agent_type}",
        response_routing_key=reply_route,
        agent_signature="",
    )
    meta = MessageMeta(
        from_agent_name=getattr(agent, "name", None) or str(agent.id),
        to_named_agent_type=resolved_agent_type,
        requester_type=RequesterType.TIMER_REQUESTER,
        is_response_requested=False,
        conversation_id=conversation_id,
        request_timezone=request_tz,
        gateway_context=gw_ctx,
    )
    prior_state = (
        ProgressState.IN_PROGRESS.value
        if getattr(decoded, "disposition", None) == "interrupted"
        else ProgressState.ACCEPTED.value
    )
    return task, header, meta, resolved_agent_type, schedule_id, prior_state


def _reconstruct_from_stored_or_snapshot(
    agent: Any,
    repository: WorkerHandbackRepository,
    *,
    task_id: str,
    decoded: Any,
    custody_row: Any,
    launch: Any,
) -> Optional[tuple[Task, MessageHeader, MessageMeta, str, Optional[str], str]]:
    """Fallback reconstruction from prior handback rows or the worker's saved runtime snapshot."""

    prior = repository.list_for_task(str(agent.team_id), task_id)
    if prior:
        last = prior[-1]
        hb = last.handed_back
        return (
            hb.task,
            hb.header,
            hb.meta,
            last.worker_named_agent_type,
            hb.schedule_id,
            hb.prior_state,
        )

    store = getattr(getattr(agent, "task_manager", None), "runtime_state_store", None)
    peek = getattr(store, "peek_task_runtime_by_team", None)
    if callable(peek):
        for snap_row in peek(str(agent.team_id)):
            if snap_row.owner_agent_id != decoded.sender_agent_id:
                continue
            try:
                snap = decode_runtime_snapshot(snap_row.runtime_state_json)
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug("Skipping unreadable runtime snapshot during handback lookup: %s", exc)
                continue
            for rec in snap.tasks:
                if rec.task.task_id == task_id:
                    clean_task = Task.model_validate(rec.task.model_dump(include=set(HANDBACK_REQUEST_FIELDS)))
                    if rec.received_request_attachments is not None:
                        clean_task = clean_task.model_copy(
                            update={"attachments": list(rec.received_request_attachments)}
                        )
                    agent_type = (
                        snap_row.owner_named_agent_type
                        or getattr(decoded, "sender_agent_type", None)
                        or getattr(launch, "named_agent_type", None)
                        or (
                            str(custody_row.target_id)
                            if custody_row is not None and custody_row.target_kind == "pool" and custody_row.target_id
                            else None
                        )
                    )
                    if not agent_type or not str(agent_type).strip():
                        agent.logger.warning(
                            "Refused snapshot handback reconstruction because no target worker agent_type could be resolved. "
                            "event=worker_handback_missing_agent_type agent_id=%s task_id=%s handback_id=%s",
                            agent.id,
                            task_id,
                            getattr(decoded, "handback_id", "-"),
                        )
                        return None
                    raw_sched = getattr(getattr(rec.meta, "gateway_context", None), "scheduled_job_id", None)
                    sched_id = str(raw_sched).strip() if isinstance(raw_sched, str) and raw_sched.strip() else None
                    return (
                        clean_task,
                        rec.header,
                        rec.meta,
                        str(agent_type).strip(),
                        sched_id,
                        rec.state.value if hasattr(rec.state, "value") else str(rec.state),
                    )
    return None


async def _ensure_scheduled_redispatch_authority(
    agent: Any,
    *,
    task_id: str,
    schedule_id: str,
    meta: MessageMeta,
) -> MessageMeta:
    """Require a valid scheduler-signed ``root_task`` token for a top-level scheduled pool redispatch (C21, C25).

    Reuses an existing unexpired ``root_task`` token bound to ``task_id`` when present; otherwise
    asks ``svc.scheduler`` via ``run_context.sign(claim_purpose='lead_handback_redispatch')``.
    Raises ``_PermanentScheduledAuthorityRefusal`` on permanent scheduler refusals so the caller
    settles the handback and closes custody; raises ``RuntimeError`` on transient failures so the
    handback stays ``received`` for retry and never publishes unsigned.
    """

    gw_ctx = getattr(meta, "gateway_context", None)
    existing_token = getattr(gw_ctx, "task_context", None) if gw_ctx is not None else None
    if _is_valid_unexpired_root_task_token(existing_token, task_id=task_id):
        return meta

    store = agent.stores.schedule_store
    if store is None:
        reason = "schedule_store_missing"
        agent.logger.warning(
            "Cannot redispatch scheduled task without a signed authority token because schedule_store is unavailable. "
            "event=worker_handback_scheduled_authority_failed agent_id=%s task_id=%s schedule_id=%s reason=%s",
            agent.id,
            task_id,
            schedule_id,
            reason,
        )
        raise RuntimeError(f"Scheduled handback redispatch cannot be signed ({reason})")

    row = await run_tm_op(agent.task_manager, store.get_row, schedule_id)
    if row is None:
        reason = "schedule_row_missing"
        agent.logger.warning(
            "Cannot redispatch scheduled task without a signed authority token because its schedule row is gone; "
            "closing handback. event=worker_handback_scheduled_authority_failed "
            "agent_id=%s task_id=%s schedule_id=%s reason=%s",
            agent.id,
            task_id,
            schedule_id,
            reason,
        )
        raise _PermanentScheduledAuthorityRefusal(
            f"Scheduled handback redispatch cannot be signed ({reason})",
            reason=reason,
            closing_status=HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE,
        )

    from custom_agents._ports import SCHEDULED_RUN_CONTEXTS_PORT
    from custom_agents.task_context_runtime import run_owner

    updated_meta = meta.model_copy(deep=True)
    owner = await asyncio.to_thread(run_owner, agent, updated_meta)
    ok, failure_reason = await SCHEDULED_RUN_CONTEXTS_PORT.require().sign_handback_redispatch_for_protocol1(
        agent,
        updated_meta,
        schedule_id=schedule_id,
        root_task_id=task_id,
        owner=owner,
    )
    signed_token = getattr(getattr(updated_meta, "gateway_context", None), "task_context", None)
    if not ok or signed_token is None:
        reason = failure_reason or "unsigned_token"
        agent.logger.warning(
            "Refused to publish scheduled handback redispatch because svc.scheduler did not return a valid token. "
            "event=worker_handback_scheduled_authority_failed agent_id=%s task_id=%s schedule_id=%s reason=%s",
            agent.id,
            task_id,
            schedule_id,
            reason,
        )
        if reason in _PERMANENT_SCHEDULED_SIGN_REASONS:
            raise _PermanentScheduledAuthorityRefusal(
                f"Scheduled handback redispatch for task {task_id} (schedule {schedule_id}) permanently refused: {reason}",
                reason=reason,
                closing_status=HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE,
            )
        if reason == "claim_not_held":
            from custom_agents.protocol1_control_work import get_team_custody_repository

            custody_repo = get_team_custody_repository(agent)
            custody_row = (
                await asyncio.to_thread(custody_repo.get, str(agent.team_id), task_id)
                if custody_repo is not None
                else None
            )
            if custody_row is not None:
                if custody_row.is_terminal:
                    raise _PermanentScheduledAuthorityRefusal(
                        f"Scheduled handback redispatch for task {task_id} refused ({reason}); custody already terminal.",
                        reason=reason,
                        closing_status=HANDBACK_STATUS_CLOSED_FINISHED,
                    )
                if custody_row.state == STATE_HANDED_BACK:
                    raise _PermanentScheduledAuthorityRefusal(
                        f"Scheduled handback redispatch for task {task_id} permanently refused ({reason}) "
                        "while custody is confirmed handed_back.",
                        reason=reason,
                        closing_status=HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE,
                    )
        raise RuntimeError(
            f"Scheduled handback redispatch for task {task_id} (schedule {schedule_id}) failed signing: {reason}"
        )
    return updated_meta


async def _record_and_close_unhandled_handback(
    agent: Any,
    *,
    decoded: Any,
    custody_row: Any,
    launch: Any,
    closing_status: str,
    summary_note: str,
) -> None:
    """Persist a closing ``WorkerHandbackRecord`` under a non-redispatchable closing status and close custody (C22, C27)."""

    task_id = str(decoded.task_id)
    team_id = str(agent.team_id)
    cause, clean_reason = parse_handback_wire_reason(decoded.reason)
    resolved_type = (
        getattr(decoded, "sender_agent_type", None)
        or getattr(launch, "named_agent_type", None)
        or (
            str(custody_row.target_id)
            if custody_row is not None and getattr(custody_row, "target_kind", None) == "pool" and custody_row.target_id
            else None
        )
        or "unknown"
    )
    schedule_id = getattr(custody_row, "schedule_id", None) if custody_row is not None else None
    prior_state = (
        ProgressState.IN_PROGRESS.value
        if getattr(decoded, "disposition", None) == "interrupted"
        else ProgressState.ACCEPTED.value
    )
    record = WorkerHandbackRecord(
        handback_id=decoded.handback_id,
        team_id=team_id,
        worker_agent_id=decoded.sender_agent_id,
        worker_named_agent_type=str(resolved_type),
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id=decoded.launch_id or None,
            lease_lost_at_utc=decoded.interrupted_at or datetime.now(timezone.utc),
            lease_expires_at_utc=getattr(launch, "lease_expires_at_utc", None),
            reason=clean_reason,
            recent_scheduler_errors=tuple(decoded.scheduler_errors),
            cause=cause,
        ),
        handed_back=HandedBackTaskV1(
            task_id=task_id,
            disposition=decoded.disposition,
            prior_state=prior_state,
            task=Task(
                task_id=task_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement=summary_note,
            ),
            header=MessageHeader(
                from_agent_id=str(decoded.sender_agent_id),
                to_routing_path=str(agent.id),
                response_routing_key=str(agent.id),
                agent_signature="",
            ),
            meta=MessageMeta(
                from_agent_name=str(decoded.sender_agent_id),
                to_named_agent_type=str(resolved_type),
                is_response_requested=False,
                gateway_context=GatewayContext(scheduled_job_id=schedule_id) if schedule_id else None,
            ),
            schedule_id=schedule_id,
            dispatched_actions=tuple(decoded.actions),
            ledger_snapshot=dict(decoded.ledger) if isinstance(decoded.ledger, dict) else None,
        ),
    )
    storage_settings = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
    async with _handback_lock(agent, record.handback_id):
        if storage_settings is not None:
            repository = _handback_repository(agent)
            # C27: Save directly under a non-redispatchable closing-pending status (NEVER 'received')
            # so a failed custody close can be retried to close custody without ever publishing a task.request.
            initial_status = CLOSED_TO_PENDING_CLOSE.get(closing_status, closing_status)
            await run_tm_op(agent.task_manager, partial(repository.record, record, status=initial_status))
            try:
                await _settle(
                    agent,
                    repository,
                    record,
                    closing_status,
                    expected_status=initial_status,
                )
            except Exception:
                await run_tm_op(agent.task_manager, repository.touch, record.handback_id, agent.team_id)
                raise
        else:
            await _close_handback_custody(
                agent,
                task_id=task_id,
                handback_id=decoded.handback_id,
                status=closing_status,
            )


async def record_and_process_handback(
    agent: Any,
    handback: WorkerHandbackRecord,
    *,
    delegated_already_requeued: bool = False,
) -> bool:
    """Persist one verified ``WorkerHandbackRecord`` and run escalation/redispatch; True when newly saved."""

    repository = _handback_repository(agent)
    saved: bool = await run_tm_op(agent.task_manager, repository.record, handback)
    agent.logger.warning(
        "Worker returned a task %s. "
        "event=worker_task_handback_received agent_id=%s handback_id=%s "
        "worker_agent_id=%s launch_id=%s task_id=%s disposition=%s schedule_id=%s "
        "cause=%s duplicate=%s",
        _WHY_RETURNED.get(handback.evidence.cause, _WHY_RETURNED[WIND_DOWN_UNKNOWN]),
        agent.id,
        handback.handback_id,
        handback.worker_agent_id,
        handback.evidence.launch_id,
        handback.handed_back.task_id,
        handback.handed_back.disposition,
        handback.handed_back.schedule_id,
        handback.evidence.cause,
        not saved,
    )
    status = await run_tm_op(agent.task_manager, repository.status, handback.handback_id, agent.team_id)
    if status == HANDBACK_STATUS_RECEIVED:
        await _process_safely(
            agent,
            repository,
            handback,
            delegated_already_requeued=delegated_already_requeued,
        )
    elif status in PENDING_CLOSE_TO_CLOSED:
        await _retry_closing_handback_safely(
            agent,
            repository,
            handback,
            PENDING_CLOSE_TO_CLOSED[status],
        )
    return saved


async def handle_protocol1_task_handback(
    agent: Any,
    *,
    decoded: Any,
    custody_row: Any = None,
    delegated_already_requeued: bool = False,
) -> bool:
    """Validate, reconstruct, save, and process a verified protocol 1 ``task.handback`` (Step 7b, A3)."""

    task_id = str(decoded.task_id)
    team_id = str(agent.team_id)
    parent_id = await run_tm_op(agent.task_manager, agent.task_manager.get_parent_task_id, task_id)
    if not getattr(agent, "is_team_lead", False) and parent_id is None:
        if not can_send_team_stop(agent):
            # C27: A worker that cannot send task.stop must refuse a misrouted handback rather than
            # silently recording closed_misrouted while leaving team_services custody in handed_back.
            agent.logger.warning(
                "Refused misrouted protocol 1 task.handback on an agent that is neither the TeamLead "
                "nor the task's requester and cannot close custody. "
                "event=worker_handback_misrouted_refused agent_id=%s handback_id=%s task_id=%s",
                agent.id,
                decoded.handback_id,
                task_id,
            )
            raise DeliveryRefused("not_holder", task_id=task_id)
        agent.logger.warning(
            "A protocol 1 task.handback reached an agent that is neither the TeamLead nor the task's requester; closing. "
            "event=worker_handback_misrouted agent_id=%s handback_id=%s task_id=%s",
            agent.id,
            decoded.handback_id,
            task_id,
        )
        await _record_and_close_unhandled_handback(
            agent,
            decoded=decoded,
            custody_row=custody_row,
            launch=None,
            closing_status=HANDBACK_STATUS_CLOSED_MISROUTED,
            summary_note="Closed: task.handback reached an agent that is neither the TeamLead nor the task's requester.",
        )
        return False

    launch: Any = None
    storage_settings = getattr(agent.task_manager, "storage_settings", None)
    if decoded.launch_id and storage_settings is not None:
        launch = await run_tm_op(
            agent.task_manager,
            lambda: AgentLaunchRepository(storage_settings).get(decoded.launch_id, team_id),
        )
        if launch is not None and launch.agent_id != decoded.sender_agent_id:
            agent.logger.warning(
                "Protocol 1 task.handback rejected because launch_id belongs to another worker. "
                "event=worker_handback_rejected agent_id=%s handback_id=%s worker_agent_id=%s "
                "task_id=%s reason=launch_not_owned_by_worker",
                agent.id,
                decoded.handback_id,
                decoded.sender_agent_id,
                task_id,
            )
            raise DeliveryRefused("not_holder", task_id=task_id)

    repository = _handback_repository(agent)

    def _reconstruct() -> Optional[tuple[Task, MessageHeader, MessageMeta, str, Optional[str], str]]:
        return (
            _reconstruct_from_local_task(agent, task_id=task_id, decoded=decoded, custody_row=custody_row, launch=launch)
            or _reconstruct_from_schedule_store(agent, task_id=task_id, decoded=decoded, custody_row=custody_row, launch=launch)
            or _reconstruct_from_stored_or_snapshot(
                agent, repository, task_id=task_id, decoded=decoded, custody_row=custody_row, launch=launch
            )
        )

    reconstructed = await run_tm_op(agent.task_manager, _reconstruct)
    if reconstructed is None:
        agent.logger.warning(
            "Could not reconstruct original task payload for protocol 1 task.handback; closing handback and custody. "
            "event=worker_handback_task_unreconstructable agent_id=%s handback_id=%s task_id=%s sender=%s",
            agent.id,
            decoded.handback_id,
            task_id,
            decoded.sender_agent_id,
        )
        await _record_and_close_unhandled_handback(
            agent,
            decoded=decoded,
            custody_row=custody_row,
            launch=launch,
            closing_status=HANDBACK_STATUS_CLOSED_UNRECONSTRUCTABLE,
            summary_note="Closed: original task payload or target worker type could not be reconstructed.",
        )
        return False

    task_obj, header_obj, meta_obj, agent_type, schedule_id, prior_state = reconstructed
    cause, clean_reason = parse_handback_wire_reason(decoded.reason)
    evidence = WorkerLeaseLossEvidenceV1(
        launch_id=decoded.launch_id or None,
        lease_lost_at_utc=decoded.interrupted_at or datetime.now(timezone.utc),
        lease_expires_at_utc=getattr(launch, "lease_expires_at_utc", None),
        reason=clean_reason,
        recent_scheduler_errors=tuple(decoded.scheduler_errors),
        cause=cause,
    )
    handed_back = HandedBackTaskV1(
        task_id=task_id,
        disposition=decoded.disposition,
        prior_state=prior_state,
        task=task_obj,
        header=header_obj,
        meta=meta_obj,
        schedule_id=schedule_id,
        dispatched_actions=tuple(decoded.actions),
        ledger_snapshot=dict(decoded.ledger) if isinstance(decoded.ledger, dict) else None,
    )
    record = WorkerHandbackRecord(
        handback_id=decoded.handback_id,
        team_id=team_id,
        worker_agent_id=decoded.sender_agent_id,
        worker_named_agent_type=agent_type,
        evidence=evidence,
        handed_back=handed_back,
    )
    return await record_and_process_handback(
        agent,
        record,
        delegated_already_requeued=delegated_already_requeued,
    )


async def _retry_closing_handback_safely(
    agent: Any,
    repository: WorkerHandbackRepository,
    handback: WorkerHandbackRecord,
    closing_status: str,
) -> None:
    """Retry closing custody for a pending-close handback without ever publishing task.request (C27)."""

    async with _handback_lock(agent, handback.handback_id):
        current_status = await run_tm_op(
            agent.task_manager, repository.status, handback.handback_id, agent.team_id
        )
        if current_status not in PENDING_CLOSE_TO_CLOSED:
            return
        try:
            await _settle(
                agent,
                repository,
                handback,
                closing_status,
                expected_status=current_status,
            )
        except Exception:
            await run_tm_op(agent.task_manager, repository.touch, handback.handback_id, agent.team_id)
            agent.logger.exception(
                "Closing handback custody stop failed; the lead will retry closing custody without redispatching. "
                "event=worker_handback_close_retry_failed agent_id=%s handback_id=%s task_id=%s target_status=%s",
                agent.id,
                handback.handback_id,
                handback.handed_back.task_id,
                closing_status,
            )


async def process_pending_handbacks(agent: Any) -> None:
    """Retry handbacks not yet settled (and pending custody closes); called on each lead scheduler pass."""

    if not getattr(agent, "is_team_lead", False):
        return
    # Contained here: the scheduler pass also fires schedules, and a handback
    # store problem must not stop that. Each pending handback is retried later.
    try:
        repository = _handback_repository(agent)
        retry_before = datetime.now(timezone.utc) - timedelta(
            seconds=HANDBACK_RETRY_INTERVAL_SECONDS
        )
        pending = await run_tm_op(
            agent.task_manager,
            partial(repository.list_pending, agent.team_id),
            updated_before=retry_before,
        )
        pending_close = await run_tm_op(
            agent.task_manager,
            partial(repository.list_pending_close, agent.team_id),
            updated_before=retry_before,
        )
    except Exception:
        agent.logger.exception(
            "Pending task handbacks could not be read; the lead will retry on its "
            "next scheduler pass. event=worker_handback_sweep_failed agent_id=%s",
            agent.id,
        )
        return
    for handback in pending:
        await _process_safely(agent, repository, handback)
    for handback, pending_status in pending_close:
        target_status = PENDING_CLOSE_TO_CLOSED.get(pending_status)
        if target_status is not None:
            await _retry_closing_handback_safely(agent, repository, handback, target_status)


async def _process_safely(
    agent: Any,
    repository: WorkerHandbackRepository,
    handback: WorkerHandbackRecord,
    *,
    delegated_already_requeued: bool = False,
) -> None:
    from storage.protocol1_durable_types import DeferDelivery

    async with _handback_lock(agent, handback.handback_id):
        try:
            await _process_handback(
                agent,
                repository,
                handback,
                delegated_already_requeued=delegated_already_requeued,
            )
        except DeferDelivery as exc:
            await run_tm_op(agent.task_manager, repository.touch, handback.handback_id, agent.team_id)
            agent.logger.warning(
                "Deferred returned task handling while trust/revocations state catches up; "
                "the lead will retry. event=worker_handback_deferred agent_id=%s "
                "handback_id=%s task_id=%s reason=%s",
                agent.id,
                handback.handback_id,
                handback.handed_back.task_id,
                exc.reason or str(exc),
            )
        except Exception:
            await run_tm_op(agent.task_manager, repository.touch, handback.handback_id, agent.team_id)
            agent.logger.exception(
                "Returned task could not be sent out again; the lead will retry. "
                "event=worker_handback_redispatch_failed agent_id=%s handback_id=%s "
                "task_id=%s",
                agent.id,
                handback.handback_id,
                handback.handed_back.task_id,
            )


async def _process_handback(
    agent: Any,
    repository: WorkerHandbackRepository,
    handback: WorkerHandbackRecord,
    *,
    delegated_already_requeued: bool = False,
) -> None:
    current_status = await run_tm_op(
        agent.task_manager, repository.status, handback.handback_id, agent.team_id
    )
    if current_status in PENDING_CLOSE_TO_CLOSED:
        await _settle(
            agent,
            repository,
            handback,
            PENDING_CLOSE_TO_CLOSED[current_status],
            expected_status=current_status,
        )
        return
    if current_status is not None and current_status != HANDBACK_STATUS_RECEIVED:
        return

    task_id = handback.handed_back.task_id
    skip_status = await run_tm_op(
        agent.task_manager, partial(_settled_status, agent.task_manager), task_id
    )
    if (
        skip_status is None
        and handback.handed_back.disposition == "interrupted"
        # Only a lost lease is a fault; a process on another contract hands its
        # work back without one (module docstring).
        and handback.evidence.cause == WIND_DOWN_LEASE_LOST
        # A delegated task's moves between workers are counted by its requester
        # from claim reports (delegated_work_runtime), which also sees moves
        # after a worker crash; counting here too would stop it twice.
        and not handback.handed_back.task.parent_task_id
    ):
        # Counted before the schedule rules: a run that is not rerun still
        # belongs to the streak of interruptions.
        streak = await run_tm_op(
            agent.task_manager,
            partial(interruption_streak, agent, repository),
            handback,
            interruption_limit(agent),
        )
        if streak.should_escalate:
            escalation_reason = await escalate_interruptions(agent, handback, streak)
            skip_status = HANDBACK_STATUS_ESCALATED
        else:
            escalation_reason = None
    else:
        escalation_reason = None
    if skip_status is None:
        skip_status = await _scheduled_run_status(agent, task_id)
    if skip_status is not None:
        await _settle(
            agent, repository, handback, skip_status, close_reason=escalation_reason
        )
        return

    # C21 (Choice A) + C25: Ask svc.scheduler ONLY for top-level scheduled runs (no parent task).
    # Subtasks delegated inside a scheduled run keep the root-bound token they were delegated with.
    effective_handback = handback
    is_subtask = bool(handback.handed_back.task.parent_task_id) or (
        await run_tm_op(agent.task_manager, agent.task_manager.get_parent_task_id, task_id) is not None
    )
    if handback.handed_back.schedule_id is not None and not is_subtask:
        try:
            signed_meta = await _ensure_scheduled_redispatch_authority(
                agent,
                task_id=task_id,
                schedule_id=handback.handed_back.schedule_id,
                meta=handback.handed_back.meta,
            )
        except _PermanentScheduledAuthorityRefusal as refusal:
            records = getattr(agent.stores.schedule_store, "worker_records", None)
            if records is not None:
                occ = await run_tm_op(agent.task_manager, records.for_task, task_id, agent.team_id)
                if occ is not None and occ.finished_at_utc is None:
                    await run_tm_op(
                        agent.task_manager,
                        partial(
                            records.supersede_run,
                            task_id,
                            agent.team_id,
                            reason=f"scheduler_refused:{refusal.reason}",
                        ),
                    )
            await _settle(agent, repository, handback, refusal.closing_status)
            return
        if signed_meta is not handback.handed_back.meta:
            effective_handback = handback.model_copy(
                update={
                    "handed_back": handback.handed_back.model_copy(
                        update={"meta": signed_meta}
                    )
                }
            )

    interruptions = await run_tm_op(
        agent.task_manager, repository.interruption_count, agent.team_id, task_id
    )
    # Requeue before publishing, as delegated tasks are recorded before they
    # are published: the worker that takes the re-sent task may claim it
    # before the publish call returns, and that claim must stay recorded.
    if delegated_already_requeued:
        requeued = True
        ops = getattr(agent.task_manager, "runtime_operations_coordinator", None)
        try_transition = getattr(ops, "try_transition_task_state", None)
        if callable(try_transition):
            allowed_from = {
                ProgressState.ACCEPTED,
                ProgressState.IN_PROGRESS,
                ProgressState.WAITING,
                ProgressState.PAUSED,
                ProgressState.PREPARING,
                ProgressState.NOT_STARTED,
                ProgressState.RETRYING,
                ProgressState.UNDEFINED,
            }
            if not is_subtask:
                allowed_from.add(ProgressState.PARTIAL)
            transitioned = await run_tm_op(
                agent.task_manager,
                partial(
                    try_transition,
                    task_id,
                    allowed_from=allowed_from,
                    to_state=ProgressState.ACCEPTED,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    reason="Task handed back and requeued for redispatch.",
                    source="worker_handback_runtime",
                ),
            )
            if not transitioned:
                settled = await run_tm_op(
                    agent.task_manager, partial(_settled_status, agent.task_manager), task_id
                )
                if settled is not None:
                    await _settle(agent, repository, effective_handback, settled)
                    return
    else:
        requeued = await run_tm_op(
            agent.task_manager, partial(_requeue_lead_subtask, agent, handback.worker_agent_id), task_id
        )
    sequence = await _publish_redispatch(agent, effective_handback, interruptions)
    if requeued:
        from custom_agents.delegated_work_runtime import record_publish_sequence

        await run_tm_op(
            agent.task_manager,
            partial(record_publish_sequence, agent, subtask_id=task_id, publish_sequence=sequence),
        )
    await _settle(agent, repository, effective_handback, HANDBACK_STATUS_REDISPATCHED)


def _settled_status(task_manager: Any, task_id: str) -> str | None:
    """Why a returned task must not run again, or None if it should."""

    if task_manager.is_execution_cancelled(task_id):
        return HANDBACK_STATUS_CLOSED_CANCELLED
    info = task_manager.get_task_info(task_id)
    if info is not None:
        from storage.task_runtime_state import is_task_finished_for_manager

        if is_task_finished_for_manager(task_manager, task_id, info.state):
            return HANDBACK_STATUS_CLOSED_FINISHED
    return None


async def _scheduled_run_status(agent: Any, task_id: str) -> str | None:
    """For a scheduled run, why it must not run again; None to rerun it.

    Guards the race between a rerun and the schedule firing again: a run is not
    rerun once the schedule has fired again, while the schedule is paused or
    disabled, or when its next run is due within the skip window. A run that
    will not rerun is closed, so it cannot hold up later runs. The overlap guard
    at firing time (scheduled_runtime) covers a rerun that is still in flight.
    """

    store = agent.stores.schedule_store
    records = getattr(store, "worker_records", None)
    if records is None:
        return None
    occurrence = await run_tm_op(
        agent.task_manager, records.for_task, task_id, agent.team_id
    )
    if occurrence is None:
        return None
    if occurrence.finished_at_utc is not None:
        return HANDBACK_STATUS_CLOSED_FINISHED
    blocked = await run_tm_op(
        agent.task_manager, partial(_rerun_blocker, agent, store), occurrence
    )
    if blocked is None:
        return None
    status: str = blocked[0]
    reason: str = blocked[1]
    await run_tm_op(
        agent.task_manager, partial(records.supersede_run, task_id, agent.team_id, reason=reason)
    )
    agent.logger.warning(
        "Interrupted scheduled run will not run again. "
        "event=scheduled_rerun_skipped agent_id=%s task_id=%s schedule_id=%s "
        "due_at=%s reason=%s",
        agent.id,
        task_id,
        occurrence.schedule_id,
        occurrence.due_at,
        reason,
    )
    return status


def _rerun_blocker(
    agent: Any, store: Any, occurrence: Any
) -> tuple[str, str] | None:
    from custom_agents.agent_instantiation_service import effective_worker_rules

    records = store.worker_records
    if records.ran_again_since(occurrence.schedule_id, agent.team_id, occurrence.due_at):
        return HANDBACK_STATUS_SUPERSEDED, "schedule_already_ran_again"
    row = store.get_row(occurrence.schedule_id)
    if row is None:
        # A one-time or exhausted schedule has no next run to wait for.
        return None
    now = datetime.now(timezone.utc)
    paused_until = _as_time(row.get("paused_until"))
    if not row.get("enabled"):
        return HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE, "schedule_disabled"
    if paused_until is not None and paused_until > now:
        return HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE, "schedule_paused"
    if row.get("remaining_count") == 0:
        # This is the admitted final run, not another fire due in the past.
        return None
    next_run = _as_time(row.get("next_fire_at"))
    binding = records.get_binding(occurrence.schedule_id, team_id=agent.team_id)
    rules = effective_worker_rules(
        agent,
        occurrence.named_agent_type,
        dict(binding.policy.rules) if binding is not None else {},
    )
    if (
        next_run is not None
        and (next_run - now).total_seconds() <= rules.interrupted_run_skip_window_seconds
    ):
        return HANDBACK_STATUS_SUPERSEDED, "next_run_due_soon"
    return None


def _as_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif value:
        parsed = datetime.fromisoformat(str(value))
    else:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


async def _publish_redispatch(
    agent: Any, handback: WorkerHandbackRecord, interruptions: int
) -> int | None:
    handed_back = handback.handed_back
    agent_type = handback.worker_named_agent_type
    route = (getattr(agent, "named_agent_type_queue_map", {}) or {}).get(
        agent_type
    ) or f"{agent.team_id}_{agent_type}"
    notice = TaskRedispatchNoticeV1(
        handback_id=handback.handback_id,
        prior_disposition=handed_back.disposition,
        prior_worker_agent_id=handback.worker_agent_id,
        interruption_count=interruptions,
        interrupted_at_utc=handback.evidence.lease_lost_at_utc,
        dispatched_actions=handed_back.dispatched_actions,
        ledger_snapshot=handed_back.ledger_snapshot,
    )
    from custom_agents.worker_mediation import (
        commit_pending_mediation_answers_for_redispatch,
        prepare_pending_mediation_answers_for_redispatch,
    )

    pending_lines, pending_attachments, pending_wait_ids = await asyncio.to_thread(
        prepare_pending_mediation_answers_for_redispatch,
        agent,
        subtask_id=handed_back.task_id,
    )
    redispatched_task = handed_back.task
    if pending_lines or pending_attachments:
        updates: dict[str, Any] = {}
        if pending_lines:
            extra = "\n".join(pending_lines)
            base_stmt = str(redispatched_task.problem_statement or "").rstrip()
            updates["problem_statement"] = f"{base_stmt}\n\n{extra}" if base_stmt else extra
        if pending_attachments:
            existing_ids = {a.attachment_id for a in (redispatched_task.attachments or ())}
            merged = list(redispatched_task.attachments or ()) + [
                a for a in pending_attachments if a.attachment_id not in existing_ids
            ]
            updates["attachments"] = merged
        redispatched_task = redispatched_task.model_copy(update=updates)
    if (
        redispatched_task.parent_task_id
        and getattr(handed_back.meta, "manager_escalation", None) is None
    ):
        from custom_agents.delegation_runtime import assemble_handoff_packet_for_agent

        prior_packet = getattr(redispatched_task, "worker_handoff_packet", None)
        prior_taint = getattr(prior_packet, "inherited_taint", None) if prior_packet is not None else None
        parent_info = None
        tm = getattr(agent, "task_manager", None)
        if tm is not None and callable(getattr(tm, "get_task_info", None)):
            parent_info = await run_tm_op(tm, tm.get_task_info, redispatched_task.parent_task_id)
        if parent_info is None:
            agent.logger.warning(
                "Parent task record missing while rebuilding WorkerHandoffPacketV1 for handback redispatch; "
                "preserving prior packet fields as fallback. "
                "event=worker_handback_rebuild_missing_parent agent_id=%s task_id=%s parent_task_id=%s",
                agent.id,
                redispatched_task.task_id,
                redispatched_task.parent_task_id,
            )
        rebuilt_packet = await asyncio.to_thread(
            assemble_handoff_packet_for_agent,
            agent,
            task=redispatched_task,
            meta=handed_back.meta,
            parent_task_info=parent_info,
            target_named_agent_type=agent_type,
            prior_handoff_packet=prior_packet,
            prior_inherited_taint=prior_taint,
        )
        redispatched_task = redispatched_task.model_copy(
            update={"worker_handoff_packet": rebuilt_packet}
        )
    envelope = MessageEnvelope(
        msg_content=redispatched_task,
        # Keep the original sender and reply route so the result reaches the
        # original requester; a direct-id route becomes the shared type queue.
        msg_header=handed_back.header.model_copy(
            update={
                "message_id": new_id("msg_id"),
                "to_routing_path": route,
                "idempotency_key": f"redispatch:{handback.handback_id}",
                "outbox_action_id": None,
            }
        ),
        msg_meta=handed_back.meta.model_copy(
            update={
                "to_named_agent_type": agent_type,
                "to_agent_name": None,
                "redispatch_notice": notice,
            }
        ),
    )
    from custom_agents.protocol1_work import send_agent_outbound

    sequence: int | None = await send_agent_outbound(
        agent, message=envelope, routing_key=route
    )
    # C18: Close pending waits ONLY AFTER send_agent_outbound succeeds so a failed/retried publish never loses them.
    if pending_wait_ids:
        await asyncio.to_thread(
            commit_pending_mediation_answers_for_redispatch,
            agent,
            subtask_id=handed_back.task_id,
            wait_ids=pending_wait_ids,
        )
    agent.logger.warning(
        "Returned task sent out again for another worker. "
        "event=worker_task_redispatched agent_id=%s handback_id=%s task_id=%s "
        "agent_type=%s prior_disposition=%s interruption_count=%s",
        agent.id,
        handback.handback_id,
        handed_back.task_id,
        agent_type,
        handed_back.disposition,
        interruptions,
    )
    return sequence


def _requeue_lead_subtask(agent: Any, from_worker_agent_id: str, task_id: str) -> bool:
    """Put a lead-delegated subtask back to "waiting in the queue"; True if it did.

    Its delegated record returns to queued (the new message's sequence follows
    after publishing), so it is not probed until a worker claims it and a stop
    withdraws the new message, and a fresh ACCEPTED timestamp restarts its
    timing. Nothing changes once another worker claimed the re-sent task: a
    retried handback (its first attempt published but could not settle) must
    not turn that claim back into "queued", which lost its stops (2026-10-17).
    """

    from custom_messages.enums import is_subtask_terminal_state

    task_manager = agent.task_manager
    if task_manager.get_parent_task_id(task_id) is None:
        return False
    info = task_manager.get_task_info(task_id)
    if info is None or is_subtask_terminal_state(info.state):
        return False
    from custom_agents.delegated_work_runtime import delegated_tasks

    requeued = delegated_tasks(agent).mark_requeued(
        team_id=str(agent.team_id),
        task_id=task_id,
        publish_sequence=None,
        from_holder_agent_id=from_worker_agent_id,
    )
    if requeued is None:
        agent.logger.info(
            "A returned task already has a new worker; its record stays as it is. "
            "event=worker_handback_requeue_skipped agent_id=%s task_id=%s from_worker_agent_id=%s",
            agent.id,
            task_id,
            from_worker_agent_id,
        )
        return False
    now = datetime.now(timezone.utc)
    task_manager.update_main_task_state(task_id, ProgressState.ACCEPTED, now.isoformat())
    return True


async def _settle(
    agent: Any,
    repository: WorkerHandbackRepository,
    handback: WorkerHandbackRecord,
    status: str,
    *,
    expected_status: str | None = HANDBACK_STATUS_RECEIVED,
    close_reason: str | None = None,
) -> None:
    if status != HANDBACK_STATUS_REDISPATCHED:
        # C22(1): Close team_services custody via task.stop on work.team so non-redispatched
        # handbacks never remain open/claimable in STATE_HANDED_BACK.
        await _close_handback_custody(
            agent,
            task_id=handback.handed_back.task_id,
            handback_id=handback.handback_id,
            status=status,
            reason=close_reason,
        )
    updated = await run_tm_op(
        agent.task_manager,
        partial(repository.set_status, expected_status=expected_status),
        handback.handback_id,
        agent.team_id,
        status,
    )
    if not updated and expected_status is not None:
        agent.logger.info(
            "Skipped overwriting an already-settled handback status. "
            "event=worker_handback_settle_skipped agent_id=%s handback_id=%s task_id=%s "
            "expected_status=%s attempted_status=%s",
            agent.id,
            handback.handback_id,
            handback.handed_back.task_id,
            expected_status,
            status,
        )
        return
    if status != HANDBACK_STATUS_REDISPATCHED:
        agent.logger.warning(
            "Returned task was not sent out again. "
            "event=worker_handback_settled agent_id=%s handback_id=%s task_id=%s "
            "status=%s",
            agent.id,
            handback.handback_id,
            handback.handed_back.task_id,
            status,
        )


def _handback_lock(agent: Any, handback_id: str) -> asyncio.Lock:
    locks = getattr(agent, "_worker_handback_locks", None)
    if not isinstance(locks, dict):
        locks = {}
        try:
            setattr(agent, "_worker_handback_locks", locks)
        except Exception:
            return asyncio.Lock()
    lock = locks.get(handback_id)
    if lock is None:
        if len(locks) >= 512:
            for stale_key in [k for k, v in list(locks.items()) if not v.locked()]:
                locks.pop(stale_key, None)
        lock = asyncio.Lock()
        locks[handback_id] = lock
    return lock


async def apply_redispatch_notice(
    agent: Any,
    task_id: str,
    meta: MessageMeta,
    *,
    defer_scheduled_takeover: bool = False,
) -> bool:
    """On the receiving worker: take over a re-sent task before it runs.

    When ``defer_scheduled_takeover`` is True (protocol 1 task still ``awaiting_custody``),
    mutating ``schedule_occurrences`` (``reassign_run`` / ``supersede_run``) is deferred until
    ``custody.confirmed`` via ``apply_confirmed_redispatch_takeover`` so claim-race losers
    never steal or corrupt occurrence ownership (FA-6).

    Returns False when the task was dropped because the schedule already ran
    again while this rerun was in flight; the caller must not start it.
    """

    notice = getattr(meta, "redispatch_notice", None)
    if notice is None:
        return True
    if not defer_scheduled_takeover:
        if not await _take_over_scheduled_run(agent, task_id, notice):
            return False
    directive = render_redispatch_directive(notice)
    if directive:
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.append_runtime_resume_directive, task_id, directive
        )
    agent.logger.info(
        "Accepted a task the TeamLead sent out again. "
        "event=redispatched_task_admitted agent_id=%s task_id=%s handback_id=%s "
        "prior_disposition=%s interruption_count=%s deferred_schedule_takeover=%s",
        agent.id,
        task_id,
        notice.handback_id,
        notice.prior_disposition,
        notice.interruption_count,
        defer_scheduled_takeover,
    )
    return True


async def apply_confirmed_redispatch_takeover(agent: Any, task_id: str) -> bool:
    """Apply deferred ``schedule_occurrences`` takeover once ``custody.confirmed`` arrives (FA-6)."""

    info = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, task_id
    )
    if info is None:
        return True
    notice = getattr(info.meta, "redispatch_notice", None)
    if notice is None:
        return True
    return await _take_over_scheduled_run(agent, task_id, notice, close_claimed_custody=True)


async def _close_overtaken_claimed_custody(agent: Any, task_id: str) -> None:
    """Close claimed ``team_services`` custody with the confirmed ``custody_token`` before dropping an overtaken rerun (C54)."""

    info = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, task_id
    )
    if info is None or not getattr(info, "protocol1_custody", False):
        return
    token = getattr(info, "custody_token", None)
    if not isinstance(token, int) or isinstance(token, bool) or token < 1:
        return
    bridge = agent.protocol1.work_bridge
    if bridge is None:
        return
    coordinator = agent.protocol1.custody_coordinator or getattr(
        bridge, "custody_coordinator", None
    )
    reply_target = ""
    reply_id = ""
    awaiting_meta = getattr(coordinator, "_awaiting_meta", None)
    if isinstance(awaiting_meta, Mapping) and task_id in awaiting_meta:
        meta_entry = awaiting_meta[task_id]
        reply_target = str(getattr(meta_entry, "reply_target", "") or "").strip()
        reply_id = str(getattr(meta_entry, "reply_id", "") or "").strip()
    if not reply_target or not reply_id:
        from custom_agents.protocol1_custody_runtime import _reply_target_from_task_info

        reply_target, reply_id = _reply_target_from_task_info(info)

    now_iso = datetime.now(timezone.utc).isoformat()
    cancelled_task = Task(
        task_id=task_id,
        parent_task_id=info.task.parent_task_id,
        task_state=[(ProgressState.CANCELLED, now_iso)],
        task_type=MessageMetaType.RESPONSE,
        problem_statement=info.task.problem_statement,
        errors=["schedule_ran_again_before_rerun"],
        answer="Scheduled rerun dropped because its schedule already ran again.",
    )
    gw_ctx = getattr(info.meta, "gateway_context", None)
    delivery_ref = getattr(gw_ctx, "delivery_ref", None)
    conversation_id = getattr(info.meta, "conversation_id", None)
    closed_via = "none"
    if reply_target == "agent" and reply_id:
        await bridge.send_delegated_task_result(
            task=cancelled_task,
            requester_agent_id=reply_id,
            conversation_id=conversation_id,
            custody_version=token,
            cancel_reason="stopped",
        )
        if coordinator is not None:
            coordinator.record_task_closed(task_id)
        closed_via = "delegated_cancelled_result"
    elif reply_target == "edge" and reply_id and delivery_ref:
        await bridge.send_task_result(
            task=cancelled_task,
            reply_edge=reply_id,
            delivery_ref=str(delivery_ref),
            conversation_id=conversation_id,
            custody_version=token,
            cancel_reason="stopped",
        )
        if coordinator is not None:
            coordinator.record_task_closed(task_id)
        closed_via = "edge_cancelled_result"
    else:
        lead_id: Optional[str] = None
        try:
            from custom_agents.protocol1_work import _resolve_team_lead_agent_id

            lead_id = _resolve_team_lead_agent_id(agent, routing_key=None, fallback_task_info=info)
        except Exception:  # noqa: BLE001 - fall back to stored reply target
            lead_id = None
        hb_target = "agent" if lead_id else reply_target
        hb_id = lead_id or reply_id
        if hb_target and hb_id:
            await bridge.send_task_handback(
                task_id=task_id,
                disposition="not_started",
                reason="schedule_ran_again_before_rerun",
                reply_target=hb_target,
                reply_id=hb_id,
                custody_token=token,
                launch_id=getattr(agent.protocol1.worker_launch, "launch_id", None),
            )
            closed_via = "handback"
    agent.logger.info(
        "Closed claimed custody before dropping overtaken scheduled rerun. "
        "event=scheduled_rerun_overtaken_custody_closed agent_id=%s task_id=%s "
        "custody_token=%d closed_via=%s",
        agent.id,
        task_id,
        token,
        closed_via,
    )


async def _take_over_scheduled_run(
    agent: Any,
    task_id: str,
    notice: TaskRedispatchNoticeV1,
    *,
    close_claimed_custody: bool = False,
) -> bool:
    """Move a rerun's occurrence receipt here, or drop an overtaken rerun.

    The receipt carries the schedule execution scope and closes when the run
    finishes, so the worker running it must own it. If the schedule ran again
    on its own while this rerun was in flight, the rerun would overlap that run
    and is closed instead.
    """

    records = getattr(agent.stores.schedule_store, "worker_records", None)
    if records is None:
        return True
    occurrence = await agent.task_manager.operations_runtime.run(
        records.for_task, task_id, agent.team_id
    )
    if occurrence is None:
        return True
    overtaken = await agent.task_manager.operations_runtime.run(
        records.ran_again_since, occurrence.schedule_id, agent.team_id, occurrence.due_at
    )
    if overtaken:
        if close_claimed_custody:
            await _close_overtaken_claimed_custody(agent, task_id)
        await agent.task_manager.operations_runtime.run(
            partial(records.supersede_run, task_id, agent.team_id),
            reason="schedule_ran_again_before_rerun",
        )
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.remove_task, task_id
        )
        agent.logger.warning(
            "Dropped a rerun because its schedule already ran again. "
            "event=scheduled_rerun_overtaken agent_id=%s task_id=%s schedule_id=%s",
            agent.id,
            task_id,
            occurrence.schedule_id,
        )
        return False
    moved = await agent.task_manager.operations_runtime.run(
        partial(records.reassign_run, task_id, agent.team_id),
        from_agent_id=notice.prior_worker_agent_id,
        to_agent_id=agent.id,
        launch_id=getattr(agent.protocol1.worker_launch, "launch_id", None),
    )
    log = agent.logger.info if moved else agent.logger.warning
    log(
        "Rerun of a scheduled run taken over. event=scheduled_run_custody_moved "
        "agent_id=%s task_id=%s schedule_id=%s from_agent_id=%s receipts_moved=%s",
        agent.id,
        task_id,
        occurrence.schedule_id,
        notice.prior_worker_agent_id,
        moved,
    )
    return True


def _handback_repository(agent: Any) -> WorkerHandbackRepository:
    cached = getattr(agent, "_worker_handback_repository", None)
    if isinstance(cached, WorkerHandbackRepository):
        return cached
    repo = WorkerHandbackRepository(agent.task_manager.storage_settings)
    try:
        agent._worker_handback_repository = repo
    except (AttributeError, TypeError):
        pass
    return repo


async def handle_protocol1_confirmation_timeout_handback(
    agent: Any,
    *,
    task_id: str,
    handback_id: str,
    prior_holder_agent_id: str,
    reason: str,
    already_requeued: bool = False,
) -> str:
    """Requester-side handling of a protocol 1 ``not_started`` confirmation-timeout ``task.handback`` (C01).

    Requeues the subtask, redispatches a fresh ``task.request`` (new ``message_id``) up to
    the bounded interruption cap (default 3), or fails the subtask and resumes the parent task
    via an owned background task once the retry cap is exhausted.
    """

    from custom_agents.agent_instantiation_service import effective_worker_rules
    from custom_agents.delegated_work_runtime import delegated_tasks
    from custom_agents.protocol1_work import send_agent_outbound
    from custom_messages.enums import TaskHistoryImportance, TaskHistoryType
    from custom_messages.records.task_results import TaskResultUpdate
    from storage.delegated_task_repository import DELEGATED_FAILED

    from custom_messages.enums import is_subtask_terminal_state

    task_manager = agent.task_manager
    parent_task_id = await run_tm_op(task_manager, task_manager.get_parent_task_id, task_id)
    if not parent_task_id:
        return "ignored"
    info = await run_tm_op(task_manager, task_manager.get_task_info, task_id)
    if info is None or is_subtask_terminal_state(info.state):
        return "ignored"

    if already_requeued:
        transitioned = await run_tm_op(
            task_manager,
            partial(
                task_manager.runtime_operations_coordinator.try_transition_task_state,
                task_id,
                allowed_from={
                    ProgressState.ACCEPTED,
                    ProgressState.IN_PROGRESS,
                    ProgressState.WAITING,
                    ProgressState.PAUSED,
                    ProgressState.PREPARING,
                    ProgressState.NOT_STARTED,
                    ProgressState.RETRYING,
                    ProgressState.UNDEFINED,
                },
                to_state=ProgressState.ACCEPTED,
                timestamp=datetime.now(timezone.utc).isoformat(),
                reason="Delegated task timed out waiting for custody confirmation; requeued.",
                source="worker_handback_runtime",
            ),
        )
        if not transitioned:
            return "ignored"
    else:
        requeued = await run_tm_op(
            task_manager, _requeue_lead_subtask, agent, prior_holder_agent_id, task_id
        )
        if not requeued:
            return "already_reclaimed"

    target_type_for_rules = str(
        getattr(info.meta, "to_named_agent_type", None) or getattr(agent, "named_agent_type", None) or ""
    )
    rules = effective_worker_rules(agent, target_type_for_rules, {})
    max_retries = max(1, int(getattr(rules, "max_interruptions", 3) or 3))
    history = list(getattr(getattr(info, "task", None), "execution_history", None) or ())
    prior_attempts = sum(
        1
        for entry in history
        if (getattr(entry, "details", None) or {}).get("event") == "protocol1_confirmation_timeout_redispatch"
    )
    next_attempt = prior_attempts + 1

    if next_attempt > max_retries:
        error_text = (
            f"Delegated task {task_id} timed out waiting for custody confirmation "
            f"{prior_attempts + 1} times (last holder: {prior_holder_agent_id}, reason: {reason})."
        )

        def _fail_subtask() -> None:
            current = task_manager.get_task_info(task_id)
            if current is None or is_subtask_terminal_state(current.state):
                return
            existing_errors = list(getattr(getattr(current, "task", None), "errors", None) or [])
            task_manager.update_task_result(
                task_id,
                TaskResultUpdate(errors=[*existing_errors, error_text]),
            )
            task_manager.update_main_task_state(
                task_id,
                ProgressState.FAILED,
                datetime.now(timezone.utc).isoformat(),
            )
            task_manager.bubble_subtask_result(parent_task_id, task_id)
            delegated_tasks(agent).mark_closed(
                team_id=str(agent.team_id),
                task_id=task_id,
                status=DELEGATED_FAILED,
            )
            task_manager.append_history_entry(
                parent_task_id,
                error_text,
                entry_type=TaskHistoryType.SUBTASK_EVENT,
                importance=TaskHistoryImportance.HIGH,
                related_task_id=task_id,
                details={
                    "event": "protocol1_confirmation_timeout_failed",
                    "handback_id": handback_id,
                    "prior_holder_agent_id": prior_holder_agent_id,
                    "attempts": next_attempt,
                },
            )

        await run_tm_op(task_manager, _fail_subtask)
        await _close_handback_custody(
            agent,
            task_id=task_id,
            handback_id=handback_id,
            status="confirmation_timeout_cap_exceeded",
        )
        resume_parent = getattr(agent, "resume_parent_task_if_ready", None)
        if callable(resume_parent):
            if hasattr(agent, "pending_work") and hasattr(agent, "should_exit"):
                import inspect
                from custom_agents._ports import PENDING_WORK_RUNTIME_PORT

                async def _run_resume() -> None:
                    res = resume_parent(parent_task_id)
                    if inspect.isawaitable(res):
                        await res

                PENDING_WORK_RUNTIME_PORT.require().start_owned_task(
                    agent,
                    _run_resume,
                    name=f"handback-cap-resume:{parent_task_id}",
                )
            else:
                import inspect

                res = resume_parent(parent_task_id)
                if inspect.isawaitable(res):
                    await res
        agent.logger.warning(
            "Delegated task exceeded confirmation-timeout redispatch cap and failed cleanly. "
            "event=protocol1_confirmation_timeout_cap_exceeded agent_id=%s task_id=%s "
            "parent_task_id=%s handback_id=%s attempts=%d max_retries=%d",
            agent.id,
            task_id,
            parent_task_id,
            handback_id,
            next_attempt,
            max_retries,
        )
        return "failed_cap_reached"

    target_type = getattr(info.meta, "to_named_agent_type", None)
    original_route = getattr(info.header, "to_routing_path", None)
    if target_type and not getattr(info.meta, "to_agent_name", None):
        route = (getattr(agent, "named_agent_type_queue_map", {}) or {}).get(
            target_type
        ) or f"{agent.team_id}_{target_type}"
    else:
        route = original_route or (
            f"{agent.team_id}_{target_type}" if target_type else prior_holder_agent_id
        )
    notice = TaskRedispatchNoticeV1(
        handback_id=handback_id,
        prior_disposition="not_started",
        prior_worker_agent_id=prior_holder_agent_id,
        interruption_count=next_attempt,
        interrupted_at_utc=datetime.now(timezone.utc),
        dispatched_actions=[],
    )
    from custom_agents.worker_mediation import (
        commit_pending_mediation_answers_for_redispatch,
        prepare_pending_mediation_answers_for_redispatch,
    )

    pending_lines, pending_attachments, pending_wait_ids = await asyncio.to_thread(
        prepare_pending_mediation_answers_for_redispatch,
        agent,
        subtask_id=task_id,
    )
    redispatched_task = info.task.model_copy(deep=True)
    if pending_lines or pending_attachments:
        updates: dict[str, Any] = {}
        if pending_lines:
            extra = "\n".join(pending_lines)
            base_stmt = str(redispatched_task.problem_statement or "").rstrip()
            updates["problem_statement"] = f"{base_stmt}\n\n{extra}" if base_stmt else extra
        if pending_attachments:
            existing_ids = {a.attachment_id for a in (redispatched_task.attachments or ())}
            merged = list(redispatched_task.attachments or ()) + [
                a for a in pending_attachments if a.attachment_id not in existing_ids
            ]
            updates["attachments"] = merged
        redispatched_task = redispatched_task.model_copy(update=updates)
    if (
        redispatched_task.parent_task_id
        and getattr(info.meta, "manager_escalation", None) is None
    ):
        from custom_agents.delegation_runtime import assemble_handoff_packet_for_agent

        prior_packet = getattr(redispatched_task, "worker_handoff_packet", None)
        prior_taint = getattr(prior_packet, "inherited_taint", None) if prior_packet is not None else None
        parent_info = None
        tm = getattr(agent, "task_manager", None)
        if tm is not None and callable(getattr(tm, "get_task_info", None)):
            parent_info = await run_tm_op(tm, tm.get_task_info, redispatched_task.parent_task_id)
        if parent_info is None:
            agent.logger.warning(
                "Parent task record missing while rebuilding WorkerHandoffPacketV1 for confirmation-timeout redispatch; "
                "preserving prior packet fields as fallback. "
                "event=worker_handback_rebuild_missing_parent agent_id=%s task_id=%s parent_task_id=%s",
                agent.id,
                redispatched_task.task_id,
                redispatched_task.parent_task_id,
            )
        rebuilt_packet = await asyncio.to_thread(
            assemble_handoff_packet_for_agent,
            agent,
            task=redispatched_task,
            meta=info.meta,
            parent_task_info=parent_info,
            target_named_agent_type=target_type,
            prior_handoff_packet=prior_packet,
            prior_inherited_taint=prior_taint,
        )
        redispatched_task = redispatched_task.model_copy(
            update={"worker_handoff_packet": rebuilt_packet}
        )
    envelope = MessageEnvelope(
        msg_content=redispatched_task,
        msg_header=info.header.model_copy(
            update={
                "message_id": new_id("msg_id"),
                "to_routing_path": route,
                "idempotency_key": f"redispatch:{handback_id}",
                "outbox_action_id": None,
            }
        ),
        msg_meta=info.meta.model_copy(
            update={
                "redispatch_notice": notice,
            }
        ),
    )
    await send_agent_outbound(agent, message=envelope, routing_key=route)
    if pending_wait_ids:
        await asyncio.to_thread(
            commit_pending_mediation_answers_for_redispatch,
            agent,
            subtask_id=task_id,
            wait_ids=pending_wait_ids,
        )
    await run_tm_op(
        task_manager,
        partial(
            task_manager.append_history_entry,
            task_id,
            f"Redispatched task after confirmation timeout handback {handback_id} (attempt {next_attempt}/{max_retries}).",
            entry_type=TaskHistoryType.SUBTASK_EVENT,
            importance=TaskHistoryImportance.NORMAL,
            related_task_id=parent_task_id,
            details={
                "event": "protocol1_confirmation_timeout_redispatch",
                "handback_id": handback_id,
                "prior_holder_agent_id": prior_holder_agent_id,
                "attempt": next_attempt,
            },
        )
    )
    agent.logger.warning(
        "Redispatched delegated task after protocol 1 confirmation-timeout handback. "
        "event=protocol1_confirmation_timeout_redispatched agent_id=%s task_id=%s "
        "parent_task_id=%s handback_id=%s prior_holder=%s route=%s attempt=%d",
        agent.id,
        task_id,
        parent_task_id,
        handback_id,
        prior_holder_agent_id,
        route,
        next_attempt,
    )
    return "redispatched"


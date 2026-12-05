"""Mid-turn proactive guidance and Strands-agent turn binding for UniversalAgent.

Accepted guidance reaches the model at the start of its turn or, mid-turn, at
its next tool call: ``RuntimeSteeringPlugin`` cancels that call with the
guidance text. After each model call that did not pause on a durable wait,
``custom_agents.sdk.strands.turn`` checks again before carrying out its
decision. Guidance that arrives after a decision is found when the task's
result is applied (``task_message_runtime._apply_task_processing_result``),
and the task runs again with it.

Top-level task guidance (``parent_task_id is None``) is accepted only when the
gateway vouches that it sent that exact message (key, text, replied message and
files) for this task, in this conversation, for this person
(``access_control.ownership.task_guidance_access``, checked by
``task_guidance_check``). Refused top-level guidance receives a ``REJECTED``
reply carrying ``GUIDANCE_CONTEXT_REJECTED_REASON``, logs
``event=task_steering_guidance_rejected`` (plus kept-files refusal logs via
``_refuse_steering`` if files from an earlier delivery were already kept), and
never reaches the model, task history, attachments, or subtasks; because it is
refused before files are considered, it keeps no files and logs no per-file
``sent_file_refused`` lines. Guidance forwarded by the team lead to delegated
workers (``parent_task_id is not None``) stays unsigned and is accepted as text.

The team lead (``agent.is_team_lead``) attaches a ``SignedGuidanceStatusProofV1``
(``TaskSteering.status_proof``) signed with the manager's scheduler key
(``custom_agents.task_context_runtime.scheduler_signer``) only when the incoming
guidance message passes ``access_control.ownership.guidance_message_intact``
against the verified gateway context (verified at most once per message in
``handle_task_steering_message``), binding the proof to that delivery's
``delivery_digest`` (SHA-256 of the received ``GatewayContext.task_context``).
Genuine gateway-signed refusals (such as ``another_person``,
``another_conversation``, ``TARGET_TASK_NOT_FOUND``, ``TARGET_TASK_TERMINAL``,
or disabled steering) carry a valid proof so the gateway settles them cleanly;
forged, stripped, re-addressed, or unverifiable copies receive an unsigned reply
(logging ``event=guidance_status_unsigned_refusal`` on refusals and
``event=guidance_status_unsigned_reply`` on accepted replies) so the lead cannot
be used as a signing oracle against held guidance. Each status reply leaves
``MessageHeader.idempotency_key`` unset so its unique per-reply
``MessageHeader.message_id`` becomes ``Nats-Msg-Id``; only true transport
resends of that exact envelope dedupe in JetStream, preventing forged, unsigned,
or prior-lead replies from preempting a later genuine signed reply.

When saved guidance is reconstructed from task history
(``_saved_proactive_guidance``), only entries written by this task's own
runtime count (``custom_messages.contracts.task_v1.written_by_this_task``):
subtask entries bubbled into a parent's history keep their ``details``
unchanged, so accepted, applied, and wait-boundary events on bubbled copies are
skipped alike. That prevents a worker's returned history from injecting
unsigned guidance, claiming a deduplication key, echoing forwarded guidance
back to the lead, or clearing unread parent guidance.

Files sent with accepted guidance (``TaskSteering.attachments``) are recorded
before the message is acknowledged (``_accept_sent_files``, which records them
with ``custom_agents.sent_files_runtime``). Top-level guidance reuses the
already-verified ``task_guidance_check`` decision so the signature is checked
once; a delegated task keeps no files from guidance (``DELEGATED_TASK_REASON``).
Records outside this host's upload folders are dropped too. The rest are added
to the task's conversation turn and recorded in its history, and the model sees
them by name and id with the guidance text. Guidance sent on to the task's
workers carries no files, only a line saying how many came with it and that the
team lead has them.

Files are recorded before the guidance entry itself, so a message can be
refused after its files were kept (for example, when the task ends between
its files entry and the guidance entry, or a resend arrives after the task
ended or steering was disabled). Every such refusal logs
``event=sent_files_kept_message_refused`` (or
``event=sent_files_taken_message_resend_refused`` at info level when the
task already took the guidance).
"""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence
from weakref import WeakValueDictionary

from strands.hooks import BeforeToolCallEvent, HookRegistry

from access_control.identity import guidance_delivery_digest
from access_control.ownership import (
    OwnershipDecision,
    guidance_message_integrity_reason,
    steering_context_id,
    task_guidance_access,
)
from custom_agents.conversation_attachments import (
    DELEGATED_TASK_REASON,
    TaskAttachments,
    kept_message_files,
    sent_file_lines,
)
from custom_agents.execution_lanes import is_parallel_lane
from custom_agents.message_routing import resolve_requester_routing_key
from custom_agents.prompt_context_sanitization import render_replied_message_lines
from custom_agents.sent_files_runtime import keep_sent_files
from custom_agents.task_context_runtime import (
    VerifiedMessageContext,
    scheduler_signer,
    verified_message_context,
)
from custom_agents.task_human_interaction_blockers import (
    DURABLE_WAIT_STARTED_EVENT,
    clear_human_interaction_blocker,
)
from custom_agents.timed_waits import (
    TIMED_WAIT_DEFERRED_EVENT,
    TIMED_WAIT_REFUSED_AT_START_EVENT,
    TIMED_WAIT_STARTED_EVENT,
)
from custom_messages.contracts.access_v2 import SignedGuidanceStatusProofV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import TaskSteering, written_by_this_task
from custom_messages.enums import (
    ProgressState,
    RequesterType,
    RoutingType,
    TaskHistoryImportance,
    TaskHistoryType,
    TaskSteeringStatus,
    TaskSteeringStatusCode,
    TaskSteeringType,
)
from custom_tools.runtime_context import bound_task_id, current_task_work
from id_generation import new_id
from runtime_hosting.agent_execution import current_lane
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

logger = logging.getLogger(__name__)
GUIDANCE_ACCEPTED_EVENT = "task_steering_proactive_guidance_accepted"
GUIDANCE_APPLIED_EVENT = "task_steering_proactive_guidance_applied"
GUIDANCE_CONTEXT_REJECTED_EVENT = "task_guidance_context_rejected"
GUIDANCE_REJECTED_EVENT = "task_steering_guidance_rejected"
GUIDANCE_STATUS_SIGNER_MISSING_EVENT = "guidance_status_signer_missing"
GUIDANCE_STATUS_SIGNING_FAILED_EVENT = "guidance_status_signing_failed"
GUIDANCE_STATUS_UNSIGNED_REFUSAL_EVENT = "guidance_status_unsigned_refusal"
GUIDANCE_STATUS_UNSIGNED_REPLY_EVENT = "guidance_status_unsigned_reply"
GUIDANCE_CONTEXT_REJECTED_REASON = (
    "This message could not be confirmed as sent by you through the gateway, "
    "so it was not used. Send it again."
)


def bind_turn_strands_agent(
    agent: Any,
    *,
    task_id: Optional[str],
) -> None:
    """Bind the turn's work record to its lane's Strands agent parts."""

    work = current_task_work()
    if work is None or work.task_id != task_id:
        raise RuntimeError(
            "A turn took its Strands agent outside its task's work record (runtime_context.task_work)."
        )
    lane = current_lane()
    if is_parallel_lane(lane):
        from custom_agents.execution_lanes_runtime import strands_parts_for_lane

        work.strands = strands_parts_for_lane(agent, lane)
        return
    work.strands = agent._strands_parts


def replace_strands_agent_for_current_turn(agent: Any) -> None:
    """Discard and replace the current lane's Strands agent for future turns.

    Called if a Strands invocation unexpectedly returns ``stop_reason ==
    "interrupt"`` so no later turn can reuse a paused SDK agent instance.
    Leaves ``work.strands`` on the failing turn intact so ``fail_task_after_turn_error``
    still archives the failing turn's transcript and parallel lanes never fall
    back to the main lane's agent during error cleanup.
    """

    lane = current_lane()
    work = current_task_work()
    task_id = work.task_id if work is not None else "-"
    if is_parallel_lane(lane):
        state = getattr(agent, "_parallel_lanes", None)
        if state is not None:
            state.parts.pop(lane, None)
        agent._logger.warning(
            "[%s] Discarded parallel-lane Strands agent after unexpected interrupt. "
            "event=strands_agent_replaced_after_unexpected_interrupt task_id=%s lane=%s",
            agent.id,
            task_id or "-",
            lane,
        )
        return
    previous = getattr(agent, "_strands_agent", None)
    agent._create_strands_agent()
    replacement = getattr(agent, "_strands_agent", None)
    agent._logger.warning(
        "[%s] Replaced main Strands agent after unexpected interrupt. "
        "event=strands_agent_replaced_after_unexpected_interrupt task_id=%s "
        "previous_strands_agent_id=%s replacement_strands_agent_id=%s",
        agent.id,
        task_id or "-",
        id(previous) if previous is not None else None,
        id(replacement) if replacement is not None else None,
    )


async def discard_task_steering_state(
    agent: Any,
    *,
    task_id: str,
    reason: str,
) -> bool:
    task_manager = getattr(agent, "task_manager", None)
    if task_manager is not None:
        await task_manager.operations_runtime.run(
            partial(clear_human_interaction_blocker, task_manager), task_id
        )
    return _discard_task_steering_memory(agent, task_id=task_id, reason=reason)


def _discard_task_steering_memory(
    agent: Any,
    *,
    task_id: str,
    reason: str,
) -> bool:
    """Discard in-memory steering state when a task becomes terminal."""

    proactive = getattr(agent, "_pending_proactive_task_steering", {}).pop(
        task_id, None
    )
    getattr(agent, "_consumed_task_steering_ids", {}).pop(task_id, None)
    processed = getattr(agent, "_processed_task_steering_ids", None)
    if isinstance(processed, set):
        processed.difference_update(
            {entry for entry in processed if isinstance(entry, tuple) and entry and entry[0] == task_id}
        )
    discarded = bool(proactive)
    if discarded:
        agent._logger.info(
            "[%s] Discarded task steering state for terminal task. "
            "event=task_steering_state_discarded task_id=%s reason=%s "
            "proactive_guidance_count=%s",
            agent.id,
            task_id,
            reason,
            len(proactive or ()),
        )
    return discarded


def _register_terminal_task_steering_cleanup(agent: Any) -> None:
    callback = getattr(agent, "_task_steering_terminal_callback", None)
    if callback is None:

        def callback(task_id: str, state: ProgressState, _timestamp: str) -> None:
            # This callback is inside the synchronous task transaction owner.
            clear_human_interaction_blocker(agent.task_manager, task_id)
            cleanup = partial(
                _discard_task_steering_memory,
                agent,
                task_id=task_id,
                reason=f"terminal_{state.value}",
            )
            owner_loop = agent.task_manager.operations_runtime.loop
            try:
                current_loop = asyncio.get_running_loop()
            except RuntimeError:
                current_loop = None
            if (
                owner_loop is not None
                and owner_loop.is_running()
                and current_loop is not owner_loop
            ):
                owner_loop.call_soon_threadsafe(cleanup)
            else:
                cleanup()

        agent._task_steering_terminal_callback = callback
    agent.task_manager.add_task_terminal_callback(callback)


def mid_turn_steering_config(agent: Any) -> Dict[str, Any]:
    configured = getattr(agent, "mid_turn_steering", None)
    return dict(configured or {})


def mid_turn_steering_enabled(agent: Any) -> bool:
    return bool(mid_turn_steering_config(agent).get("enabled", True))


def _steering_response(
    incoming: TaskSteering,
    *,
    status: TaskSteeringStatus,
    reason: str,
    status_code: TaskSteeringStatusCode | None = None,
    status_proof: SignedGuidanceStatusProofV1 | None = None,
) -> TaskSteering:
    return TaskSteering(
        steering_id=incoming.steering_id,
        steering_type=TaskSteeringType.STATUS,
        target_task_id=incoming.target_task_id,
        target_correlation_id=incoming.target_correlation_id,
        conversation_id=incoming.conversation_id,
        target_agent_id=incoming.target_agent_id,
        target_named_agent_type=incoming.target_named_agent_type,
        status=status,
        status_code=status_code,
        status_reason=reason,
        idempotency_key=incoming.idempotency_key,
        status_proof=status_proof,
    )


def _sign_guidance_status_proof(
    agent: Any,
    incoming: TaskSteering,
    incoming_meta: MessageMeta,
    *,
    status: TaskSteeringStatus,
    reason: str,
    status_code: TaskSteeringStatusCode | None,
    resolve_verified_context: Callable[[], VerifiedMessageContext] | None = None,
) -> SignedGuidanceStatusProofV1 | None:
    """Sign a guidance status proof only on the team lead for an intact gateway-signed message."""

    if not bool(getattr(agent, "is_team_lead", False)):
        return None
    raw_correlation_id = getattr(incoming_meta, "msg_correlation_id", None)
    correlation_id = str(raw_correlation_id or "").strip()
    if not correlation_id:
        return None
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    verified = (
        resolve_verified_context()
        if resolve_verified_context is not None
        else verified_message_context(
            incoming_meta, team_id=team_id, event=GUIDANCE_CONTEXT_REJECTED_EVENT
        )
    )
    integrity_reason = guidance_message_integrity_reason(
        verified.context, incoming, raw_correlation_id
    )
    if integrity_reason is not None:
        event = (
            GUIDANCE_STATUS_UNSIGNED_REFUSAL_EVENT
            if status != TaskSteeringStatus.ACCEPTED
            else GUIDANCE_STATUS_UNSIGNED_REPLY_EVENT
        )
        agent._logger.warning(
            "[%s] Sent an unsigned guidance status reply because the incoming gateway context could not be "
            "verified or did not match the message; the gateway will keep any held copy until resolved. "
            "event=%s correlation_id=%s steering_id=%s status=%s reason=%s error=%s",
            agent.id,
            event,
            correlation_id,
            incoming.steering_id,
            status.value,
            integrity_reason,
            verified.error or "none",
        )
        return None
    signer = scheduler_signer()
    if signer is None:
        agent._logger.warning(
            "[%s] No scheduler signing key is configured; sending an unsigned guidance status reply that "
            "the gateway will ignore. event=%s correlation_id=%s steering_id=%s status=%s",
            agent.id,
            GUIDANCE_STATUS_SIGNER_MISSING_EVENT,
            correlation_id,
            incoming.steering_id,
            status.value,
        )
        return None
    agent_id = str(getattr(agent, "id", "") or "").strip()
    signed_context = getattr(getattr(incoming_meta, "gateway_context", None), "task_context", None)
    if not team_id or not agent_id or signed_context is None:
        agent._logger.warning(
            "[%s] Missing team_id, agent_id, or signed task_context when signing a guidance status reply; "
            "sending an unsigned reply that the gateway will ignore. event=%s correlation_id=%s "
            "steering_id=%s status=%s team_id=%s agent_id=%s has_signed_context=%s",
            agent_id or "-",
            GUIDANCE_STATUS_SIGNING_FAILED_EVENT,
            correlation_id,
            incoming.steering_id,
            status.value,
            team_id or "-",
            agent_id or "-",
            signed_context is not None,
        )
        return None
    try:
        return signer.issue_guidance_status(
            team_id=team_id,
            agent_id=agent_id,
            correlation_id=correlation_id,
            steering_context_id=steering_context_id(incoming),
            delivery_digest=guidance_delivery_digest(signed_context),
            target_task_id=incoming.target_task_id,
            status=status,
            status_code=status_code,
            status_reason=reason,
        )
    except Exception as exc:  # noqa: BLE001 - still send the unsigned reply
        agent._logger.warning(
            "[%s] Could not sign a guidance status reply; sending an unsigned reply that the gateway will "
            "ignore. event=%s correlation_id=%s steering_id=%s status=%s error_type=%s error=%s",
            agent_id,
            GUIDANCE_STATUS_SIGNING_FAILED_EVENT,
            correlation_id,
            incoming.steering_id,
            status.value,
            type(exc).__name__,
            exc,
        )
        return None


async def _find_target_task_info(agent: Any, steering: TaskSteering) -> Any:
    if steering.target_task_id:
        task_info = await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_task_info, steering.target_task_id
        )
        # An explicit subtask id is authoritative. Siblings share correlation
        # ids, so falling back would apply guidance to the wrong task.
        return task_info
    return await agent.task_manager.operations_runtime.run(
        agent.task_manager.find_task_info_by_correlation_id,
        steering.target_correlation_id,
    )


async def _send_steering_status_response(
    agent: Any,
    incoming: TaskSteering,
    incoming_header: MessageHeader,
    incoming_meta: MessageMeta,
    *,
    status: TaskSteeringStatus,
    reason: str,
    status_code: TaskSteeringStatusCode | None = None,
    resolve_verified_context: Callable[[], VerifiedMessageContext] | None = None,
) -> None:
    if not getattr(incoming_meta, "is_response_requested", False):
        return
    routing_key = await resolve_requester_routing_key(
        incoming_header=incoming_header,
        incoming_meta=incoming_meta,
        agent_id_by_name=agent._agent_id_by_name,
        named_agent_type_queue_map=agent.named_agent_type_queue_map,
        team_id=agent.team_id,
        logger=agent._logger,
        agent_id=agent.id,
        repair_recorder=getattr(agent, "_record_runtime_repair_anomaly", None),
    )
    if not routing_key:
        return
    status_proof = _sign_guidance_status_proof(
        agent,
        incoming,
        incoming_meta,
        status=status,
        reason=reason,
        status_code=status_code,
        resolve_verified_context=resolve_verified_context,
    )
    response = _steering_response(
        incoming,
        status=status,
        reason=reason,
        status_code=status_code,
        status_proof=status_proof,
    )
    envelope = MessageEnvelope(
        msg_content=response,
        msg_header=MessageHeader(
            from_agent_id=agent.id,
            to_routing_path=routing_key,
            response_routing_key=None,
            agent_signature="",
            # Leave idempotency_key unset so each status reply uses its unique
            # per-reply message_id as Nats-Msg-Id. A predictable shared key on
            # the durable response stream lets a forged, unsigned, or prior-lead
            # reply suppress the genuine signed reply for the JetStream
            # duplicate window; the gateway settles held guidance idempotently.
        ),
        msg_meta=MessageMeta(
            from_agent_name=agent.name,
            msg_correlation_id=getattr(incoming_meta, "msg_correlation_id", None),
            conversation_id=incoming.conversation_id
            or getattr(incoming_meta, "conversation_id", None),
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
        ),
    )
    await agent.team_comms.send_message(message=envelope, routing_key=routing_key)


async def _record_guidance_history(
    agent: Any, task_id: str, steering: TaskSteering, *, applied: bool = False
) -> bool:
    text = steering.guidance_text or ""
    summary = (
        "Mid-turn proactive steering applied: "
        if applied
        else "Mid-turn proactive steering accepted: "
    )
    entry = await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        task_id,
        summary + text,
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": GUIDANCE_APPLIED_EVENT
            if applied
            else GUIDANCE_ACCEPTED_EVENT,
            "steering_id": steering.steering_id,
            "conversation_id": steering.conversation_id,
            "dedupe_key": steering.idempotency_key or steering.steering_id,
            **({"steering": steering.model_dump(mode="json")} if not applied else {}),
        },
    )
    return entry is not None


def task_guidance_check(
    task_info: Any,
    steering: TaskSteering,
    meta: Any,
    *,
    team_id: str,
    verified: VerifiedMessageContext | None = None,
) -> tuple[OwnershipDecision, str | None]:
    """Whether top-level ``steering`` and its files are vouched for by the gateway.

    Top-level guidance and any files it carries are decided together by
    ``access_control.ownership.task_guidance_access`` against the gateway's
    signed context bound to ``steering_context_id(steering)``. Returns the
    decision and any signature-verification error text (for logging only).
    """

    resolved = (
        verified
        if verified is not None
        else verified_message_context(meta, team_id=team_id, event=GUIDANCE_CONTEXT_REJECTED_EVENT)
    )
    conversation_id = str(getattr(task_info.meta, "conversation_id", None) or "").strip() or None
    decision = task_guidance_access(
        sender=resolved.context,
        task_id=task_info.task.task_id,
        conversation_id=conversation_id,
        person_id=getattr(task_info, "owner_person_id", None),
        message_context_id=steering_context_id(steering),
    )
    return decision, resolved.error


def _log_rejected_guidance(
    agent: Any,
    task_info: Any,
    steering: TaskSteering,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    reason: str,
    verify_error: str | None,
) -> None:
    """Emit the structured warning for a refused top-level guidance message."""

    sender = (
        str(getattr(msg_header, "from_agent_id", "") or "").strip()
        or str(getattr(msg_meta, "from_agent_name", "") or "").strip()
        or "-"
    )
    conversation_id = (
        steering.conversation_id
        or getattr(msg_meta, "conversation_id", None)
        or getattr(task_info.meta, "conversation_id", None)
        or "-"
    )
    if verify_error:
        agent._logger.warning(
            "[%s] Refused top-level task guidance without a matching gateway-signed context. "
            "event=%s task_id=%s sender=%s reason=%s steering_id=%s conversation_id=%s error=%s",
            agent.id,
            GUIDANCE_REJECTED_EVENT,
            task_info.task.task_id,
            sender,
            reason,
            steering.steering_id,
            conversation_id,
            verify_error,
        )
        return
    agent._logger.warning(
        "[%s] Refused top-level task guidance without a matching gateway-signed context. "
        "event=%s task_id=%s sender=%s reason=%s steering_id=%s conversation_id=%s",
        agent.id,
        GUIDANCE_REJECTED_EVENT,
        task_info.task.task_id,
        sender,
        reason,
        steering.steering_id,
        conversation_id,
    )


async def _accept_sent_files(
    agent: Any,
    task_info: Any,
    steering: TaskSteering,
    *,
    files_decision: Optional[OwnershipDecision] = None,
) -> Optional[TaskSteering]:
    """``steering`` with only the files that were kept, after recording them; None when the task is gone."""

    if not steering.attachments:
        return steering
    if task_info.task.parent_task_id is not None:
        decision = OwnershipDecision(False, DELEGATED_TASK_REASON)
    elif files_decision is not None:
        decision = files_decision
    else:
        raise RuntimeError(
            "Top-level guidance files require the verified decision from task_guidance_check."
        )
    kept = await keep_sent_files(
        agent,
        task_info,
        steering.attachments,
        decision,
        message_id=steering.steering_id,
        message_type=steering.steering_type.value,
        subject="a guidance",
    )
    return steering.model_copy(update={"attachments": kept}) if kept is not None else None


async def _keep_guidance(
    agent: Any,
    task_info: Any,
    steering: TaskSteering,
    *,
    files_decision: Optional[OwnershipDecision] = None,
) -> tuple[Optional[TaskSteering], list[UserTaskAttachment]]:
    """The guidance as taken (None when its task is gone), and the files this delivery kept for it."""

    task_id = task_info.task.task_id
    accepted = await _accept_sent_files(
        agent, task_info, steering, files_decision=files_decision
    )
    if accepted is None:
        return None, []
    if not await _record_guidance_history(agent, task_id, accepted, applied=False):
        # The task ended between its files entry and the guidance entry.
        return None, list(accepted.attachments)
    return accepted, list(accepted.attachments)


def _warn_files_kept_for_refused_message(
    agent: Any, task_info: Any, steering: TaskSteering, kept_now: Sequence[UserTaskAttachment] = ()
) -> None:
    """Log that a guidance being refused had its files kept already (module docstring)."""

    if task_info is None:
        return
    kept = {attachment.attachment_id: attachment for attachment in kept_now}
    for attachment in kept_message_files(task_info.task, steering.steering_id):
        kept.setdefault(attachment.attachment_id, attachment)
    if not kept:
        return
    if not kept_now and _message_was_taken(task_info, steering):
        agent._logger.info(
            "A resend of a message the task already took was refused; its files stay with the task. "
            "event=sent_files_taken_message_resend_refused task_id=%s steering_id=%s attachment_ids=%s",
            task_info.task.task_id,
            steering.steering_id,
            ",".join(kept),
        )
        return
    agent._logger.warning(
        "A message was refused after its files were kept: they stay on the task's conversation turn and "
        "among its files, but the person is told the message was not used. "
        "event=sent_files_kept_message_refused task_id=%s steering_id=%s steering_type=%s attachment_ids=%s",
        task_info.task.task_id,
        steering.steering_id,
        steering.steering_type.value,
        ",".join(kept),
    )


def _message_was_taken(task_info: Any, steering: TaskSteering) -> bool:
    """Whether the task's history records this guidance as taken."""

    if steering.steering_type == TaskSteeringType.PROACTIVE_GUIDANCE:
        _pending, taken = _saved_proactive_guidance(task_info)
        return (steering.idempotency_key or steering.steering_id) in taken
    return False


async def _refuse_steering(
    agent: Any,
    steering: TaskSteering,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    status: TaskSteeringStatus,
    reason: str,
    status_code: TaskSteeringStatusCode | None = None,
    task_info: Any = None,
    kept_now: Sequence[UserTaskAttachment] = (),
    resolve_verified_context: Callable[[], VerifiedMessageContext] | None = None,
) -> None:
    """Refuse a guidance message, logging when files of it were already kept for its task."""

    if steering.attachments:
        if task_info is None:
            task_info = await _find_target_task_info(agent, steering)
        _warn_files_kept_for_refused_message(agent, task_info, steering, kept_now)
    await _send_steering_status_response(
        agent,
        steering,
        msg_header,
        msg_meta,
        status=status,
        reason=reason,
        status_code=status_code,
        resolve_verified_context=resolve_verified_context,
    )


async def _forward_proactive_guidance_to_pending_subtasks(
    agent: Any,
    task_id: str,
    steering: TaskSteering,
    msg_meta: MessageMeta,
) -> int:
    get_pending_subtasks = getattr(agent.task_manager, "get_pending_subtasks", None)
    send_operational_message = getattr(agent, "_send_operational_message", None)
    if not callable(get_pending_subtasks) or not callable(send_operational_message):
        return 0

    forwarded_count = 0
    for subtask_info in (
        await agent.task_manager.operations_runtime.run(get_pending_subtasks, task_id)
        or []
    ):
        subtask = getattr(subtask_info, "task", None)
        subtask_meta = getattr(subtask_info, "meta", None)
        if subtask is None or not getattr(subtask, "task_id", None):
            continue
        target_named_agent_type = getattr(subtask_meta, "to_named_agent_type", None)
        target_agent_name = getattr(subtask_meta, "to_agent_name", None)
        if not target_named_agent_type and not target_agent_name:
            continue

        forwarded = TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            target_task_id=subtask.task_id,
            target_correlation_id=getattr(subtask_meta, "msg_correlation_id", None)
            or steering.target_correlation_id,
            conversation_id=steering.conversation_id
            or getattr(msg_meta, "conversation_id", None),
            target_named_agent_type=target_named_agent_type,
            guidance_text=_forwarded_guidance_text(steering),
            attachments=[],
            replied_message=(
                steering.replied_message.model_copy(deep=True)
                if steering.replied_message is not None
                else None
            ),
            status=TaskSteeringStatus.PENDING,
            expires_at=steering.expires_at,
            idempotency_key=f"{steering.idempotency_key or steering.steering_id}:{subtask.task_id}",
        )
        envelope = MessageEnvelope(
            msg_content=forwarded,
            msg_header=MessageHeader(
                from_agent_id=agent.id,
                to_routing_path=RoutingType.ALL_AGENTS_ROUTE,
                response_routing_key=None,
                agent_signature="",
                idempotency_key=forwarded.idempotency_key or forwarded.steering_id,
            ),
            msg_meta=MessageMeta(
                from_agent_name=agent.name,
                to_agent_name=target_agent_name,
                to_named_agent_type=target_named_agent_type,
                msg_correlation_id=new_id("corr_id"),
                conversation_id=forwarded.conversation_id,
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=False,
                request_timezone=getattr(msg_meta, "request_timezone", None),
            ),
        )
        await send_operational_message(envelope)
        forwarded_count += 1

    if forwarded_count:
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.append_history_entry,
            task_id,
            f"Forwarded mid-turn proactive steering to {forwarded_count} active delegated subtask(s).",
            entry_type=TaskHistoryType.SUBTASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "event": "task_steering_forwarded_to_subtasks",
                "steering_id": steering.steering_id,
                "forwarded_count": forwarded_count,
            },
        )
    return forwarded_count


GUIDANCE_FILES_NOT_OPENABLE_LINE = (
    "{count} file(s) sent with this guidance were saved before files were recorded, so they cannot be opened; "
    "if the task needs them, ask the person to send them again."
)
FORWARDED_GUIDANCE_FILES_LINE = "{count} file(s) came with this guidance; the team lead has them."


async def handle_task_steering_message(
    agent: Any,
    steering: TaskSteering,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
) -> None:
    """Apply proactive guidance to one of this agent's tasks, or answer why it cannot."""

    if steering.steering_type == TaskSteeringType.STATUS:
        return

    verified_context: VerifiedMessageContext | None = None

    def resolve_verified_context() -> VerifiedMessageContext:
        nonlocal verified_context
        if verified_context is None:
            verified_context = verified_message_context(
                msg_meta,
                team_id=str(getattr(agent, "team_id", "") or ""),
                event=GUIDANCE_CONTEXT_REJECTED_EVENT,
            )
        return verified_context

    if not mid_turn_steering_enabled(agent):
        await _refuse_steering(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.REJECTED,
            reason="Mid-turn steering is disabled for this agent.",
            resolve_verified_context=resolve_verified_context,
        )
        return

    task_info = await _find_target_task_info(agent, steering)
    if task_info is None:
        await _send_steering_status_response(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.STALE,
            reason="Target task was not found.",
            status_code=TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND,
            resolve_verified_context=resolve_verified_context,
        )
        return

    task_id = task_info.task.task_id
    if await agent.task_manager.operations_runtime.run(
        agent.task_manager.is_terminal_state, task_info.state
    ):
        await _refuse_steering(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.STALE,
            reason="Target task is already terminal.",
            status_code=TaskSteeringStatusCode.TARGET_TASK_TERMINAL,
            task_info=task_info,
            resolve_verified_context=resolve_verified_context,
        )
        return

    if steering.steering_type != TaskSteeringType.PROACTIVE_GUIDANCE:
        await _send_steering_status_response(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.REJECTED,
            reason=f"Unsupported steering type: {steering.steering_type}",
            resolve_verified_context=resolve_verified_context,
        )
        return

    guidance_decision: Optional[OwnershipDecision] = None
    if task_info.task.parent_task_id is None:
        guidance_decision, verify_error = task_guidance_check(
            task_info,
            steering,
            msg_meta,
            team_id=str(getattr(agent, "team_id", "") or ""),
            verified=resolve_verified_context(),
        )
        if not guidance_decision.allowed:
            _log_rejected_guidance(
                agent,
                task_info,
                steering,
                msg_header,
                msg_meta,
                reason=guidance_decision.reason,
                verify_error=verify_error,
            )
            await _refuse_steering(
                agent,
                steering,
                msg_header,
                msg_meta,
                status=TaskSteeringStatus.REJECTED,
                reason=GUIDANCE_CONTEXT_REJECTED_REASON,
                task_info=task_info,
                resolve_verified_context=resolve_verified_context,
            )
            return

    seen = agent._processed_task_steering_ids
    dedupe_key = steering.idempotency_key or steering.steering_id
    seen_key = (task_id, dedupe_key)
    _saved_guidance, saved_keys = _saved_proactive_guidance(task_info)
    if seen_key in seen or dedupe_key in saved_keys:
        await _send_steering_status_response(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.ACCEPTED,
            reason="Duplicate steering event ignored.",
            resolve_verified_context=resolve_verified_context,
        )
        return

    if not (steering.guidance_text or "").strip():
        await _send_steering_status_response(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.REJECTED,
            reason="Proactive guidance must include guidance_text.",
            resolve_verified_context=resolve_verified_context,
        )
        return
    accepted, kept_now = await _keep_guidance(
        agent, task_info, steering, files_decision=guidance_decision
    )
    if accepted is None:
        await _refuse_steering(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.STALE,
            reason="This agent no longer holds the target task.",
            status_code=TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND,
            task_info=task_info,
            kept_now=kept_now,
            resolve_verified_context=resolve_verified_context,
        )
        return
    seen.add(seen_key)
    agent._pending_proactive_task_steering.setdefault(task_id, []).append(accepted)
    forwarded_count = await _forward_proactive_guidance_to_pending_subtasks(
        agent,
        task_id,
        accepted,
        msg_meta,
    )
    reason = (
        f"Proactive steering accepted and forwarded to {forwarded_count} active delegated subtask(s)."
        if forwarded_count
        else "Proactive steering accepted and will apply at the next safe checkpoint."
    )
    await _send_steering_status_response(
        agent,
        steering,
        msg_header,
        msg_meta,
        status=TaskSteeringStatus.ACCEPTED,
        reason=reason,
        resolve_verified_context=resolve_verified_context,
    )


_DURABLE_WAIT_BOUNDARY_EVENTS = frozenset(
    {
        DURABLE_WAIT_STARTED_EVENT,
        TIMED_WAIT_STARTED_EVENT,
        TIMED_WAIT_REFUSED_AT_START_EVENT,
        TIMED_WAIT_DEFERRED_EVENT,
    }
)


def _saved_proactive_guidance(
    task_info: Any,
    batch_exists: Callable[[str], bool] = lambda _batch_id: False,
) -> tuple[dict[str, TaskSteering], set[str]]:
    """Keep this task's own guidance until the turn that read it records a durable decision or wait.

    Task history is stored per task (incoming request history is dropped at
    admission, and subtask history copies bubbled into a parent keep their
    ``details`` unchanged and are skipped via ``written_by_this_task`` for
    accepted, applied, and wait-boundary events alike).
    """

    pending: dict[str, TaskSteering] = {}
    seen: set[str] = set()
    read_by_turn: set[str] = set()
    for entry in getattr(getattr(task_info, "task", None), "execution_history", []) or []:
        details = getattr(entry, "details", None) or {}
        if not written_by_this_task(entry, details):
            continue
        event = details.get("event")
        if (
            (event == "turn_action_batch_prepared" and batch_exists(details.get("batch_id", "")))
            or event in _DURABLE_WAIT_BOUNDARY_EVENTS
        ):
            for key in read_by_turn:
                pending.pop(key, None)
            read_by_turn.clear()
            continue
        if event not in {GUIDANCE_ACCEPTED_EVENT, GUIDANCE_APPLIED_EVENT}:
            continue
        key = str(details.get("dedupe_key") or details.get("steering_id") or "")
        if not key:
            continue
        seen.add(key)
        if event == GUIDANCE_APPLIED_EVENT:
            read_by_turn.add(key)
        elif "steering" in details:
            pending[key] = TaskSteering.model_validate(details["steering"])
    return pending, seen


def _guidance_consume_lock(agent: Any, task_id: str) -> asyncio.Lock:
    """Per-task lock preventing concurrent sibling tool calls from consuming the same guidance twice."""

    locks = getattr(agent, "_proactive_guidance_consume_locks", None)
    if locks is None:
        locks = WeakValueDictionary()
        agent._proactive_guidance_consume_locks = locks
    lock = locks.get(task_id)
    if lock is None:
        lock = asyncio.Lock()
        locks[task_id] = lock
    return lock


def _pending_guidance_state(manager: Any, task_id: str) -> tuple[dict[str, TaskSteering], frozenset[str]]:
    """The task's saved guidance not yet read by a decided turn, and the ids of the files it may open."""

    info = manager.get_task_info(task_id)
    pending, _seen = _saved_proactive_guidance(
        info,
        lambda batch_id: manager.get_turn_action_batch(batch_id) is not None,
    )
    openable = frozenset(attachment.attachment_id for attachment in TaskAttachments.load(info, None).own)
    return pending, openable


async def consume_pending_proactive_guidance_message(
    agent: Any, task_id: Optional[str]
) -> str:
    """Return queued proactive guidance as a prompt-ready block and mark it applied."""

    if not task_id:
        return ""
    async with _guidance_consume_lock(agent, task_id):
        saved, openable = await agent.task_manager.operations_runtime.run(
            partial(_pending_guidance_state, agent.task_manager), task_id
        )
        if not hasattr(agent, "_consumed_task_steering_ids"):
            agent._consumed_task_steering_ids = {}
        consumed = agent._consumed_task_steering_ids.setdefault(task_id, set())
        guidance_by_key = {
            item.idempotency_key or item.steering_id: item
            for item in agent._pending_proactive_task_steering.get(task_id, [])
        }
        guidance_by_key.update(saved)
        guidance_by_key = {key: item for key, item in guidance_by_key.items() if key not in consumed}
        guidance = list(guidance_by_key.values())
        if not guidance:
            return ""
        claimed_keys = set(guidance_by_key)
        consumed.update(claimed_keys)
        try:
            text = await _guidance_block(agent, task_id, guidance, openable)
        except Exception:
            consumed.difference_update(claimed_keys)
            raise
        remaining = [
            item
            for item in agent._pending_proactive_task_steering.get(task_id, [])
            if (item.idempotency_key or item.steering_id) not in claimed_keys
        ]
        if remaining:
            agent._pending_proactive_task_steering[task_id] = remaining
        else:
            agent._pending_proactive_task_steering.pop(task_id, None)
        return text


class RuntimeSteeringPlugin:
    """Apply queued proactive task guidance at Strands safe checkpoints.

    Waiting guidance cancels the next tool call with its text so the model
    reads it before going on. Because every durable wait ends the turn cleanly
    and resumes on a fresh turn, there are no in-process resumed tool calls.
    """

    name = "runtime_steering"

    def __init__(self, agent: Any) -> None:
        self.runtime_agent = agent
        _register_terminal_task_steering_cleanup(agent)

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before_tool_call)

    async def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        agent = self.runtime_agent
        if not mid_turn_steering_enabled(agent):
            return
        config = mid_turn_steering_config(agent)
        if not bool(config.get("apply_proactive_guidance_before_tools", True)):
            return
        task_id = bound_task_id()
        text = await consume_pending_proactive_guidance_message(agent, task_id)
        if not text:
            return
        from custom_tools.runtime_context import mark_guidance_cancelled_tool_call

        mark_guidance_cancelled_tool_call()
        event.cancel_tool = (
            "Tool call cancelled because new requester steering arrived while this task was in flight. "
            "You MUST incorporate this guidance immediately before deciding whether to retry the tool or choose a different path.\n"
            f"{text}"
        )


def _guidance_file_lines(item: TaskSteering, openable: frozenset[str]) -> list[str]:
    """The lines naming a guidance's files: those the task can open by id, and how many others it cannot."""

    named = [attachment for attachment in item.attachments if attachment.attachment_id in openable]
    lines = sent_file_lines(named, subject="guidance")
    not_openable = len(item.attachments) - len(named)
    if not_openable:
        lines.append(GUIDANCE_FILES_NOT_OPENABLE_LINE.format(count=not_openable))
    return lines


def _forwarded_guidance_text(steering: TaskSteering) -> str:
    """A guidance's text as the lead sends it on to its workers, saying how many files came with it."""

    text = steering.guidance_text or ""
    if not steering.attachments:
        return text
    return f"{text}\n\n{FORWARDED_GUIDANCE_FILES_LINE.format(count=len(steering.attachments))}"


async def _guidance_block(
    agent: Any, task_id: Optional[str], guidance: List[TaskSteering], openable: frozenset[str]
) -> str:
    """The guidance as the model reads it, after recording that a turn read each one."""

    lines = []
    for item in guidance:
        if task_id:
            if not await _record_guidance_history(agent, task_id, item, applied=True):
                raise RuntimeCustodyLost(agent.id, CustodyStore.TASK_RUNTIME)
        lines.append(f"- {item.guidance_text}")
        lines.extend(f"  {line}" for line in _guidance_file_lines(item, openable))
        if item.replied_message is not None:
            lines.extend(
                f"  {line}"
                for line in render_replied_message_lines(
                    item.replied_message, subject="guidance"
                )
            )
    return "\n".join(lines)

"""Mid-turn steering helpers for UniversalAgent.

Accepted guidance reaches the model at the start of its turn or, mid-turn, at
its next new tool call: ``RuntimeSteeringPlugin`` cancels that call with the
guidance text. After each call to the agent that did not pause, the turn
checks again before carrying out its decision: a fresh turn in
``custom_agents.sdk.strands.turn``, a resumed one in
``_call_until_guidance_read``. A call that paused is handed on without the
check: a paused Strands agent takes only interrupt answers, so the guidance
waits for the resumed turn. The decision is not always a tool call
(providers that enforce structured output themselves answer Strands' forced
decision as JSON text), so this check is what keeps a final answer from going
out before the guidance is read. Guidance that arrives after it is found when
the task's result is applied
(``task_message_runtime._apply_task_processing_result``), after the decision's
actions were carried out, and the task runs again with it. A tool call
resuming after its pause (``set_up_tools``, ``request_access``,
``apply_change``, any local Strands interrupt) is not a new call: it runs with
its answer and the model gets its real result, while the guidance waits for
the next new call or the check after the call
(``custom_agents.sdk.strands.paused_tool_calls`` tells such a call apart).
Cancelling it threw away the answer the task waited for. So a change approved
in the Inbox while guidance waits is applied before the model reads it; people
stop such a change by declining it or stopping the request.

Files sent with a guidance or an answer (``TaskSteering.attachments``) are
accepted before the message is acknowledged (``_accept_sent_files``, which
records them with ``custom_agents.sent_files_runtime``), and
only after the handler decided to take the message. They are kept only when
the gateway vouches that it sent them with this message for this task
(``steering_files_check``: the message's own signed context names the task,
its conversation and its person, and its id is bound to this message's key
and these files); a delegated task keeps none. Records outside this host's upload folder are
dropped too. The rest are added to the task's conversation turn and recorded
in its history, and the model sees them by name and id with the guidance or
answer text. They then stay usable by id after the guidance is read and after
a restart (``custom_agents.conversation_attachments``). Guidance sent on to
the task's workers carries no files, only a line saying how many came with it
and that the team lead has them: a worker's files are the ones its
delegation named. A guidance the lead took before the update and restores
from its history names only files the task can open by id; any others were
saved before files were recorded, and the block says how many, so the model
can ask for them again.

Files are recorded before the message itself, so a message can be refused
after its files were kept. That happens when (1) a guidance's task ends
between its files entry and the guidance entry; (2) an interrupt answer's
live session ends while its files are recorded, with the restart fallback
off; or (3) an earlier delivery of the same message recorded its files and
then failed or stopped before the message itself was recorded (a store
error, a restart), and the gateway's resend is refused: its task has ended,
no live session is left for an answer with the restart fallback off, or
mid-turn steering was turned off meanwhile. The files then stay on the turn
and among the task's files while the person is told the message was not
used. Every such refusal logs ``event=sent_files_kept_message_refused`` with
the task, the message and the files (``_refuse_steering``: the files this
delivery kept, and those the task's history records for the message's
``steering_id``, which resends keep). A resend whose task is no longer held
here at all cannot read its record and logs nothing; its files stay on the
conversation turn. A resend of a message the task already took (its guidance
entry, or its answer's resumed turn or recovery entry, is in the history) can
be refused too, when its task has ended or steering was turned off; nothing
was lost, so that only logs ``event=sent_files_taken_message_resend_refused``
at info level (``_message_was_taken``).
"""

from __future__ import annotations

import logging
import asyncio
from functools import partial
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

from strands.hooks import BeforeToolCallEvent, HookRegistry

from custom_agents.commit_flushes import flush_local_pause_commits
from custom_agents.conversation_attachments import (
    TaskAttachments,
    kept_message_files,
    sent_file_lines,
    steering_files_check,
)
from custom_agents.message_routing import resolve_requester_routing_key
from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.prompt_context_sanitization import render_replied_message_lines
from custom_agents.verified_sender import render_fenced_message_content
from custom_agents.requester_waits import (
    ANSWER_TAKEN_EVENTS,
    INTERRUPT_REQUEST_EVENT,
    INTERRUPT_RESPONSE_RECOVERY_EVENT,
    INTERRUPT_RESUMED_EVENT,
    INTERRUPT_WAITS_ON_REQUESTER_KEY,
    RUNNING_STATES,
    waits_on_requester,
)
from custom_agents.conversation_runtime import record_turn_attachments
from custom_agents.provider_error_runtime import ProviderTimeoutError, is_provider_timeout_error
from custom_agents.sent_files_runtime import keep_sent_files
from custom_agents.sdk.strands.paused_tool_calls import PausedToolCalls, call_paused
from custom_agents.sdk.strands.turn import late_guidance_instruction
from custom_agents.sdk.strands.turn_tool_stop import (
    TURN_CANCELLED_REASON,
    invoke_with_tool_stop,
    stop_tool_calls,
)
from custom_agents.task_runtime_state import TurnStartNotes
from custom_agents.execution_lanes import is_parallel_lane
from custom_tools.runtime_context import TaskWork, bound_task_id, current_task_work, task_work
from runtime_hosting.agent_execution import current_lane
from custom_tools.tool_stop import ToolStop
from custom_agents.turn_action_refusal import TurnActionRefused
from custom_agents.turn_failure_runtime import UnroutableTaskInterruptError, settle_failed_turn
from custom_agents.turn_action_outbox_runtime import TurnActionRecoveryScheduled
from custom_agents.timed_waits import TIMED_WAIT_KIND, TIMED_WAIT_RESPONSE_KIND
from custom_agents.tool_setup_runs import TOOL_SETUP_RUN_KIND, TOOL_SETUP_RUN_RESPONSE_KIND
from custom_agents.task_human_interaction_blockers import (
    ACCESS_REQUEST_BLOCKER,
    clear_answered_blocker,
    clear_human_interaction_blocker,
    record_human_interaction_blocker,
)
from custom_agents.task_state_transitions import clear_answered_blocker_with_resume_note
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import (
    ACCESS_REQUEST_ID_KEY,
    ACCESS_REQUEST_IDS_KEY,
    ACCESS_REQUEST_INTERRUPT_KIND,
    Task,
    TaskSteering,
    TaskSteeringInterruptRecord,
    access_interrupt_request_ids,
)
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
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

logger = logging.getLogger(__name__)
GUIDANCE_ACCEPTED_EVENT = "task_steering_proactive_guidance_accepted"
GUIDANCE_APPLIED_EVENT = "task_steering_proactive_guidance_applied"
# ``details`` key of an accepted guidance's history entry that holds the whole
# ``TaskSteering`` (``_record_guidance_history``); restart rebuilds pending
# guidance from it, and the upgrade notice reads the files releases before
# 0.9.12 kept only there (``custom_agents.stuck_tasks``).
GUIDANCE_STEERING_KEY = "steering"
# History events that record an interrupt answer as taken live in
# ``custom_agents.requester_waits`` so the holder and team services agree on when a
# requester wait ends (C13).
_ANSWER_TAKEN_EVENTS = ANSWER_TAKEN_EVENTS


@dataclass
class StrandsInterruptedTurnSession:
    """In-memory state needed to resume a live Strands interrupt.

    ``strands`` is the paused turn's Strands agent with its tool state
    (``custom_agents.strands_parts.StrandsParts``); the resumed turn calls it
    again, and no other turn may use it until then.
    """

    task_id: str
    strands: Any
    invoke_kwargs: Dict[str, Any]
    # The paused turn's callback handler: its tool-call limit and activity
    # reports carry on in the resumed call (sdk.strands.turn_tool_stop).
    callback_handler: Callable[..., None]
    full_prompt: str
    msg_content: Any
    msg_header: MessageHeader
    msg_meta: MessageMeta
    created_at: str
    interrupts: List[TaskSteeringInterruptRecord]
    steering_id: Optional[str] = None
    # What the paused turn read at its start; the resumed turn's decision
    # releases it (TurnStartNotes). Lost with the session at a restart, when
    # the notes are still saved and the task's fresh turn reads them again.
    start_notes: Optional[TurnStartNotes] = None
    # True once ``_resume_interrupted_task_turn`` has popped the answer and is running
    # the resumed turn. Keeps follow-up messages out of ``_pending_interrupt_responses``
    # while the session still holds ``strands`` for rotation tracking (C13).
    resuming: bool = False
    # Durable recovery directive written when an interrupt answer is taken for live resume (CON-3),
    # released via TurnStartNotes once the resumed turn runs.
    pending_recovery_directive: Optional[str] = None

    @property
    def strands_agent(self) -> Any:
        return self.strands.agent


def _session_holders(agent: Any, parts: Any) -> list[str]:
    """The tasks whose interrupted sessions hold ``parts`` until they resume."""

    return sorted(
        session_task_id
        for session_task_id, session in dict(
            getattr(agent, "_interrupted_turn_sessions", {}) or {}
        ).items()
        if session.strands is parts
    )


def ensure_fresh_strands_agent_for_new_turn(
    agent: Any,
    *,
    task_id: Optional[str],
) -> bool:
    """Give a new turn its lane's Strands agent, never one an interrupted session holds.

    The turn's work record gets the parts it calls (``runtime_context.TaskWork``).
    A paused turn keeps its Strands agent for its resume, and an agent left
    with interrupt state no session will resume (``replace_before_next_turn``)
    is not reused; either way the main agent is rebuilt first. Returns
    whether it was.
    """

    work = current_task_work()
    if work is None or work.task_id != task_id:
        raise RuntimeError("A turn took its Strands agent outside its task's work record (runtime_context.task_work).")
    lane = current_lane()
    if is_parallel_lane(lane):
        # A parallel request's turn calls its lane's own agent, built afresh
        # when an interrupt still holds the old one (execution_lanes_runtime.strands_parts_for_lane).
        from custom_agents.execution_lanes_runtime import strands_parts_for_lane

        work.strands = strands_parts_for_lane(agent, lane)
        return False
    current = agent._strands_parts
    session_owners = _session_holders(agent, current)
    replaced = bool(current.replace_before_next_turn or session_owners)
    if replaced:
        _rotate_main_strands_agent(agent, task_id=task_id, session_owners=session_owners)
    work.strands = agent._strands_parts
    return replaced


def _rotate_main_strands_agent(agent: Any, *, task_id: Optional[str], session_owners: list[str]) -> None:
    current = getattr(agent, "_strands_agent", None)
    previous_id = id(current) if current is not None else None
    agent._create_strands_agent()
    replacement = getattr(agent, "_strands_agent", None)
    if replacement is None or replacement is current:
        raise RuntimeError(
            "Could not isolate a live Strands interrupt from a new task turn."
        )
    # No interrupted task ids: the old agent holds a pause no session will
    # resume (a turn ended before saving it, or its task ended while it waited).
    agent._logger.warning(
        "[%s] Rotated the default Strands agent before a new turn because the "
        "prior instance still holds an interrupt, kept by a paused session or "
        "left by a pause no session will resume. "
        "event=strands_agent_rotated_after_interrupt task_id=%s "
        "interrupted_task_ids=%s previous_strands_agent_id=%s "
        "replacement_strands_agent_id=%s",
        agent.id,
        task_id or "-",
        session_owners,
        previous_id,
        id(replacement),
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
    """Discard all in-memory steering state when a task becomes terminal."""

    pending_response = getattr(agent, "_pending_interrupt_responses", {}).pop(
        task_id, None
    )
    session = getattr(agent, "_interrupted_turn_sessions", {}).pop(task_id, None)
    proactive = getattr(agent, "_pending_proactive_task_steering", {}).pop(
        task_id, None
    )
    getattr(agent, "_consumed_task_steering_ids", {}).pop(task_id, None)
    getattr(agent, "_guidance_pass_on_failures", {}).pop(task_id, None)
    if session is not None:
        # Its agent still holds the interrupt; no later turn may reuse it.
        session.strands.replace_before_next_turn = True
    discarded = bool(session is not None or pending_response is not None or proactive)
    if discarded:
        agent._logger.info(
            "[%s] Discarded task steering state for terminal task. "
            "event=task_steering_state_discarded task_id=%s reason=%s "
            "had_interrupt_session=%s had_pending_interrupt_response=%s "
            "proactive_guidance_count=%s",
            agent.id,
            task_id,
            reason,
            session is not None,
            pending_response is not None,
            len(proactive or ()),
        )
    return discarded


def _mark_strands_resumable(agent: Any, *, resumed: Any) -> None:
    """A resumed turn finished its interrupt: its Strands agent may serve later turns again."""

    if _session_holders(agent, resumed):
        return
    resumed.replace_before_next_turn = False


def _register_terminal_task_steering_cleanup(agent: Any) -> None:
    callback = getattr(agent, "_task_steering_terminal_callback", None)
    if callback is None:

        def callback(task_id: str, state: ProgressState, _timestamp: str) -> None:
            # This callback is inside the synchronous task transaction owner.
            # Persist the blocker there, then hand SDK session state to its loop.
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


def _ttl_timestamp(seconds: float | int | None) -> Optional[str]:
    if seconds is None:
        return None
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    return (datetime.now(timezone.utc) + timedelta(seconds=value)).isoformat()


def _steering_response(
    incoming: TaskSteering,
    *,
    status: TaskSteeringStatus,
    reason: str,
    status_code: TaskSteeringStatusCode | None = None,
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
    )


def _record_interrupted_turn_resumed(
    task_manager: Any,
    *,
    task_id: str,
    steering_id: str,
) -> None:
    """Persist resume completion whether terminal dispatch archived the task or not.

    Runs in the task operations lane, like every other task-state write.
    """

    history_writer = (
        task_manager.append_history_entry
        if task_manager.get_task_info(task_id) is not None
        else task_manager.append_history_entry_to_archived_task
    )
    history_writer(
        task_id,
        "Strands interrupted turn resumed from TaskSteering response.",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": INTERRUPT_RESUMED_EVENT,
            "steering_id": steering_id,
        },
    )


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
    response = _steering_response(
        incoming,
        status=status,
        reason=reason,
        status_code=status_code,
    )
    envelope = MessageEnvelope(
        msg_content=response,
        msg_header=MessageHeader(
            from_agent_id=agent.id,
            to_routing_path=routing_key,
            response_routing_key=None,
            agent_signature="",
            # A retry can change NOT_FOUND to ACCEPTED after the task is
            # admitted. Deduplicate repeated outcomes without suppressing a
            # later outcome on the durable response stream.
            idempotency_key=(
                f"{response.idempotency_key or response.steering_id}:status:"
                f"{status.value}:{status_code.value if status_code else 'none'}"
            ),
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
            **({GUIDANCE_STEERING_KEY: steering.model_dump(mode="json")} if not applied else {}),
        },
    )
    return entry is not None


# How many times the lead tries to pass on guidance it saved but could not pass on to every
# worker holding a delegated subtask. The gateway keeps a thread's later messages behind a held
# one (assistant_gateway.application.thread_guidance), so a forward that keeps failing must not
# hold them back for the rest of the request. An attempt is each time the gateway sends the held
# guidance again: on its 15-second retry timer, so at most about a minute, and sooner when the
# person writes again in the thread or the gateway is woken (a request ended, the lead's record
# changed). On the last attempt the lead answers accepted, names the subtasks it could not reach
# and logs event=task_steering_forward_abandoned. Its own task applies the guidance either way.
GUIDANCE_PASS_ON_ATTEMPTS = 4


@dataclass(frozen=True)
class GuidanceForwarding:
    """What passing guidance on to the delegated subtasks did."""

    forwarded: int = 0
    # (subtask id, holder id) of each subtask it did not reach; the holder is None when the
    # stores that name it could not be read.
    failed: tuple[tuple[str, Optional[str]], ...] = ()


async def send_task_steer(
    agent: Any,
    *,
    holder_agent_id: str,
    task_id: str,
    steer_id: str,
    action_type: str,
    guidance_source: Optional[str] = None,
    guidance_text: Optional[str] = None,
    attachments: Sequence[UserTaskAttachment | Mapping[str, Any]] = (),
    replied_message: Optional[Any] = None,
    person_steering_id: Optional[str] = None,
) -> Any:
    """Send a signed protocol 1 ``task.steer`` (``hold``, ``guidance``, or ``release``) to ``holder_agent_id`` (A2)."""

    from custom_agents.protocol1_control_work import send_protocol1_task_steer

    return await send_protocol1_task_steer(
        agent,
        holder_agent_id=holder_agent_id,
        task_id=task_id,
        steer_id=steer_id,
        action_type=action_type,
        guidance_source=guidance_source,
        guidance_text=guidance_text,
        attachments=attachments,
        replied_message=replied_message,
        person_steering_id=person_steering_id,
    )


async def _pending_delegated_subtasks(agent: Any, task_id: str) -> list[tuple[Any, Any]]:
    """The task's unfinished subtasks that went to a worker type or an agent by name."""

    get_pending_subtasks = getattr(agent.task_manager, "get_pending_subtasks", None)
    if not callable(get_pending_subtasks):
        return []
    pending = []
    for subtask_info in await agent.task_manager.operations_runtime.run(get_pending_subtasks, task_id) or []:
        subtask = getattr(subtask_info, "task", None)
        subtask_meta = getattr(subtask_info, "meta", None)
        if subtask is None or not getattr(subtask, "task_id", None):
            continue
        if getattr(subtask_meta, "to_named_agent_type", None) or getattr(subtask_meta, "to_agent_name", None):
            pending.append((subtask, subtask_meta))
    return pending


async def _accept_sent_files(
    agent: Any,
    task_info: Any,
    steering: TaskSteering,
    msg_meta: MessageMeta,
    *,
    message_stored_at: Optional[datetime] = None,
) -> Optional[TaskSteering]:
    """``steering`` with only the files that were kept, after recording them; None when the task is gone.

    Runs once the handler takes the guidance or answer, before it is
    acknowledged (module docstring). Files the gateway does not vouch for
    (``steering_files_check`` on ``msg_meta``) are all dropped; the rest are
    kept by ``sent_files_runtime.keep_sent_files``.
    """

    if not steering.attachments:
        return steering
    from custom_agents.access_runtime import ensure_meta_issuer_known

    await ensure_meta_issuer_known(agent, msg_meta)
    decision = steering_files_check(
        task_info,
        steering,
        msg_meta,
        team_id=str(getattr(agent, "team_id", "") or ""),
        agent=agent,
        valid_at=message_stored_at,
        reached_at=message_stored_at,
    )
    kept = await keep_sent_files(
        agent,
        task_info,
        steering.attachments,
        decision,
        message_id=steering.steering_id,
        message_type=steering.steering_type.value,
        subject=_steering_subject(steering),
    )
    return steering.model_copy(update={"attachments": kept}) if kept is not None else None


async def _keep_guidance(
    agent: Any,
    task_info: Any,
    steering: TaskSteering,
    msg_meta: MessageMeta,
    *,
    message_stored_at: Optional[datetime] = None,
) -> tuple[Optional[TaskSteering], list[UserTaskAttachment]]:
    """The guidance as taken (None when its task is gone), and the files this delivery kept for it.

    Its files are recorded first, then the guidance itself. When the task
    ends between the two, the guidance is not taken but its files were kept
    (the caller's refusal logs them).
    """

    task_id = task_info.task.task_id
    accepted = await _accept_sent_files(
        agent, task_info, steering, msg_meta, message_stored_at=message_stored_at
    )
    if accepted is None:
        return None, []
    if not await _record_guidance_history(agent, task_id, accepted, applied=False):
        # The task ended between its files entry and the guidance entry.
        return None, list(accepted.attachments)
    return accepted, list(accepted.attachments)


def _steering_subject(steering: TaskSteering) -> str:
    return "a guidance" if steering.steering_type == TaskSteeringType.PROACTIVE_GUIDANCE else "an answer"


def _warn_files_kept_for_refused_message(
    agent: Any, task_info: Any, steering: TaskSteering, kept_now: Sequence[UserTaskAttachment] = ()
) -> None:
    """Log that a guidance or answer being refused had its files kept already (module docstring).

    ``kept_now`` are the files this delivery kept; ``task_info`` is the
    task's record as the handler read it, whose history holds the files an
    earlier delivery of the same message kept (``kept_message_files``, by
    its ``steering_id``, which resends keep). Either way they are on the
    task's conversation turn and among its files, while the person is told
    the message was not used.
    """

    if task_info is None:
        return
    kept = {attachment.attachment_id: attachment for attachment in kept_now}
    for attachment in kept_message_files(task_info.task, steering.steering_id):
        kept.setdefault(attachment.attachment_id, attachment)
    if not kept:
        return
    if not kept_now and _message_was_taken(task_info, steering):
        # A resend of a message that was used: its files are the task's as they should be.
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


def _answer_was_taken(task_info: Any, steer_id: str) -> bool:
    """Whether the task's history records ``steer_id`` as a taken interrupt answer."""

    return any(
        (entry.details or {}).get("event") in _ANSWER_TAKEN_EVENTS
        and (entry.details or {}).get("steering_id") == steer_id
        for entry in list(task_info.task.execution_history or [])
    )


def _message_was_taken(task_info: Any, steering: TaskSteering) -> bool:
    """Whether the task's history records this guidance or interrupt answer as taken.

    A guidance is taken once its own entry is written (its key is among
    ``_saved_proactive_guidance``'s); an answer once its resumed turn or its
    recovery guidance is recorded (``_ANSWER_TAKEN_EVENTS``). A refused
    resend of such a message is a duplicate that came too late, not a message
    lost after its files were kept.
    """

    if steering.steering_type == TaskSteeringType.PROACTIVE_GUIDANCE:
        _pending, taken = _saved_proactive_guidance(task_info)
        return (steering.idempotency_key or steering.steering_id) in taken
    return _answer_was_taken(task_info, steering.steering_id)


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
) -> None:
    """Refuse a guidance or an answer, logging when files of it were already kept for its task.

    Only a message with files can have had any kept. ``task_info`` is the
    target task as the handler read it; a refusal made before the handler
    looked the task up reads it here, and a task no longer held has no
    record to read (module docstring).
    """

    if steering.attachments:
        if task_info is None:
            task_info = await _find_target_task_info(agent, steering)
        _warn_files_kept_for_refused_message(agent, task_info, steering, kept_now)
    await _send_steering_status_response(
        agent, steering, msg_header, msg_meta, status=status, reason=reason, status_code=status_code
    )


async def _forward_proactive_guidance_to_pending_subtasks(
    agent: Any,
    task_id: str,
    steering: TaskSteering,
    msg_meta: Optional[MessageMeta] = None,
) -> GuidanceForwarding:
    """Pass the lead's guidance on to the workers holding the task's delegated subtasks via protocol 1 ``task.steer`` (A2).

    Each goes to ``work.control.<holder>`` as a signed protocol 1 ``task.steer`` frame
    (``action.type='guidance'``, ``source='person_as_is'``) with deterministic ``steer_id`` for
    replay deduplication. The holder comes from team-wide task custody, then the parent's
    delegated-task records (``delegated_work_runtime.current_holders``), and for a subtask asked
    of an agent by name, last from the team's directory. A subtask no worker has taken yet gets
    none. A holder whose frame could not be sent, or a subtask whose holder could not be read, is
    reported back as failed with a warning; the others still get theirs.
    """

    pending = await _pending_delegated_subtasks(agent, task_id)
    if not pending:
        return GuidanceForwarding()

    from custom_agents.delegated_work_runtime import current_holders
    from custom_agents.protocol1_control_work import deterministic_steer_id

    unreadable = False
    try:
        # The task lane copies its arguments; the agent goes in through partial.
        holders = await agent.task_manager.operations_runtime.run(
            partial(current_holders, agent), task_id, [subtask.task_id for subtask, _meta in pending]
        )
    except Exception as exc:
        unreadable, holders = True, {}
        agent._logger.warning(
            "[%s] Could not read which workers hold the delegated subtasks; guidance goes only to subtasks asked "
            "of an agent by name now, and to the rest when it is sent again. event=delegated_task_holders_unreadable "
            "task_id=%s subtask_ids=%s error_type=%s",
            agent.id, task_id, [subtask.task_id for subtask, _meta in pending], type(exc).__name__,
        )
    forwarded_count = 0
    failed: list[tuple[str, Optional[str]]] = []
    steering_key = steering.idempotency_key or steering.steering_id
    forwarded_text = _forwarded_guidance_text(steering)
    for subtask, subtask_meta in pending:
        target_agent_name = getattr(subtask_meta, "to_agent_name", None)
        holder_id = holders.get(subtask.task_id) or (
            agent._agent_id_by_name.get(target_agent_name) if target_agent_name else None
        )
        if not holder_id:
            if unreadable:
                failed.append((subtask.task_id, None))
            else:
                agent._logger.info("[%s] No worker holds a delegated subtask yet; guidance is not passed on to it. "
                                   "event=task_steering_forward_no_holder task_id=%s subtask_id=%s",
                                   agent.id, task_id, subtask.task_id)
            continue
        steer_id = deterministic_steer_id(steering_key, task_id=subtask.task_id)
        try:
            await send_task_steer(
                agent,
                holder_agent_id=holder_id,
                task_id=subtask.task_id,
                steer_id=steer_id,
                action_type="guidance",
                guidance_source="person_as_is",
                guidance_text=forwarded_text,
                # Unvetted gateway attachments stay with the lead on this forward path (C06);
                # verified UA1_BLOBS attachments are passed directly via send_task_steer.
                attachments=(),
                replied_message=steering.replied_message,
                person_steering_id=steering.steering_id,
            )
        except Exception as exc:
            failed.append((subtask.task_id, holder_id))
            agent._logger.warning(
                "[%s] Could not pass guidance on to the worker holding a delegated subtask; it is tried again when "
                "the guidance is sent again. event=task_steering_forward_failed task_id=%s subtask_id=%s "
                "holder_id=%s error_type=%s",
                agent.id, task_id, subtask.task_id, holder_id, type(exc).__name__,
            )
            continue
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
    return GuidanceForwarding(forwarded=forwarded_count, failed=tuple(failed))


def _pass_on_failures(agent: Any, task_id: str) -> dict[str, int]:
    """Failed pass-on attempts per guidance key for one task (dropped with its steering state)."""

    if not hasattr(agent, "_guidance_pass_on_failures"):
        agent._guidance_pass_on_failures = {}
    return agent._guidance_pass_on_failures.setdefault(task_id, {})


def _pass_on_answer(result: GuidanceForwarding, *, repeated: bool, attempts: int) -> tuple[TaskSteeringStatus, str]:
    """The answer to the guidance's sender after passing it on (``attempts`` is 0 when nothing failed)."""

    if not result.failed:
        if result.forwarded:
            if repeated:
                return TaskSteeringStatus.ACCEPTED, (
                    f"Duplicate steering event; passed on again to {result.forwarded} active delegated subtask(s)."
                )
            return TaskSteeringStatus.ACCEPTED, (
                f"Proactive steering accepted and forwarded to {result.forwarded} active delegated subtask(s)."
            )
        if repeated:
            return TaskSteeringStatus.ACCEPTED, "Duplicate steering event ignored."
        return TaskSteeringStatus.ACCEPTED, "Proactive steering accepted and will apply at the next safe checkpoint."
    if attempts < GUIDANCE_PASS_ON_ATTEMPTS:
        return TaskSteeringStatus.PENDING, (
            f"The guidance was saved for the task, but it could not be passed on to {len(result.failed)} "
            "delegated subtask(s) yet; it is passed on when the guidance is sent again."
        )
    unreached = ", ".join(subtask for subtask, _holder in result.failed)
    return TaskSteeringStatus.ACCEPTED, (
        f"Proactive steering accepted, but after {attempts} attempts it could not be passed on to delegated "
        f"subtask(s) {unreached}; the task applies it at its next safe checkpoint."
    )


def _count_pass_on_attempts(agent: Any, task_id: str, steering: TaskSteering, result: GuidanceForwarding) -> int:
    """How many sends of this guidance in a row failed to reach every holder; 0 when this one did.

    Counted only while copies fail; a send that reaches every holder drops the count. At
    ``GUIDANCE_PASS_ON_ATTEMPTS`` the lead gives up (logged) and the task applies it itself.
    """

    key = steering.idempotency_key or steering.steering_id
    failures = _pass_on_failures(agent, task_id)
    earlier = failures.pop(key, 0)
    attempts = earlier + 1 if result.failed else 0
    if 0 < attempts < GUIDANCE_PASS_ON_ATTEMPTS:
        failures[key] = attempts
    elif attempts:
        agent._logger.warning(
            "[%s] Gave up passing guidance on to delegated subtasks; the task applies it itself. "
            "event=task_steering_forward_abandoned task_id=%s steering_key=%s attempts=%s subtask_ids=%s "
            "holder_ids=%s",
            agent.id, task_id, key, attempts, [subtask for subtask, _holder in result.failed],
            [holder for _subtask, holder in result.failed],
        )
    if not failures:
        agent._guidance_pass_on_failures.pop(task_id, None)
    return attempts


async def _pass_on_guidance_and_answer(
    agent: Any,
    task_id: str,
    steering: TaskSteering,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    repeated: bool,
) -> None:
    """Pass saved guidance on to the subtasks' holders and answer the sender.

    ``repeated``: the guidance was already saved (the gateway sent it again because it did not
    get an accepted answer); it is passed on again, so a copy that failed before reaches its
    worker now. Answers ``pending`` when a copy did not go out, so the gateway keeps the
    guidance and sends it again, up to ``GUIDANCE_PASS_ON_ATTEMPTS`` times.
    """

    result = await _forward_proactive_guidance_to_pending_subtasks(agent, task_id, steering, msg_meta)
    attempts = _count_pass_on_attempts(agent, task_id, steering, result)
    status, reason = _pass_on_answer(result, repeated=repeated, attempts=attempts)
    await _send_steering_status_response(agent, steering, msg_header, msg_meta, status=status, reason=reason)


# Said in a restored guidance's block for files it carries that the task
# cannot open: the lead took it before the update and it was saved before
# files were recorded (``_guidance_file_lines``).
GUIDANCE_FILES_NOT_OPENABLE_LINE = (
    "{count} file(s) sent with this guidance were saved before files were recorded, so they cannot be opened; "
    "if the task needs them, ask the person to send them again."
)
# Added to the text of a guidance the lead sends on to its workers when files
# came with it; the worker gets none of them (``_forwarded_guidance_text``).
FORWARDED_GUIDANCE_FILES_LINE = "{count} file(s) came with this guidance; the team lead has them."

WORKER_INTERRUPT_REFUSED = (
    "Agents do not pass a worker's input requests on. A worker waits for access "
    "decisions in its own process, so this request cannot be answered here."
)


async def handle_task_steering_message(
    agent: Any,
    steering: TaskSteering,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    message_stored_at: Optional[datetime] = None,
) -> None:
    """Apply steering to one of this agent's tasks, or answer why it cannot."""

    if steering.steering_type == TaskSteeringType.INTERRUPT_REQUEST:
        # Only access requests pause a turn, and they wait in the worker's own
        # process for a person's decision (send_interrupt_request_for_result
        # never sends them). Anything else a worker sends up is refused, so the
        # worker fails its task with this reason instead of waiting forever.
        agent._logger.warning(
            "Refused a worker's input request; agents do not pass them on. "
            "event=worker_interrupt_refused task_id=%s sender=%s",
            steering.target_task_id,
            msg_header.from_agent_id,
        )
        await _send_steering_status_response(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.REJECTED,
            reason=WORKER_INTERRUPT_REFUSED,
        )
        return
    if not mid_turn_steering_enabled(agent) and steering.steering_type not in {
        TaskSteeringType.INTERRUPT_RESPONSE,
        TaskSteeringType.STATUS,
    }:
        # Turned off after an earlier delivery kept this guidance's files, it still logs them.
        await _refuse_steering(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.REJECTED,
            reason="Mid-turn steering is disabled for this agent.",
        )
        return

    task_info = await _find_target_task_info(agent, steering)
    if task_info is None:
        if steering.steering_type == TaskSteeringType.STATUS:
            return
        from custom_agents.runtime_recovery import buffer_message_for_pending_takeover

        if buffer_message_for_pending_takeover(
            agent,
            steering.target_task_id,
            kind="task_steering",
            replay=lambda: handle_task_steering_message(agent, steering, msg_header, msg_meta),
        ):
            return
        await _send_steering_status_response(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.STALE,
            reason="Target task was not found.",
            status_code=TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND,
        )
        return

    task_id = task_info.task.task_id
    if steering.steering_type == TaskSteeringType.STATUS:
        session = agent._interrupted_turn_sessions.get(task_id)
        if session is None or (
            session.steering_id != steering.steering_id
            or msg_header.from_agent_id != session.msg_header.from_agent_id
        ):
            return
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.append_history_entry,
            task_id,
            "Requester interruption delivery status: "
            + str(steering.status_reason or steering.status.value),
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "event": "task_steering_delivery_status",
                "steering_id": steering.steering_id,
                "status": steering.status.value,
                "sender": msg_header.from_agent_id,
            },
        )
        if steering.status in {TaskSteeringStatus.REJECTED, TaskSteeringStatus.STALE}:
            agent._logger.error(
                "event=task_steering_delivery_failed task_id=%s sender=%s reason=%s",
                task_id,
                msg_header.from_agent_id,
                steering.status_reason,
            )
            error = "Requester could not handle the worker interruption: " + str(
                steering.status_reason or steering.status.value
            )
            # Keep the task and interrupt session available until the parent
            # owns the failure response. If publication fails, JetStream must
            # be able to redeliver this status and retry the same handoff.
            await agent._send_task_error_response(
                task_info.task, task_info.header, task_info.meta, error
            )
            from custom_agents.task_terminalization_runtime import run_fail_task

            await run_fail_task(
                agent,
                task_id,
                error,
                datetime.now(timezone.utc).isoformat(),
                post_write_event="task_steering_delivery_fail_post_write_error",
                custody_moved_event="task_steering_delivery_custody_moved",
                defer_archive_until_notified=False,
                requester_notified=True,
            )
            await discard_task_steering_state(
                agent, task_id=task_id, reason="interrupt_delivery_failed"
            )
        return
    if await agent.task_manager.operations_runtime.run(
        agent.task_manager.is_terminal_state, task_info.state
    ):
        # An earlier delivery may have kept its files before it stopped (module docstring).
        await _refuse_steering(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.STALE,
            reason="Target task is already terminal.",
            status_code=TaskSteeringStatusCode.TARGET_TASK_TERMINAL,
            task_info=task_info,
        )
        return

    seen = agent._processed_task_steering_ids
    dedupe_key = steering.idempotency_key or steering.steering_id
    _saved_guidance, saved_keys = _saved_proactive_guidance(task_info)
    if dedupe_key in seen or dedupe_key in saved_keys:
        if steering.steering_type == TaskSteeringType.PROACTIVE_GUIDANCE and (steering.guidance_text or "").strip():
            # Guidance this agent saved earlier (in memory, or in the task's history after a
            # restart): the gateway sends it again until it is accepted, so pass it on again; a
            # copy that failed the first time reaches its worker now. The resend carries every
            # file the person sent, so the copy passed on carries only the files an earlier
            # delivery kept (by its steering_id, which resends keep), as on the first path:
            # the workers' copies then count the files the lead really has.
            kept = list(kept_message_files(task_info.task, steering.steering_id))
            as_kept = steering.model_copy(update={"attachments": kept})
            await _pass_on_guidance_and_answer(agent, task_id, as_kept, msg_header, msg_meta, repeated=True)
            return
        await _send_steering_status_response(
            agent,
            steering,
            msg_header,
            msg_meta,
            status=TaskSteeringStatus.ACCEPTED,
            reason="Duplicate steering event ignored.",
        )
        return
    if steering.steering_type == TaskSteeringType.PROACTIVE_GUIDANCE:
        if not (steering.guidance_text or "").strip():
            await _send_steering_status_response(
                agent,
                steering,
                msg_header,
                msg_meta,
                status=TaskSteeringStatus.REJECTED,
                reason="Proactive guidance must include guidance_text.",
            )
            return
        # Acknowledge only after the complete guidance is in the task's durable
        # history. Restart reconstructs pending guidance and deduplication there.
        accepted, kept_now = await _keep_guidance(
            agent, task_info, steering, msg_meta, message_stored_at=message_stored_at
        )
        if accepted is None:
            await _refuse_steering(
                agent, steering, msg_header, msg_meta,
                status=TaskSteeringStatus.STALE,
                reason="This agent no longer holds the target task.",
                status_code=TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND,
                task_info=task_info,
                kept_now=kept_now,
            )
            return
        seen.add(dedupe_key)
        agent._pending_proactive_task_steering.setdefault(task_id, []).append(accepted)
        await _pass_on_guidance_and_answer(agent, task_id, accepted, msg_header, msg_meta, repeated=False)
        return

    if steering.steering_type == TaskSteeringType.INTERRUPT_RESPONSE:
        await _take_interrupt_response(
            agent,
            task_info,
            steering,
            dedupe_key,
            _gateway_answer_channel(agent, msg_header, msg_meta, message_stored_at=message_stored_at),
        )
        return

    await _send_steering_status_response(
        agent,
        steering,
        msg_header,
        msg_meta,
        status=TaskSteeringStatus.REJECTED,
        reason=f"Unsupported steering type: {steering.steering_type}",
    )


@dataclass(frozen=True)
class AnswerChannel:
    """How one transport keeps an answer's files and tells its sender the outcome.

    The gateway's ``TaskSteering`` answers (``handle_task_steering_message``) and a person's
    ``task.steer`` from the team services (``apply_person_task_steer``, Step 8 C02) take a
    clarifying question's answer through the same ``_take_interrupt_response``:

    - ``keep_files(task_info, steering)``: the answer with only the files kept, after
      recording them; None when the task is gone.
    - ``accepted(steering, reason)``: tell the sender the answer was taken.
    - ``refused(steering, status, reason, status_code, task_info, kept_now)``: tell the
      sender it was not; the ``task.steer`` channel raises ``DeliveryRefused`` so the team
      services tell the person (``team_services.person_steering``).
    """

    keep_files: Callable[[Any, TaskSteering], Awaitable[Optional[TaskSteering]]]
    accepted: Callable[[TaskSteering, str], Awaitable[None]]
    refused: Callable[..., Awaitable[None]]


def _gateway_answer_channel(
    agent: Any,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    message_stored_at: Optional[datetime] = None,
) -> AnswerChannel:
    async def keep_files(task_info: Any, steering: TaskSteering) -> Optional[TaskSteering]:
        return await _accept_sent_files(agent, task_info, steering, msg_meta, message_stored_at=message_stored_at)

    async def accepted(steering: TaskSteering, reason: str) -> None:
        await _send_steering_status_response(
            agent, steering, msg_header, msg_meta, status=TaskSteeringStatus.ACCEPTED, reason=reason
        )

    async def refused(
        steering: TaskSteering,
        status: TaskSteeringStatus,
        reason: str,
        status_code: TaskSteeringStatusCode | None = None,
        task_info: Any = None,
        kept_now: Sequence[UserTaskAttachment] = (),
    ) -> None:
        await _refuse_steering(
            agent, steering, msg_header, msg_meta,
            status=status, reason=reason, status_code=status_code, task_info=task_info, kept_now=kept_now,
        )

    return AnswerChannel(keep_files=keep_files, accepted=accepted, refused=refused)


ANSWER_TAKEN_LIVE = "interrupt_answer_live_resume"
ANSWER_TAKEN_RECOVERY = "interrupt_answer_recovery"


async def _take_interrupt_response(
    agent: Any,
    task_info: Any,
    steering: TaskSteering,
    dedupe_key: str,
    channel: AnswerChannel,
) -> Optional[str]:
    """Resume the task's live turn with an answer, or record it for a restarted turn.

    The answer is refused as stale before this delivery keeps its files when
    neither path can take it: no live session and the restart fallback
    turned off (an earlier delivery may have kept them; logged). When the
    live session ends while its files are recorded, it is refused after they
    were kept, also logged (module docstring). Returns how the answer was
    taken (``ANSWER_TAKEN_LIVE`` or ``ANSWER_TAKEN_RECOVERY``), or None when refused.
    """

    task_id = task_info.task.task_id
    restart_allowed = bool(mid_turn_steering_config(agent).get("allow_restart_fallback", True))
    if agent._interrupted_turn_sessions.get(task_id) is None and not restart_allowed:
        # Refused before this delivery keeps any file. An earlier delivery of
        # the same answer may have kept them and then stopped (a restart
        # ends the live session); the refusal logs those (module docstring).
        await channel.refused(
            steering,
            TaskSteeringStatus.STALE,
            "Live Strands interrupt session is no longer available.",
            task_info=task_info,
        )
        return None
    answer = await channel.keep_files(task_info, steering)
    if answer is None:
        await channel.refused(
            steering,
            TaskSteeringStatus.STALE,
            "This agent no longer holds the target task.",
            TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND,
            task_info=task_info,
        )
        return None
    steering = answer
    response_text = _format_interrupt_responses(steering)
    # Distinct replies can contain the same paragraphs. Keep the event
    # identity in the note so text deduplication cannot erase a correction.
    recovery_directive = (
        "Runtime mid-turn interrupt response received "
        f"for steering event {dedupe_key} after the live Strands session was unavailable. "
        "Continue the original task using this requester input as authoritative steering:\n"
        f"{response_text}"
    )
    # Read again: the live session may have ended while the files were recorded.
    session = agent._interrupted_turn_sessions.get(task_id)
    if session is not None:
        if restart_allowed:
            # CON-3: Durably persist the received interrupt answer BEFORE returning
            # ANSWER_TAKEN_LIVE (and before JetStream ACK) so a crash before
            # _resume_interrupted_task_turn executes recovers the answer on restart.
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.append_runtime_resume_directive,
                task_id,
                recovery_directive,
            )
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.append_history_entry,
                task_id,
                "Mid-turn interrupt response recorded for live resume.",
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.HIGH,
                details={
                    "event": INTERRUPT_RESPONSE_RECOVERY_EVENT,
                    "steering_id": steering.steering_id,
                },
            )
            session.pending_recovery_directive = recovery_directive
        _note_replaced_setup_answer(agent, task_id, steering)
        agent._pending_interrupt_responses[task_id] = steering
        agent._processed_task_steering_ids.add(dedupe_key)
        await channel.accepted(steering, "Interrupt response accepted for live Strands resume.")
        # The Core NATS subscription must remain free to answer status and
        # stop requests while the resumed SDK turn runs.
        schedule_pending_work(agent)
        return ANSWER_TAKEN_LIVE

    if not restart_allowed:
        # Only when the live session ended while the files were recorded.
        await channel.refused(
            steering,
            TaskSteeringStatus.STALE,
            "Live Strands interrupt session is no longer available.",
            task_info=task_info,
            kept_now=steering.attachments,
        )
        return None

    answered_ids = [
        str(item.get("interrupt_id") or item.get("interruptId"))
        for item in (steering.interrupt_responses or [])
        if item.get("interrupt_id") or item.get("interruptId")
    ]
    await agent.task_manager.operations_runtime.run(
        partial(clear_answered_blocker, agent.task_manager),
        task_id,
        _structured_answers(steering),
        answered_interrupt_ids=answered_ids,
    )
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_runtime_resume_directive, task_id, recovery_directive
    )
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.update_main_task_state,
        task_id,
        ProgressState.ACCEPTED,
        datetime.now(timezone.utc).isoformat(),
    )
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.enqueue_task, task_id, front=True
    )
    # CON-3: Record the recovery history marker and dedupe_key only AFTER state transition
    # and enqueue succeed so transient DB errors let JetStream redelivery finish recovery
    # instead of treating the incomplete attempt as duplicate_answer.
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        task_id,
        "Mid-turn interrupt response recorded for restart-safe recovery.",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": INTERRUPT_RESPONSE_RECOVERY_EVENT,
            "steering_id": steering.steering_id,
        },
    )
    agent._processed_task_steering_ids.add(dedupe_key)
    await channel.accepted(steering, "Interrupt response accepted as durable recovery guidance.")
    schedule_pending_work(agent)
    return ANSWER_TAKEN_RECOVERY


def _note_replaced_setup_answer(agent: Any, task_id: str, steering: TaskSteering) -> None:
    """Log an answer that replaces a held ``set_up_tools`` or timed-wait answer before the turn took it.

    For setup runs, ``set_up_tools`` re-reads the run when it resumes; for timed
    waits, the resumed turn clears the marked record (``clear_answered_blocker``)
    and the tool reports ``ended_early``.
    """

    pending = agent._pending_interrupt_responses.get(task_id)
    if pending is None:
        return
    responses = [
        item["response"]
        for item in (pending.interrupt_responses or [])
        if isinstance(item.get("response"), dict)
    ]
    if any(resp.get("kind") == TOOL_SETUP_RUN_RESPONSE_KIND for resp in responses):
        agent._logger.warning(
            "An answer replaced a held setup answer before the paused turn took it. "
            "event=tool_setup_answer_replaced task_id=%s steering_id=%s replaced_steering_id=%s",
            task_id,
            steering.steering_id,
            pending.steering_id,
        )
    elif any(resp.get("kind") == TIMED_WAIT_RESPONSE_KIND for resp in responses):
        agent._logger.warning(
            "An answer replaced a held timed-wait answer before the paused turn took it. "
            "event=timed_wait_answer_replaced task_id=%s steering_id=%s replaced_steering_id=%s",
            task_id,
            steering.steering_id,
            pending.steering_id,
        )


def _format_interrupt_responses(steering: TaskSteering) -> str:
    if steering.guidance_text:
        text = steering.guidance_text.strip()
    else:
        fragments = []
        for item in steering.interrupt_responses:
            interrupt_id = item.get("interrupt_id") or item.get("interruptId")
            fragments.append(f"- {interrupt_id}: {item.get('response')}")
        text = "\n".join(fragments) if fragments else "(empty response)"
    return _interrupt_reply_text(text, steering)


def _interrupt_reply_text(text: str, steering: TaskSteering) -> str:
    """Keep the same background label and file list in SDK resume and durable recovery notes."""
    parts = [text]
    files = sent_file_lines(steering.attachments, subject="answer")
    if files:
        parts.append("\n".join(files))
    if steering.replied_message is not None:
        parts.append("\n".join(render_replied_message_lines(steering.replied_message, subject="answer")))
    return "\n\n".join(parts)


def _build_interrupt_response_blocks(
    session: StrandsInterruptedTurnSession,
    steering: TaskSteering,
) -> List[Dict[str, Any]]:
    response_records = list(steering.interrupt_responses or [])
    if not response_records and steering.guidance_text:
        if session.interrupts:
            response_records = [
                {
                    "interrupt_id": session.interrupts[0].interrupt_id,
                    "response": steering.guidance_text,
                }
            ]
        else:
            response_records = [{"response": steering.guidance_text}]

    blocks: List[Dict[str, Any]] = []
    for index, record in enumerate(response_records):
        interrupt_id = record.get("interrupt_id") or record.get("interruptId")
        if not interrupt_id and index < len(session.interrupts):
            interrupt_id = session.interrupts[index].interrupt_id
        response = record.get("response", steering.guidance_text or "")
        if isinstance(response, str):
            response = _interrupt_reply_text(response, steering)
        payload: Dict[str, Any] = {"response": response}
        if interrupt_id:
            payload["interruptId"] = interrupt_id
        blocks.append({"interruptResponse": payload})
    return blocks


def _structured_answers(
    steering: TaskSteering,
) -> list[tuple[str, Dict[str, Any]]]:
    """The (interrupt id, structured answer) pairs an answer carries.

    Trusted code answers access and setup-run waits with a dict
    (``clear_answered_blocker`` matches it to the task's record); a text
    answer from a person names no saved wait.
    """
    answers = []
    for item in steering.interrupt_responses or []:
        response = item.get("response")
        interrupt_id = item.get("interrupt_id") or item.get("interruptId")
        if isinstance(response, dict) and interrupt_id:
            answers.append((str(interrupt_id), dict(response)))
    return answers


async def _answer_not_taken(agent: Any, task_id: str, steering: TaskSteering, *, why: str) -> None:
    """An answer no paused turn can take: a setup-run or timed-wait answer resumes its task from a note.

    Its record would otherwise keep the task waiting with nothing left to
    resume it (``tool_setup_run_runtime.resume_without_paused_turn`` and
    ``timed_wait_runtime.resume_without_paused_turn``). Other answers keep
    their handling here.
    """

    from custom_agents.timed_wait_runtime import resume_without_paused_turn as resume_timed_wait_without_paused_turn
    from custom_agents.tool_setup_run_runtime import resume_without_paused_turn

    if await resume_without_paused_turn(agent, task_id, steering, why=why):
        return
    await resume_timed_wait_without_paused_turn(agent, task_id, steering, why=why)


async def resume_interrupted_task_turn(agent: Any, task_id: str) -> Optional[Any]:
    """Resume an in-memory Strands interrupt and apply the resulting task output.

    The resumed turn is this task's handling: it binds the task's work record
    and calls the paused turn's own Strands agent (``StrandsInterruptedTurnSession.strands``).
    """

    with task_work(task_id) as work:
        return await _resume_interrupted_task_turn(agent, task_id, work)


async def _resume_interrupted_task_turn(agent: Any, task_id: str, work: TaskWork) -> Optional[Any]:
    session = agent._interrupted_turn_sessions.get(task_id)
    steering = agent._pending_interrupt_responses.pop(task_id, None)
    if session is None or steering is None:
        if steering is not None:
            await _answer_not_taken(agent, task_id, steering, why="paused_turn_gone")
        return None
    session.resuming = True

    task_info = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, task_id
    )
    if task_info is None:
        agent._interrupted_turn_sessions.pop(task_id, None)
        await agent.task_manager.operations_runtime.run(
            partial(clear_human_interaction_blocker, agent.task_manager), task_id
        )
        return None

    response_blocks = _build_interrupt_response_blocks(session, steering)
    if not response_blocks:
        session.resuming = False
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.append_history_entry,
            task_id,
            "Interrupt response could not be converted into Strands interruptResponse blocks.",
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "event": "task_steering_interrupt_response_empty",
                "steering_id": steering.steering_id,
            },
        )
        await _answer_not_taken(agent, task_id, steering, why="answer_not_converted")
        return None

    work.strands = session.strands
    # Clear the old durable wait before output projection or another interrupt.
    # The access-request handler already checked the stored decision; every
    # tool call is still decided again when the SDK resumes.
    answered_interrupt_ids = [
        str(block["interruptResponse"]["interruptId"])
        for block in response_blocks
        if isinstance(block.get("interruptResponse"), dict) and block["interruptResponse"].get("interruptId")
    ]
    existing_start_notes = getattr(session, "start_notes", None)
    prior_live_wait_notes = (
        existing_start_notes.trailing_resume_directives if existing_start_notes is not None else ()
    )
    _cleared, timed_wait_note = await agent.task_manager.operations_runtime.run(
        partial(clear_answered_blocker_with_resume_note, agent.task_manager),
        task_id,
        _structured_answers(steering),
        resumed_interrupt_ids=[item.interrupt_id for item in session.interrupts],
        answered_interrupt_ids=answered_interrupt_ids,
        replace_directives=prior_live_wait_notes,
    )
    if timed_wait_note:
        session.start_notes = TurnStartNotes.with_live_wait_directive(
            existing_start_notes, task_id, timed_wait_note
        )
    pending_recovery_directive = getattr(session, "pending_recovery_directive", None)
    if pending_recovery_directive:
        session.pending_recovery_directive = None
        session.start_notes = TurnStartNotes.append_trailing_directive(
            getattr(session, "start_notes", None), task_id, pending_recovery_directive
        )
    # A resumed turn is a new turn: it gets its own stop for its commands.
    tool_stop = agent._set_active_execution_context(task_id)
    try:
        try:
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.update_main_task_state,
                task_id,
                ProgressState.IN_PROGRESS,
                datetime.now(timezone.utc).isoformat(),
            )
            return await _run_resumed_turn(agent, session, steering, task_info, response_blocks, tool_stop)
        except Exception as exc:
            # The task holds the execution slot (IN_PROGRESS above). Unhandled, it
            # kept it and no queued task ever started again (turn_failure_runtime).
            agent._interrupted_turn_sessions.pop(task_id, None)
            agent._logger.warning(
                "A resumed turn failed; ending its task. event=resumed_turn_failed "
                "task_id=%s steering_id=%s error_type=%s",
                task_id,
                steering.steering_id,
                type(exc).__name__,
            )
            await settle_failed_turn(agent, task_id, task_info, _as_provider_timeout(exc))
            return None
    except asyncio.CancelledError:
        # Like a fresh turn (sdk.strands.turn): end the turn's tool work
        # wherever the stop landed, including while settling a failure.
        await stop_tool_calls(tool_stop, agent._logger, reason=TURN_CANCELLED_REASON)
        raise
    finally:
        agent._clear_active_execution_context()
        await agent._refresh_self_agent_state()


def _as_provider_timeout(error: Exception) -> Exception:
    """A resumed turn skips the turn runtime's recovery, so name a timeout the same way.

    A refused action is already classified and keeps its own message, even
    when its text happens to contain timeout words (a plan titled "Rerun the
    backup job that timed out" read as a model timeout).
    """

    if isinstance(error, (ProviderTimeoutError, TurnActionRefused)) or not is_provider_timeout_error(error):
        return error
    timeout = ProviderTimeoutError()
    timeout.__cause__ = error
    return timeout


async def _call_until_guidance_read(
    agent: Any, session: StrandsInterruptedTurnSession, prompt: Any, tool_stop: ToolStop
) -> Any:
    """Call the paused turn's Strands agent, and again while guidance is unread after a call that did not pause.

    A fresh turn has the same check after its model call (``sdk.strands.turn``).
    A resumed turn needs it too: its turn decision can arrive without a tool
    call for ``RuntimeSteeringPlugin`` to cancel, because providers that
    enforce structured output themselves (Anthropic, Bedrock) answer Strands'
    forced decision as JSON text. Without the check the decision, a final
    answer included, was carried out before the guidance was read. The next
    call keeps the conversation, which holds the resumed tool call's result,
    and sends the guidance as its prompt. A call that pauses goes back to the
    caller, which asks for what it waits on.
    """

    while True:
        result = await invoke_with_tool_stop(
            session.strands_agent,
            prompt,
            tool_stop=tool_stop,
            invoke_kwargs=session.invoke_kwargs,
            callback_handler=session.callback_handler,
            logger=agent._logger,
        )
        if call_paused(result):
            return result
        guidance = await consume_pending_proactive_guidance_message(agent, session.task_id)
        if not guidance:
            return result
        agent._logger.info(
            "[%s] Calling the resumed turn's model again because guidance arrived before its decision was "
            "carried out. event=task_steering_resumed_turn_guidance_rerun task_id=%s",
            agent.id,
            session.task_id,
        )
        prompt = late_guidance_instruction(guidance)


async def _run_resumed_turn(
    agent: Any,
    session: StrandsInterruptedTurnSession,
    steering: TaskSteering,
    task_info: Any,
    response_blocks: list[dict[str, Any]],
    tool_stop: ToolStop,
) -> Optional[Any]:
    """Answer the SDK interrupt, then apply the turn's decision (or its work session's yield) to the task."""

    task_id = session.task_id
    result = await _call_until_guidance_read(agent, session, response_blocks, tool_stop)
    result = agent.turn_executor._apply_agent_result_transformer(
        session.msg_content, result
    )
    if call_paused(result):
        return await send_interrupt_request_for_result(
            agent,
            result=result,
            task=session.msg_content,
            msg_header=session.msg_header,
            msg_meta=session.msg_meta,
            invoke_kwargs=session.invoke_kwargs,
            callback_handler=session.callback_handler,
            full_prompt=session.full_prompt,
            start_notes=session.start_notes,
        )
    # A fresh turn whose call paused left the work session's required-skill
    # check to this turn (sdk.strands.turn._finalize_objective_work_invocation).
    work_yield = await agent.turn_executor.yield_for_missing_work_skills(
        msg_content=session.msg_content,
        msg_meta=session.msg_meta,
        task_id=task_id,
        start_notes=session.start_notes,
    )
    if work_yield is not None:
        return await _finish_resumed_turn(agent, session, steering, task_info, work_yield)

    outcome = agent.turn_executor.decode_result(
        result=result,
        msg_content=session.msg_content,
        msg_meta=session.msg_meta,
    )

    decision_tool_name = getattr(session.invoke_kwargs.get("structured_output_model"), "__name__", "")
    await agent.turn_executor.prepare_turn_decision(
        msg_content=session.msg_content, msg_header=session.msg_header, msg_meta=session.msg_meta,
        task_id=task_id, decision=outcome.decision, strands_agent=session.strands_agent,
        decision_tool_name=decision_tool_name,
    )

    try:
        content = await agent._execute_turn_decision_outbox(
            decision=outcome.decision,
            incoming_content=session.msg_content,
            incoming_header=session.msg_header,
            incoming_meta=session.msg_meta,
            structured_output_details=outcome.structured_output_details,
            start_notes=session.start_notes,
        )
    except TurnActionRecoveryScheduled:
        await agent.turn_executor.record_unsent_answer_work(
            msg_content=session.msg_content, msg_header=session.msg_header, msg_meta=session.msg_meta,
            task_id=task_id, decision=outcome.decision, strands_agent=session.strands_agent,
            decision_tool_name=decision_tool_name,
        )
        raise
    await agent.turn_executor.record_held_answer_work(
        msg_content=session.msg_content, msg_header=session.msg_header, msg_meta=session.msg_meta,
        task_id=task_id, decision=outcome.decision, content=content, strands_agent=session.strands_agent,
        decision_tool_name=decision_tool_name,
    )
    return await _finish_resumed_turn(agent, session, steering, task_info, content)


async def _finish_resumed_turn(
    agent: Any, session: StrandsInterruptedTurnSession, steering: TaskSteering, task_info: Any, content: Any
) -> Any:
    """Apply a resumed turn's result to its task and free its Strands agent for later turns."""

    task_id = session.task_id
    await agent._apply_task_processing_result(task_id, task_info, content)
    agent._interrupted_turn_sessions.pop(task_id, None)
    _mark_strands_resumable(agent, resumed=session.strands)
    await agent.task_manager.operations_runtime.run(
        partial(_record_interrupted_turn_resumed, agent.task_manager),
        task_id=task_id,
        steering_id=steering.steering_id,
    )
    return content


# Waits trusted code ends in this process (people decide in the Inbox or on
# setup pages, or the scheduler resumes a timed wait); never sent to a requester.
_LOCAL_WAIT_KINDS = frozenset({ACCESS_REQUEST_INTERRUPT_KIND, TOOL_SETUP_RUN_KIND, TIMED_WAIT_KIND})


def _is_local_wait(record: TaskSteeringInterruptRecord) -> bool:
    return isinstance(record.reason, dict) and record.reason.get("kind") in _LOCAL_WAIT_KINDS


def _local_pause_kinds(records: list[TaskSteeringInterruptRecord]) -> str:
    """The local wait kinds a pause holds, for logs (``access_request,timed_wait``)."""

    kinds = {
        str(record.reason.get("kind"))
        for record in records
        if isinstance(record.reason, dict) and _is_local_wait(record)
    }
    return ",".join(sorted(kinds)) or "-"


def _is_access_request(record: TaskSteeringInterruptRecord) -> bool:
    return isinstance(record.reason, dict) and record.reason.get("kind") == ACCESS_REQUEST_INTERRUPT_KIND


def _is_setup_run(record: TaskSteeringInterruptRecord) -> bool:
    return isinstance(record.reason, dict) and record.reason.get("kind") == TOOL_SETUP_RUN_KIND


def _is_timed_wait(record: TaskSteeringInterruptRecord) -> bool:
    return isinstance(record.reason, dict) and record.reason.get("kind") == TIMED_WAIT_KIND


async def send_interrupt_request_for_result(
    agent: Any,
    *,
    result: Any,
    task: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    invoke_kwargs: Dict[str, Any],
    callback_handler: Callable[..., None],
    full_prompt: str,
    start_notes: Optional[TurnStartNotes] = None,
) -> TaskSteering:
    """Keep the paused turn's Strands agent for its resume and ask for what it waits on.

    The paused turn is the one bound in this context; its Strands agent and
    tool state (its work record's ``strands``) go to the session.
    """

    work = current_task_work()
    if work is None or work.strands is None or work.task_id != task.task_id:
        raise RuntimeError("A turn paused outside its task's work record (runtime_context.task_work).")
    strands = work.strands
    config = mid_turn_steering_config(agent)
    expires_at = _ttl_timestamp(
        config.get("interrupt_response_timeout_seconds", 86400.0)
    )
    interrupt_records = [
        TaskSteeringInterruptRecord(
            interrupt_id=getattr(interrupt, "id", ""),
            name=getattr(interrupt, "name", None),
            reason=getattr(interrupt, "reason", None),
            source="strands",
            expires_at=expires_at,
        )
        for interrupt in list(getattr(result, "interrupts", None) or [])
    ]
    # Access requests wait here for a decision people make in the Inbox; only
    # other interrupts ask the requester (the parent agent or the chat).
    access_interrupts = [record for record in interrupt_records if _is_access_request(record)]
    setup_runs = [record for record in interrupt_records if _is_setup_run(record)]
    timed_waits = [record for record in interrupt_records if _is_timed_wait(record)]
    upstream_interrupts = [record for record in interrupt_records if not _is_local_wait(record)]
    routing_key = None
    if upstream_interrupts:
        routing_key = await resolve_requester_routing_key(
            incoming_header=msg_header,
            incoming_meta=msg_meta,
            agent_id_by_name=agent._agent_id_by_name,
            named_agent_type_queue_map=agent.named_agent_type_queue_map,
            team_id=agent.team_id,
            logger=agent._logger,
            agent_id=agent.id,
            repair_recorder=getattr(agent, "_record_runtime_repair_anomaly", None),
        )
        # Scheduler supervision is self-authored. Sending its interrupt back to the
        # same agent is acknowledged and discarded by the control receiver, not a
        # human review. Reject before persisting a blocker or reserving SDK state.
        if not routing_key or routing_key in {agent.id, RoutingType.SELF_ROUTE.value}:
            strands.replace_before_next_turn = True
            raise UnroutableTaskInterruptError(
                "This task needs input but has no external requester reply route. "
                "No input request was delivered to Inbox. Start the repair from an "
                "interactive conversation so any required review can reach you."
            )
        # COR-2: On protocol 1 / NATS, legacy TaskSteering outbound publish is refused by
        # NatsTransportAdapter._refuse_moved_legacy_publish. Fail cleanly BEFORE mutating
        # _interrupted_turn_sessions, INTERRUPT_REQUEST_EVENT, or ProgressState.WAITING so
        # the task is never stranded in WAITING. (Unit-test AsyncMock team_comms without a
        # NATS adapter or protocol 1 bridge continues to work.)
        team_comms = getattr(agent, "team_comms", None)
        cannot_deliver_legacy_steering = (
            getattr(agent, "_protocol1_work_bridge", None) is not None
            or getattr(team_comms, "_protocol1_outbound_dispatcher", None) is not None
            or getattr(team_comms, "nats_adapter", None) is not None
            or callable(getattr(team_comms, "_ensure_nats_adapter", None))
        )
        if cannot_deliver_legacy_steering:
            strands.replace_before_next_turn = True
            raise UnroutableTaskInterruptError(
                "Upstream Strands interrupt requests cannot be sent over protocol 1 NATS transport; "
                "use task.question or a local wait instead."
            )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_REQUEST,
        target_task_id=task.task_id,
        target_correlation_id=getattr(msg_meta, "msg_correlation_id", None),
        conversation_id=getattr(msg_meta, "conversation_id", None),
        target_agent_id=agent.id,
        target_named_agent_type=agent.named_agent_type,
        interrupts=upstream_interrupts or interrupt_records,
        status=TaskSteeringStatus.PENDING,
        expires_at=expires_at,
    )
    agent._interrupted_turn_sessions[task.task_id] = StrandsInterruptedTurnSession(
        task_id=task.task_id,
        strands=strands,
        invoke_kwargs=dict(invoke_kwargs),
        callback_handler=callback_handler,
        full_prompt=full_prompt,
        msg_content=task,
        msg_header=msg_header.model_copy(deep=True),
        msg_meta=msg_meta.model_copy(deep=True),
        created_at=datetime.now(timezone.utc).isoformat(),
        interrupts=interrupt_records,
        steering_id=steering.steering_id,
        start_notes=start_notes,
    )
    if access_interrupts:
        access_interrupt = access_interrupts[0]
        assert isinstance(access_interrupt.reason, dict)
        waited_ids = access_interrupt_request_ids(access_interrupt.reason)
        await agent.task_manager.operations_runtime.run(
            partial(record_human_interaction_blocker, agent.task_manager),
            task.task_id,
            {
                "kind": ACCESS_REQUEST_BLOCKER,
                ACCESS_REQUEST_ID_KEY: waited_ids[0] if waited_ids else "",
                # One pause for a workflow's batch waits on every listed request.
                ACCESS_REQUEST_IDS_KEY: waited_ids,
                "interrupt_id": access_interrupt.interrupt_id,
                "summary": str(access_interrupt.reason.get("summary") or ""),
                "correlation_id": getattr(msg_meta, "msg_correlation_id", None),
                "conversation_id": getattr(msg_meta, "conversation_id", None),
            },
        )
    staged_setup_run_ids: list[str] = []
    if setup_runs:
        # Stage setup runs (blocker record and run.interrupt_id) BEFORE
        # ProgressState.WAITING is persisted, matching access requests and
        # timed waits so a crash around WAITING never leaves an unblocked task.
        from custom_agents.tool_setup_run_runtime import stage_run

        for setup_run in setup_runs:
            assert isinstance(setup_run.reason, dict)
            staged_setup_run_ids.append(
                await stage_run(
                    agent,
                    task_id=task.task_id,
                    interrupt_id=setup_run.interrupt_id,
                    reason=setup_run.reason,
                    msg_meta=msg_meta,
                )
            )
    timed_wait_decisions: list[Any] = []
    if timed_waits:
        # Stage timed waits (charge and blocker record) BEFORE ProgressState.WAITING
        # is persisted, just like access requests above, so a crash right after
        # WAITING can never leave a waiting task without its wait record.
        from custom_agents.timed_wait_runtime import stage_timed_wait

        deferred_by = (
            "upstream_interrupt"
            if upstream_interrupts
            else ("tool_setup_run" if setup_runs else "access_request")
        )
        defer_for_other_wait = bool(upstream_interrupts or setup_runs)
        for timed_wait in timed_waits:
            assert isinstance(timed_wait.reason, dict)
            timed_wait_decisions.append(
                await stage_timed_wait(
                    agent,
                    task_id=task.task_id,
                    interrupt_id=timed_wait.interrupt_id,
                    reason=timed_wait.reason,
                    msg_meta=msg_meta,
                    defer_for_other_wait=defer_for_other_wait,
                    deferred_by=deferred_by,
                )
            )
    # Already set when the call paused (strands_parts.mark_paused), and kept by
    # a resumed turn's parts since their first pause; the session holds them now.
    strands.replace_before_next_turn = True
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        task.task_id,
        "Strands turn interrupted for requester input.",
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={
            "event": INTERRUPT_REQUEST_EVENT,
            "steering_id": steering.steering_id,
            "interrupt_ids": [record.interrupt_id for record in interrupt_records],
            INTERRUPT_WAITS_ON_REQUESTER_KEY: bool(upstream_interrupts),
        },
    )
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.update_main_task_state,
        task.task_id,
        ProgressState.WAITING,
        datetime.now(timezone.utc).isoformat(),
    )
    if routing_key is None:
        # Every interrupt waits here (access request, setup run, timed wait) and
        # no requester message follows, so the send barrier may not flush the
        # deferred SQLite commits (decision 82) for hours. Flush once now so the
        # saved pause and WAITING survive a power loss.
        await flush_local_pause_commits(
            logger,
            agent_id=str(agent.id),
            task_id=task.task_id,
            pause_kind=_local_pause_kinds(interrupt_records),
        )
    if access_interrupts:
        # F1: If the reviewer decided while the turn was still unwinding into WAITING,
        # resume the live interrupt directly now that WAITING and the blocker are persisted.
        from custom_agents.access_request_runtime import resume_live_access_interrupt_if_decided

        await resume_live_access_interrupt_if_decided(agent, task.task_id)
    for run_id in staged_setup_run_ids:
        # set_up_tools paused the turn (now waiting); trusted code announces the workflow and opens its pages.
        from custom_agents.tool_setup_run_runtime import start_run

        await start_run(agent, task_id=task.task_id, run_id=run_id)
    if timed_wait_decisions:
        from custom_agents.timed_wait_runtime import finish_timed_wait

        for decision in timed_wait_decisions:
            await finish_timed_wait(agent, decision)
    if routing_key is None:
        return steering

    envelope = MessageEnvelope(
        msg_content=steering,
        msg_header=MessageHeader(
            from_agent_id=agent.id,
            to_routing_path=routing_key,
            response_routing_key=agent.id,
            agent_signature="",
            idempotency_key=steering.steering_id,
        ),
        msg_meta=MessageMeta(
            from_agent_name=agent.name,
            msg_correlation_id=getattr(msg_meta, "msg_correlation_id", None),
            conversation_id=getattr(msg_meta, "conversation_id", None),
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=True,
            request_timezone=getattr(msg_meta, "request_timezone", None),
            gateway_context=getattr(msg_meta, "gateway_context", None),
        ),
    )
    try:
        await agent.team_comms.send_message(message=envelope, routing_key=routing_key)
    except BaseException:
        agent._interrupted_turn_sessions.pop(task.task_id, None)
        raise
    return steering


def _saved_proactive_guidance(
    task_info: Any, batch_exists: Callable[[str], bool] = lambda _batch_id: False,
) -> tuple[dict[str, TaskSteering], set[str]]:
    """Keep guidance until the turn that read it records a durable decision.

    A checkpoint records that a live model turn read the guidance. It cannot
    discard it across restart because that turn's model input is in memory.
    A prepared action batch is the existing durable decision boundary.
    """
    pending: dict[str, TaskSteering] = {}
    seen: set[str] = set()
    read_by_turn: set[str] = set()
    for entry in getattr(getattr(task_info, "task", None), "execution_history", []) or []:
        details = entry.details or {}
        event = details.get("event")
        if event == "turn_action_batch_prepared" and batch_exists(details.get("batch_id", "")):
            for key in read_by_turn:
                pending.pop(key, None)
            read_by_turn.clear()
            continue
        if event not in {GUIDANCE_ACCEPTED_EVENT, GUIDANCE_APPLIED_EVENT}:
            continue
        key = details.get("dedupe_key") or details.get("steering_id")
        if not key:
            continue
        seen.add(key)
        if event == GUIDANCE_APPLIED_EVENT:
            read_by_turn.add(key)
        elif GUIDANCE_STEERING_KEY in details:
            pending[key] = TaskSteering.model_validate(details[GUIDANCE_STEERING_KEY])
    return pending, seen


def _pending_guidance_state(manager: Any, task_id: str) -> tuple[dict[str, TaskSteering], frozenset[str]]:
    """The task's saved guidance not yet read by a decided turn, and the ids of the files it may open.

    Both come from one read of the task's record (``conversation_attachments.TaskAttachments``):
    the guidance block names only files among them (``_guidance_file_lines``).
    """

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
    text = await _guidance_block(agent, task_id, guidance, openable)
    consumed.update(guidance_by_key)
    remaining = [
        item for item in agent._pending_proactive_task_steering.get(task_id, [])
        if (item.idempotency_key or item.steering_id) not in guidance_by_key
    ]
    if remaining:
        agent._pending_proactive_task_steering[task_id] = remaining
    else:
        agent._pending_proactive_task_steering.pop(task_id, None)
    return text


class RuntimeSteeringPlugin:
    """Apply queued proactive task guidance at Strands safe checkpoints.

    Waiting guidance cancels the next new tool call with its text, so the
    model reads it before it goes on. A tool call resuming after its pause is
    not new: it runs with its answer and the model gets its real result,
    while the guidance waits for the next new call or the turn's check after
    the call (``custom_agents.sdk.strands.paused_tool_calls``).
    A resumed ``apply_change`` therefore applies the approved plan before the
    model reads guidance sent during the wait (module docstring).
    """

    name = "runtime_steering"

    def __init__(self, agent: Any) -> None:
        self.runtime_agent = agent
        self._paused_calls = PausedToolCalls()
        _register_terminal_task_steering_cleanup(agent)

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before_tool_call)
        self._paused_calls.register_hooks(registry)

    async def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        # Every call is recorded whatever the settings say: steering turned on
        # during a pause must not make the resumed call look new.
        resumed = self._paused_calls.start(event)
        agent = self.runtime_agent
        if not mid_turn_steering_enabled(agent):
            return
        config = mid_turn_steering_config(agent)
        if not bool(config.get("apply_proactive_guidance_before_tools", True)):
            return
        # The task of the turn this tool call belongs to (runtime_context.task_work).
        task_id = bound_task_id()
        if resumed:
            _log_resumed_tool_call(agent, task_id, event)
            return
        text = await consume_pending_proactive_guidance_message(agent, task_id)
        if not text:
            return
        event.cancel_tool = (
            "Tool call cancelled because new requester steering arrived while this task was in flight. "
            "You MUST incorporate this guidance immediately before deciding whether to retry the tool or choose a different path.\n"
            f"{text}"
        )


def _log_resumed_tool_call(agent: Any, task_id: Optional[str], event: BeforeToolCallEvent) -> None:
    """Log a tool call that resumed after its pause and how much guidance waits for the next call.

    The count comes from the task's list in memory, not the task store. Only
    the process that paused can resume (its session is in memory and a
    restart drops it), and that process keeps every guidance it accepted in
    the list until a turn reads it. A store read here could fail the resumed
    call, which is the result this rule keeps.
    """

    waiting = len(agent._pending_proactive_task_steering.get(task_id, ())) if task_id else 0
    agent._logger.info(
        "[%s] A resumed tool call keeps its result; any pending guidance waits for the next call. "
        "event=task_steering_resumed_tool_call task_id=%s tool=%s tool_use_id=%s guidance_waiting=%s",
        agent.id,
        task_id or "-",
        event.tool_use.get("name"),
        event.tool_use.get("toolUseId"),
        waiting,
    )


def _guidance_file_lines(item: TaskSteering, openable: frozenset[str]) -> list[str]:
    """The lines naming a guidance's files: those the task can open by id, and how many others it cannot.

    A guidance taken since the update holds only kept files, all among the
    task's own. One the lead took before the update and restores from its
    history holds its files as they arrived, with no files entry, so they
    never became the task's (``conversation_attachments``): naming them
    would point the model at ids the tools refuse.
    """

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
    """The guidance as the model reads it, after recording that a turn read each one.

    ``openable`` are the ids of the files the task may open by id
    (``_pending_guidance_state``).
    """

    lines = []
    for item in guidance:
        if task_id:
            if not await _record_guidance_history(agent, task_id, item, applied=True):
                raise RuntimeCustodyLost(agent.id, CustodyStore.TASK_RUNTIME)
        lines.append(
            render_fenced_message_content(
                str(item.guidance_text or ""),
                label="STEERING GUIDANCE",
            )
        )
        lines.extend(f"  {line}" for line in _guidance_file_lines(item, openable))
        if item.replied_message is not None:
            lines.extend(
                f"  {line}"
                for line in render_replied_message_lines(
                    item.replied_message, subject="guidance"
                )
            )
    return "\n".join(lines)


# -- a person's guidance from tasks.steer on the holder (Step 8 A3, C02) -------------

PERSON_GUIDANCE_SOURCE = "person_as_is"
# How long the holder waits before it takes a person's guidance again whose copies did not
# reach every delegated subtask's worker: the gateway's held-guidance retry timer before Step 8.
GUIDANCE_PASS_ON_RETRY_SECONDS = 15.0
ProtocolFilesKeeper = Callable[..., Awaitable[list[UserTaskAttachment]]]


def answers_waiting_question(agent: Any, task_info: Any) -> bool:
    """Whether a person's guidance for this task answers the question its turn paused on (C02, C13).

    True only while the task still awaits a requester's answer: never while an answer is
    already queued in ``_pending_interrupt_responses``, while the resumed turn is running
    (``session.resuming`` or ``task_info.state in RUNNING_STATES``), or while the live
    session is paused solely on local waits (access decision, tool setup run, timed wait).
    """

    task_id = task_info.task.task_id
    if (getattr(agent, "_pending_interrupt_responses", None) or {}).get(task_id) is not None:
        return False
    if getattr(task_info, "state", None) in RUNNING_STATES:
        return False
    session = (getattr(agent, "_interrupted_turn_sessions", None) or {}).get(task_id)
    if session is not None:
        if getattr(session, "resuming", False):
            return False
        return any(not _is_local_wait(record) for record in session.interrupts)
    return waits_on_requester(task_info.task)


def _processed_steering_ids(agent: Any) -> set[str]:
    seen = getattr(agent, "_processed_task_steering_ids", None)
    if not isinstance(seen, set):
        seen = set()
        agent._processed_task_steering_ids = seen
    return seen


def _task_steer_answer_channel(agent: Any, keep_files: ProtocolFilesKeeper, raw_attachments: Sequence[Mapping[str, Any]]) -> AnswerChannel:
    """The ``task.steer`` transport: verified ``UA1_BLOBS`` files, and a refusal the team services see.

    Files are checked against ``UA1_BLOBS`` and recorded in the task's history
    (``protocol1_control_work.verify_and_keep_protocol1_steer_attachments``), then merged
    into the request's conversation turn, as the gateway's guidance files were. A refusal
    raises ``DeliveryRefused("task_closed")``: the holder answers ``delivery.refused`` and
    the team services tell the person their message was not used (C03).
    """

    async def keep(task_info: Any, steering: TaskSteering) -> Optional[TaskSteering]:
        verified = await keep_files(agent, task_info, raw_attachments, steer_id=steering.steering_id)
        if verified:
            await asyncio.to_thread(
                record_turn_attachments,
                getattr(agent, "_conversation_store", None),
                task_info,
                list(verified),
                logger=agent._logger,
            )
        return steering.model_copy(update={"attachments": list(verified)})

    async def accepted(steering: TaskSteering, reason: str) -> None:
        agent._logger.info(
            "[%s] A person's task.steer was taken. event=task_steer_person_taken task_id=%s steer_id=%s reason=%s",
            agent.id, steering.target_task_id, steering.steering_id, reason,
        )

    async def refused(
        steering: TaskSteering,
        status: TaskSteeringStatus,
        reason: str,
        status_code: TaskSteeringStatusCode | None = None,
        task_info: Any = None,
        kept_now: Sequence[UserTaskAttachment] = (),
    ) -> None:
        from custom_transport.protocol1.durable_receiver import DeliveryRefused

        _warn_files_kept_for_refused_message(agent, task_info, steering, kept_now)
        agent._logger.warning(
            "[%s] Refused a person's task.steer; the team services tell the person. "
            "event=task_steer_person_refused task_id=%s steer_id=%s status=%s status_code=%s reason=%s",
            agent.id, steering.target_task_id, steering.steering_id, status.value,
            status_code.value if status_code else "-", reason,
        )
        raise DeliveryRefused("task_closed", task_id=steering.target_task_id)

    return AnswerChannel(keep_files=keep, accepted=accepted, refused=refused)


async def apply_person_task_steer(
    agent: Any,
    *,
    task_info: Any,
    decoded: Any,
    keep_files: ProtocolFilesKeeper,
) -> str:
    """Take a person's guidance from ``tasks.steer`` (a verified ``task.steer`` from the team services).

    - An answer to the question the task's turn paused on (``answers_waiting_question``)
      goes through ``_take_interrupt_response``, as the gateway's interrupt answer did:
      the live paused turn resumes with it, or after a restart it becomes recovery
      guidance when ``allow_restart_fallback`` allows, otherwise it is refused as stale.
      This works with mid-turn steering off, as before.
    - Any other guidance needs mid-turn steering on. Its files are kept first, then the
      guidance is saved in the task's history and queued for the turn, and passed on to
      the workers holding the task's delegated subtasks (``FORWARDED_GUIDANCE_FILES_LINE``
      in place of the files). When a copy did not go out, the delivery is taken again in
      ``GUIDANCE_PASS_ON_RETRY_SECONDS`` (``DeferDelivery``), up to
      ``GUIDANCE_PASS_ON_ATTEMPTS`` times; the repeat finds the guidance saved and only
      passes it on again, as the gateway's resend did.

    Every refusal raises ``DeliveryRefused`` so the person is told (C03).
    """

    # Imported here: the gateway's command-line runs import this module and must not load
    # the protocol 1 wire models (tests/test_gateway_message_host.py).
    from custom_transport.protocol1.durable_receiver import DeliveryRefused

    task_id = task_info.task.task_id
    text = (decoded.guidance_text or "").strip()
    if not text:
        raise DeliveryRefused("task_unknown", task_id=task_id)
    channel = _task_steer_answer_channel(agent, keep_files, decoded.attachments)
    conversation_id = getattr(getattr(task_info, "meta", None), "conversation_id", None)
    seen = _processed_steering_ids(agent)
    _saved, saved_keys = _saved_proactive_guidance(task_info)
    # Deduplicate already-taken answers before branching on answers_waiting_question /
    # mid_turn_steering_enabled so redeliveries after resume or restart do not trigger a
    # false refusal notice or re-apply the answer as proactive guidance (C13).
    if _answer_was_taken(task_info, decoded.steer_id) or (
        decoded.steer_id in seen and decoded.steer_id not in saved_keys
    ):
        return "duplicate_answer"
    if decoded.steer_id in saved_keys:
        guidance = TaskSteering(
            steering_id=decoded.steer_id,
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            target_task_id=task_id,
            conversation_id=conversation_id,
            guidance_text=text,
            replied_message=decoded.replied_message,
            status=TaskSteeringStatus.ACCEPTED,
            idempotency_key=decoded.steer_id,
        )
        # Taken already: pass it on again with the files an earlier delivery kept.
        kept = list(kept_message_files(task_info.task, decoded.steer_id))
        await _pass_on_person_guidance(agent, task_id, guidance.model_copy(update={"attachments": kept}))
        return "duplicate_guidance"
    if answers_waiting_question(agent, task_info):
        answer = TaskSteering(
            steering_id=decoded.steer_id,
            steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
            target_task_id=task_id,
            conversation_id=conversation_id,
            guidance_text=text,
            replied_message=decoded.replied_message,
            idempotency_key=decoded.steer_id,
        )
        return await _take_interrupt_response(agent, task_info, answer, decoded.steer_id, channel) or "answer_refused"

    if not mid_turn_steering_enabled(agent):
        agent._logger.info(
            "[%s] Refused a person's guidance because mid-turn steering is off for this agent. "
            "event=holder_task_steer_disabled task_id=%s steer_id=%s",
            agent.id, task_id, decoded.steer_id,
        )
        raise DeliveryRefused("task_closed", task_id=task_id)
    guidance = TaskSteering(
        steering_id=decoded.steer_id,
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=task_id,
        conversation_id=conversation_id,
        guidance_text=text,
        replied_message=decoded.replied_message,
        status=TaskSteeringStatus.ACCEPTED,
        idempotency_key=decoded.steer_id,
    )
    accepted = await channel.keep_files(task_info, guidance)
    if accepted is None or not await _record_guidance_history(agent, task_id, accepted, applied=False):
        await channel.refused(
            guidance,
            TaskSteeringStatus.STALE,
            "This agent no longer holds the target task.",
            TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND,
            task_info=task_info,
            kept_now=accepted.attachments if accepted is not None else (),
        )
    assert accepted is not None
    seen.add(decoded.steer_id)
    pending = getattr(agent, "_pending_proactive_task_steering", None)
    if not isinstance(pending, dict):
        pending = {}
        agent._pending_proactive_task_steering = pending
    pending.setdefault(task_id, []).append(accepted)
    schedule_pending_work(agent)
    await _pass_on_person_guidance(agent, task_id, accepted)
    return "guidance_applied"


async def _pass_on_person_guidance(agent: Any, task_id: str, steering: TaskSteering) -> None:
    """Pass a person's guidance on to the delegated subtasks' workers; retry the delivery when a copy failed."""

    from custom_transport.protocol1.durable_receiver import DeferDelivery

    result = await _forward_proactive_guidance_to_pending_subtasks(agent, task_id, steering)
    attempts = _count_pass_on_attempts(agent, task_id, steering, result)
    if 0 < attempts < GUIDANCE_PASS_ON_ATTEMPTS:
        raise DeferDelivery(
            delay_seconds=GUIDANCE_PASS_ON_RETRY_SECONDS,
            reason="guidance_pass_on_failed",
            progressive=False,
        )


def register_protocol1_steering_hooks() -> None:
    """Register guidance hooks for protocol 1 ``task.steer`` handling without a module cycle (C36, C45)."""

    from custom_agents.protocol1_control_work import register_task_steering_hooks

    register_task_steering_hooks(
        record_guidance_history=_record_guidance_history,
        saved_proactive_guidance=_saved_proactive_guidance,
        mid_turn_steering_enabled=mid_turn_steering_enabled,
        person_guidance=apply_person_task_steer,
    )

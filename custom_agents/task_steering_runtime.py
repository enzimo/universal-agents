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
(``task_message_runtime.apply_task_processing_result``), after the decision's
actions were carried out, and the task runs again with it. A tool call
resuming after its pause (``set_up_tools``, ``request_access``,
``apply_change``, any local Strands interrupt) is not a new call: it runs with
its answer and the model gets its real result, while the guidance waits for
the next new call or the check after the call
(``custom_agents.sdk.strands.paused_tool_calls`` tells such a call apart).
Cancelling it threw away the answer the task waited for. So a change approved
in the Inbox while guidance waits is applied before the model reads it; people
stop such a change by declining it or stopping the request.

Files sent with a person's guidance or interrupt answer arrive via signed
protocol 1 ``task.steer``: team services verify that each file belongs to the
person (``team_services.tasks.TaskOperations._attachments_owned`` /
``team_services.blobs.BlobService.attachment_owned_by``) before signing
``task.steer``, and the agent (``apply_person_task_steer``, backed by
``protocol1_control_work.verify_and_keep_protocol1_steer_attachments``) then
checks blob integrity (SHA-256 digest and byte size) against ``UA1_BLOBS`` and
records them in the task's history and conversation turn before acknowledging
the delivery, so the model sees them by name and id with the guidance or answer
text. They then stay usable by id
after the guidance is read and after a restart
(``custom_agents.conversation_attachments``). Guidance sent on to the task's
workers carries no files, only a line saying how many came with it and that the
team lead has them: a worker's files are the ones its delegation named. A
guidance the lead took before the update and restores from its history names
only files the task can open by id; any others were saved before files were
recorded, and the block says how many, so the model can ask for them again.

Files are recorded before the message itself, so a message can be refused
after its files were kept. That happens when (1) a guidance's task ends
between its files entry and the guidance entry; (2) an earlier delivery of the
same message recorded its files and then failed or stopped before the message
itself was recorded (a store error, a restart), and a redelivery is refused
because mid-turn steering was turned off meanwhile; or (3) for persisted
waiting-for-requester state only (new pauses wait locally and
``send_interrupt_request_for_result`` refuses upstream Strands interrupts
before saving anything), an interrupt answer's live session is gone with the
restart fallback off. The files then stay on the turn and among the task's
files while the person is told the message was not used. Every such refusal
logs ``event=sent_files_kept_message_refused`` with the task, the message and
the files (``_warn_files_kept_for_refused_message``: the files this delivery
kept, and those the task's history records for the message's ``steering_id``).
A resend whose task is no longer held here at all cannot read its record and
logs nothing; its files stay on the conversation turn. A resend of a message
the task already took (its guidance entry, or a persisted answer's resumed
turn or recovery entry, is in the history) that is still refused logs
``event=sent_files_taken_message_resend_refused`` at info level
(``_message_was_taken``).
"""

from __future__ import annotations

import logging
import asyncio
from functools import partial
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence

from strands.hooks import BeforeToolCallEvent, HookRegistry

from custom_agents._ports import (
    COMMIT_FLUSH_PORT,
    PENDING_WORK_RUNTIME_PORT,
    TASK_STATE_TRANSITIONS_PORT,
)
from custom_agents.conversation_attachments import (
    TaskAttachments,
    kept_message_files,
    sent_file_lines,
)
from custom_agents.prompt_context_sanitization import (
    render_knowledge_view_lines,
    render_message_background_lines,
    render_replied_message_lines,
)
from custom_agents.verified_sender import render_fenced_message_content
from runtime_settings.requester_waits import (
    ANSWER_TAKEN_EVENTS,
    GUIDANCE_ACCEPTED_EVENT,
    GUIDANCE_APPLIED_EVENT,
    INTERRUPT_REQUEST_EVENT,
    INTERRUPT_RESPONSE_RECOVERY_EVENT,
    INTERRUPT_RESUMED_EVENT,
    INTERRUPT_WAITS_ON_REQUESTER_KEY,
    RUNNING_STATES,
    waits_on_requester,
)
from custom_agents.conversation_runtime import record_turn_attachments
from ua_kernel.provider_errors import (
    ProviderTimeoutError,
    classify_provider_error,
)
from access_catalog.tool_call_limits import (
    ToolCallLimitCallbackHandler,
    ToolCallLimitExceeded,
)
from custom_agents.sdk.strands.paused_tool_calls import PausedToolCalls, call_paused
from custom_agents.sdk.strands.turn import late_guidance_instruction
from custom_agents.sdk.strands.turn_tool_stop import (
    TURN_CANCELLED_REASON,
    invoke_with_tool_stop,
    stop_tool_calls,
)
from custom_agents.worker_limit_handover import (
    find_tool_call_limit_handler,
    find_worker_handover_collector,
)
from storage.task_runtime_state import TurnStartNotes
from runtime_hosting.execution_lanes import is_parallel_lane
from custom_agents._ports import TURN_CONTEXT_PORT
from ua_kernel.ports.turn_context import TaskWork
from runtime_hosting.agent_execution import current_lane
from ua_kernel.ports.tool_stop import ToolStopHandle
from ua_kernel.turn_errors import TurnActionRefused
from custom_agents.turn_failure_runtime import UnroutableTaskInterruptError, settle_failed_turn
from ua_kernel.turn_errors import TurnActionRecoveryScheduled
from ua_kernel.shared_work_text import SHARED_WORK_WAIT_KIND, SHARED_WORK_WAIT_RESPONSE_KIND
from runtime_settings.timed_wait_rules import TIMED_WAIT_KIND, TIMED_WAIT_RESPONSE_KIND
from custom_messages.contracts.task_v1 import entry_written_by_this_task
from custom_messages.records.tool_setup_runs import (
    TOOL_SETUP_RUN_KIND,
    TOOL_SETUP_RUN_RESPONSE_KIND,
)
from custom_agents._ports import TASK_HUMAN_BLOCKERS_PORT
from runtime_settings.task_blocker_rules import ACCESS_REQUEST_BLOCKER, CHANGE_REVIEW_BLOCKER
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.routing_v1 import (
    MessageHeader,
    MessageMeta,
    SESSION_GUIDANCE_SOURCES,
)
from custom_messages.contracts.task_v1 import (
    ACCESS_REQUEST_ID_KEY,
    ACCESS_REQUEST_IDS_KEY,
    ACCESS_REQUEST_INTERRUPT_KIND,
    CHANGE_REVIEW_CASE_ID_KEY,
    CHANGE_REVIEW_INTERRUPT_KIND,
    CHANGE_REVIEW_REQUEST_ID_KEY,
    Task,
    TaskSteering,
    TaskSteeringInterruptRecord,
    access_interrupt_request_ids,
    change_review_interrupt_request_id,
)
from custom_messages.enums import (
    ProgressState,
    TaskHistoryImportance,
    TaskHistoryType,
    TaskSteeringStatus,
    TaskSteeringStatusCode,
    TaskSteeringType,
)
from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

logger = logging.getLogger(__name__)
# ``details`` key of an accepted guidance's history entry that holds the whole
# ``TaskSteering`` (``record_guidance_history``); restart rebuilds pending
# guidance from it, and the upgrade notice reads the files releases before
# 0.9.12 kept only there (``custom_agents.stuck_tasks``).
GUIDANCE_STEERING_KEY = "steering"
# History events that record an interrupt answer as taken live in
# ``runtime_settings.requester_waits`` so the holder and team services agree on when a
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
    # True once ``resume_interrupted_task_turn`` has popped the answer and is running
    # the resumed turn. Keeps follow-up messages out of ``turn_execution.pending_interrupt_responses``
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
            agent.turn_execution.interrupted_turn_sessions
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

    work = TURN_CONTEXT_PORT.require().current_task_work()
    if work is None or work.task_id != task_id:
        raise RuntimeError("A turn took its Strands agent outside its task's work record (runtime_context.task_work).")
    lane = current_lane()
    if is_parallel_lane(lane):
        # A parallel request's turn calls its lane's own agent, built afresh
        # when an interrupt still holds the old one (execution_lanes_runtime.strands_parts_for_lane).
        from custom_agents._ports import EXECUTION_LANES_RUNTIME_PORT

        work.strands = EXECUTION_LANES_RUNTIME_PORT.require().strands_parts_for_lane(agent, lane)
        return False
    current = agent.strands_runtime.strands_parts
    session_owners = _session_holders(agent, current)
    replaced = bool(current.replace_before_next_turn or session_owners)
    if replaced:
        _rotate_main_strands_agent(agent, task_id=task_id, session_owners=session_owners)
    work.strands = agent.strands_runtime.strands_parts
    return replaced


def _rotate_main_strands_agent(agent: Any, *, task_id: Optional[str], session_owners: list[str]) -> None:
    current = agent.strands_runtime.strands_agent
    previous_id = id(current) if current is not None else None
    agent.create_strands_agent()
    replacement = agent.strands_runtime.strands_agent
    if replacement is None or replacement is current:
        raise RuntimeError(
            "Could not isolate a live Strands interrupt from a new task turn."
        )
    # No interrupted task ids: the old agent holds a pause no session will
    # resume (a turn ended before saving it, or its task ended while it waited).
    agent.logger.warning(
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
            partial(TASK_HUMAN_BLOCKERS_PORT.require().clear_human_interaction_blocker, task_manager), task_id
        )
    return _discard_task_steering_memory(agent, task_id=task_id, reason=reason)


def _discard_task_steering_memory(
    agent: Any,
    *,
    task_id: str,
    reason: str,
) -> bool:
    """Discard all in-memory steering state when a task becomes terminal."""

    pending_response = agent.turn_execution.pending_interrupt_responses.pop(
        task_id, None
    )
    session = agent.turn_execution.interrupted_turn_sessions.pop(task_id, None)
    proactive = agent.turn_execution.pending_proactive_task_steering.pop(
        task_id, None
    )
    agent.turn_execution.consumed_task_steering_ids.pop(task_id, None)
    agent.turn_execution.consumed_turn_guidance_view_sessions.pop(task_id, None)
    from custom_agents.worker_steering_hold import get_worker_hold_registry

    # C28: Drop per-task steering hold state, closed-session markers, and sequence counters on terminalization.
    get_worker_hold_registry(agent).clear_all_for_task(task_id)
    # C37: Prune per-root lead steering coordinator state on terminalization so long-lived leads do not leak.
    lead_coord = agent.turn_execution.lead_steering_coordinator
    if lead_coord is not None and callable(getattr(lead_coord, "clear_for_root", None)):
        lead_coord.clear_for_root(task_id)
    if session is not None:
        # Its agent still holds the interrupt; no later turn may reuse it.
        session.strands.replace_before_next_turn = True
    discarded = bool(session is not None or pending_response is not None or proactive)
    if discarded:
        agent.logger.info(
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
            TASK_HUMAN_BLOCKERS_PORT.require().clear_human_interaction_blocker(agent.task_manager, task_id)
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


async def record_guidance_history(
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
    knowledge_view: Optional[Any] = None,
    referenced_conversations: Sequence[Any] = (),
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
        knowledge_view=knowledge_view,
        referenced_conversations=referenced_conversations,
        person_steering_id=person_steering_id,
    )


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
        agent.logger.info(
            "A resend of a message the task already took was refused; its files stay with the task. "
            "event=sent_files_taken_message_resend_refused task_id=%s steering_id=%s attachment_ids=%s",
            task_info.task.task_id,
            steering.steering_id,
            ",".join(kept),
        )
        return
    agent.logger.warning(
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
        entry_written_by_this_task(entry, events=_ANSWER_TAKEN_EVENTS)
        and (entry.details or {}).get("steering_id") == steer_id
        for entry in list(task_info.task.execution_history or [])
    )


def _message_was_taken(task_info: Any, steering: TaskSteering) -> bool:
    """Whether the task's history records this guidance or interrupt answer as taken.

    A guidance is taken once its own entry is written (its key is among
    ``saved_proactive_guidance``'s); an answer once its resumed turn or its
    recovery guidance is recorded (``_ANSWER_TAKEN_EVENTS``). A refused
    resend of such a message is a duplicate that came too late, not a message
    lost after its files were kept.
    """

    if steering.steering_type == TaskSteeringType.PROACTIVE_GUIDANCE:
        _pending, taken = saved_proactive_guidance(task_info)
        return (steering.idempotency_key or steering.steering_id) in taken
    return _answer_was_taken(task_info, steering.steering_id)


# Said in a restored guidance's block for files it carries that the task
# cannot open: the lead took it before the update and it was saved before
# files were recorded (``_guidance_file_lines``).
GUIDANCE_FILES_NOT_OPENABLE_LINE = (
    "{count} file(s) sent with this guidance were saved before files were recorded, so they cannot be opened; "
    "if the task needs them, ask the person to send them again."
)


@dataclass(frozen=True)
class AnswerChannel:
    """How ``task.steer`` keeps an answer's files and reports the outcome.

    A person's ``task.steer`` from ``team_services`` (``apply_person_task_steer``,
    Step 8 C02) takes a clarifying question's answer through
    ``_take_interrupt_response``:

    - ``keep_files(task_info, steering)``: the answer with only the files kept, after
      recording them; None when the task is gone.
    - ``accepted(steering, reason)``: record that the answer was taken.
    - ``refused(steering, status, reason, status_code, task_info, kept_now)``: log
      any kept files and raise ``DeliveryRefused`` so ``team_services`` tells the
      person (``team_services.person_steering``).
    """

    keep_files: Callable[[Any, TaskSteering], Awaitable[Optional[TaskSteering]]]
    accepted: Callable[[TaskSteering, str], Awaitable[None]]
    refused: Callable[..., Awaitable[None]]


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
    if agent.turn_execution.interrupted_turn_sessions.get(task_id) is None and not restart_allowed:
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
    # Never persist untrusted referenced-thread card text inside the authoritative
    # steering recovery directive. Save only neutral reference metadata before the
    # recovery directive / task enqueue so restart recovery re-checks access and
    # renders cards in Layer 5 without marking the answer taken prematurely.
    response_text = _format_interrupt_responses(steering)
    serialized_refs = [r.model_dump() for r in (steering.referenced_conversations or ())]
    if serialized_refs:
        count = len(serialized_refs)
        noun = "conversation" if count == 1 else "conversations"
        response_text = (
            f"{response_text}\n\n"
            f"Note: The requester attached {count} referenced {noun} "
            "(shown separately if access is confirmed)."
        )
    # Distinct replies can contain the same paragraphs. Keep the event
    # identity in the note so text deduplication cannot erase a correction.
    recovery_directive = (
        "Runtime mid-turn interrupt response received "
        f"for steering event {dedupe_key} after the live Strands session was unavailable. "
        "Continue the original task using this requester input as authoritative steering:\n"
        f"{response_text}"
    )
    recovery_refs_details: dict[str, Any] = {
        "event": "task_steering_interrupt_response_recovery_refs",
        "steering_id": steering.steering_id,
        "dedupe_key": dedupe_key,
        "referenced_conversations": serialized_refs,
    }
    recovery_history_details: dict[str, Any] = {
        "event": INTERRUPT_RESPONSE_RECOVERY_EVENT,
        "steering_id": steering.steering_id,
        "dedupe_key": dedupe_key,
    }
    if serialized_refs:
        recovery_history_details["referenced_conversations"] = serialized_refs
    # Read again: the live session may have ended while the files were recorded.
    session = agent.turn_execution.interrupted_turn_sessions.get(task_id)
    if session is not None:
        if restart_allowed:
            # Persist neutral reference metadata BEFORE saving the recovery directive
            # so a crash before live resume never runs the directive without its refs.
            if serialized_refs:
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.append_history_entry,
                    task_id,
                    "Mid-turn interrupt response reference metadata recorded for recovery.",
                    entry_type=TaskHistoryType.TASK_EVENT,
                    importance=TaskHistoryImportance.NORMAL,
                    details=recovery_refs_details,
                )
            # CON-3: Durably persist the received interrupt answer BEFORE returning
            # ANSWER_TAKEN_LIVE (and before JetStream ACK) so a crash before
            # resume_interrupted_task_turn executes recovers the answer on restart.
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
                details=recovery_history_details,
            )
            session.pending_recovery_directive = recovery_directive
        _note_replaced_setup_answer(agent, task_id, steering)
        agent.turn_execution.pending_interrupt_responses[task_id] = steering
        agent.turn_execution.processed_task_steering_ids.add(dedupe_key)
        await channel.accepted(steering, "Interrupt response accepted for live Strands resume.")
        # The Core NATS subscription must remain free to answer status and
        # stop requests while the resumed SDK turn runs.
        PENDING_WORK_RUNTIME_PORT.require().schedule_pending_work(agent)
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
        partial(TASK_HUMAN_BLOCKERS_PORT.require().clear_answered_blocker, agent.task_manager),
        task_id,
        _structured_answers(steering),
        answered_interrupt_ids=answered_ids,
    )
    # Persist neutral reference metadata BEFORE appending the resume directive and
    # enqueueing the task, using a non-answer-taken event so redelivery still completes
    # recovery on crash while startup never runs the directive without its references.
    if serialized_refs:
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.append_history_entry,
            task_id,
            "Mid-turn interrupt response reference metadata recorded for restart-safe recovery.",
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.NORMAL,
            details=recovery_refs_details,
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
        details=recovery_history_details,
    )
    agent.turn_execution.processed_task_steering_ids.add(dedupe_key)
    await channel.accepted(steering, "Interrupt response accepted as durable recovery guidance.")
    PENDING_WORK_RUNTIME_PORT.require().schedule_pending_work(agent)
    return ANSWER_TAKEN_RECOVERY


def _note_replaced_setup_answer(agent: Any, task_id: str, steering: TaskSteering) -> None:
    """Log an answer that replaces a held ``set_up_tools`` or timed-wait answer before the turn took it.

    For setup runs, ``set_up_tools`` re-reads the run when it resumes; for timed
    waits, the resumed turn clears the marked record (``clear_answered_blocker``)
    and the tool reports ``ended_early``.
    """

    pending = agent.turn_execution.pending_interrupt_responses.get(task_id)
    if pending is None:
        return
    responses = [
        item["response"]
        for item in (pending.interrupt_responses or [])
        if isinstance(item.get("response"), dict)
    ]
    if any(resp.get("kind") == TOOL_SETUP_RUN_RESPONSE_KIND for resp in responses):
        agent.logger.warning(
            "An answer replaced a held setup answer before the paused turn took it. "
            "event=tool_setup_answer_replaced task_id=%s steering_id=%s replaced_steering_id=%s",
            task_id,
            steering.steering_id,
            pending.steering_id,
        )
    elif any(resp.get("kind") == TIMED_WAIT_RESPONSE_KIND for resp in responses):
        agent.logger.warning(
            "An answer replaced a held timed-wait answer before the paused turn took it. "
            "event=timed_wait_answer_replaced task_id=%s steering_id=%s replaced_steering_id=%s",
            task_id,
            steering.steering_id,
            pending.steering_id,
        )
    elif any(resp.get("kind") == SHARED_WORK_WAIT_RESPONSE_KIND for resp in responses):
        agent.logger.warning(
            "An answer replaced a held shared-work wait answer before the paused turn took it. "
            "event=shared_work_wait_answer_replaced task_id=%s steering_id=%s replaced_steering_id=%s",
            task_id,
            steering.steering_id,
            pending.steering_id,
        )


def _format_interrupt_responses(
    steering: TaskSteering,
    *,
    reference_cards_text: str = "",
) -> str:
    if steering.guidance_text:
        text = steering.guidance_text.strip()
    else:
        fragments = []
        for item in steering.interrupt_responses:
            interrupt_id = item.get("interrupt_id") or item.get("interruptId")
            fragments.append(f"- {interrupt_id}: {item.get('response')}")
        text = "\n".join(fragments) if fragments else "(empty response)"
    return _interrupt_reply_text(text, steering, reference_cards_text=reference_cards_text)


def _interrupt_reply_text(
    text: str,
    steering: TaskSteering,
    *,
    reference_cards_text: str = "",
) -> str:
    """Keep the same background label, reference cards, and file list in SDK resume and durable recovery notes."""
    parts = [text]
    files = sent_file_lines(steering.attachments, subject="answer")
    if files:
        parts.append("\n".join(files))
    if steering.replied_message is not None:
        parts.append("\n".join(render_replied_message_lines(steering.replied_message, subject="answer")))
    if steering.knowledge_view is not None:
        parts.append("\n".join(render_knowledge_view_lines(steering.knowledge_view, subject="answer")))
    if reference_cards_text:
        parts.append(reference_cards_text)
    return "\n\n".join(parts)


def _build_interrupt_response_blocks(
    session: StrandsInterruptedTurnSession,
    steering: TaskSteering,
    *,
    shared_work_note: str = "",
    reference_cards_text: str = "",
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
            response = _interrupt_reply_text(
                response,
                steering,
                reference_cards_text=(reference_cards_text if index == 0 else ""),
            )
            if shared_work_note and index == 0:
                response = f"{response}\n\n{shared_work_note}" if response else shared_work_note
        elif isinstance(response, dict) and shared_work_note and index == 0:
            response = {**response, "shared_work_context": shared_work_note}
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

    from custom_agents.shared_work_runtime import (
        resume_without_paused_turn as resume_shared_work_wait_without_paused_turn,
    )
    from custom_agents._ports import TOOL_SETUP_RUN_PORT
    from custom_agents._ports import TIMED_WAIT_RUNTIME_PORT

    if await TOOL_SETUP_RUN_PORT.require().resume_without_paused_turn(agent, task_id, steering, why=why):
        return
    if await TIMED_WAIT_RUNTIME_PORT.require().resume_without_paused_turn(agent, task_id, steering, why=why):
        return
    await resume_shared_work_wait_without_paused_turn(agent, task_id, steering, why=why)


async def resume_interrupted_task_turn(agent: Any, task_id: str) -> Optional[Any]:
    """Resume an in-memory Strands interrupt and apply the resulting task output.

    The resumed turn is this task's handling: it binds the task's work record
    and calls the paused turn's own Strands agent (``StrandsInterruptedTurnSession.strands``).
    """

    with TURN_CONTEXT_PORT.require().task_work(task_id) as work:
        return await _resume_interrupted_task_turn(agent, task_id, work)


async def _resume_interrupted_task_turn(agent: Any, task_id: str, work: TaskWork) -> Optional[Any]:
    session = agent.turn_execution.interrupted_turn_sessions.get(task_id)
    steering = agent.turn_execution.pending_interrupt_responses.pop(task_id, None)
    if session is None or steering is None:
        if steering is not None:
            await _answer_not_taken(agent, task_id, steering, why="paused_turn_gone")
        return None
    session.resuming = True

    task_info = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, task_id
    )
    if task_info is None:
        agent.turn_execution.interrupted_turn_sessions.pop(task_id, None)
        await agent.task_manager.operations_runtime.run(
            partial(TASK_HUMAN_BLOCKERS_PORT.require().clear_human_interaction_blocker, agent.task_manager), task_id
        )
        return None

    from custom_agents.shared_work_context import build_shared_work_context_for_agent_async

    sw_ctx = await build_shared_work_context_for_agent_async(agent, session.msg_meta, task_id=task_id)
    ref_cards_text = ""
    if steering.referenced_conversations:
        from custom_agents.context_engine.thread_references import (
            render_referenced_conversations_block_for_agent,
        )

        ref_cards_text = (
            await asyncio.to_thread(
                render_referenced_conversations_block_for_agent,
                agent,
                steering.referenced_conversations,
                identity_meta=session.msg_meta,
                task_id=task_id,
            )
        ).text
    response_blocks = _build_interrupt_response_blocks(
        session,
        steering,
        shared_work_note=sw_ctx.text,
        reference_cards_text=ref_cards_text,
    )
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
        partial(TASK_STATE_TRANSITIONS_PORT.require().clear_answered_blocker_with_resume_note, agent.task_manager),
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
    from custom_agents.turn_registry import end_turn, start_turn

    # A resumed turn is a new turn: it gets its own stop for its commands.
    tool_stop = start_turn(agent, task_id)
    shutdown_cancelled = False
    try:
        try:
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.update_main_task_state,
                task_id,
                ProgressState.IN_PROGRESS,
                datetime.now(timezone.utc).isoformat(),
            )
            if sw_ctx.commit is not None:
                sw_ctx.commit()
            return await _run_resumed_turn(agent, session, steering, task_info, response_blocks, tool_stop)
        except Exception as exc:
            # The task holds the execution slot (IN_PROGRESS above). Unhandled, it
            # kept it and no queued task ever started again (turn_failure_runtime).
            agent.turn_execution.interrupted_turn_sessions.pop(task_id, None)
            agent.logger.warning(
                "A resumed turn failed; ending its task. event=resumed_turn_failed "
                "task_id=%s steering_id=%s error_type=%s",
                task_id,
                steering.steering_id,
                type(exc).__name__,
            )
            await settle_failed_turn(agent, task_id, task_info, _as_provider_timeout(exc))
            return None
    except asyncio.CancelledError:
        shutdown_cancelled = True
        # Like a fresh turn (sdk.strands.turn): end the turn's tool work
        # wherever the stop landed, including while settling a failure.
        await stop_tool_calls(tool_stop, agent.logger, reason=TURN_CANCELLED_REASON)
        raise
    finally:
        end_turn(agent)
        await agent.refresh_self_agent_state()
        if not shutdown_cancelled:
            from custom_agents.lead_steering_runtime import maybe_run_post_steering_turn_check

            await maybe_run_post_steering_turn_check(agent, task_id, logger=agent.logger)


def _as_provider_timeout(error: Exception) -> Exception:
    """A resumed turn skips the turn runtime's recovery, so name a timeout the same way.

    Already-classified errors (refused actions and tool-call limit errors) keep
    their own type and message, even when recent tool inputs happen to contain
    timeout words (such as a shell command searching for "timed out").
    """

    if (
        isinstance(error, (ProviderTimeoutError, TurnActionRefused, ToolCallLimitExceeded))
        or not classify_provider_error(error).timeout
    ):
        return error
    timeout = ProviderTimeoutError()
    timeout.__cause__ = error
    return timeout


def _tool_call_limit_cancelled_call(
    limit_handler: Optional[ToolCallLimitCallbackHandler],
) -> bool:
    """Return True only when ``limit_handler`` exceeded its cap AND had a cancel callback to abort the call.

    Objective work sessions intentionally configure ``cancel_callback=None`` so a resumed
    step is allowed to finish its answer and still reach ``yield_for_missing_work_skills``
    or ``decode_result`` instead of discarding completed work.
    """

    return (
        limit_handler is not None
        and limit_handler.cancel_callback is not None
        and limit_handler.limit_error is not None
    )


async def _call_until_guidance_read(
    agent: Any, session: StrandsInterruptedTurnSession, prompt: Any, tool_stop: ToolStopHandle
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

    from custom_agents.worker_steering_hold import (
        attach_hold_registry_to_task_manager,
        wait_for_steering_hold_before_commit,
    )

    registry = attach_hold_registry_to_task_manager(agent)
    registry.mark_turn_active(session.task_id)
    limit_handler = find_tool_call_limit_handler(session.callback_handler)
    try:
        while True:
            result = await invoke_with_tool_stop(
                session.strands_agent,
                prompt,
                tool_stop=tool_stop,
                invoke_kwargs=session.invoke_kwargs,
                callback_handler=session.callback_handler,
                logger=agent.logger,
            )
            if call_paused(result):
                return result
            hold_outcome = await wait_for_steering_hold_before_commit(
                agent,
                session.task_id,
                poll_stop=tool_stop.is_requested,
            )
            if hold_outcome == "stopped" or tool_stop.is_requested():
                # C29: Treat registry 'stopped' or an active tool stop as authoritative so a
                # concurrent task.stop never lets the resumed turn commit or pause on stale work.
                raise asyncio.CancelledError(
                    f"Task {session.task_id} stopped while held for steering."
                )
            if _tool_call_limit_cancelled_call(limit_handler):
                return result
            guidance = await consume_pending_proactive_guidance_message(agent, session.task_id)
            if not guidance:
                return result
            agent.logger.info(
                "[%s] Calling the resumed turn's model again because guidance arrived before its decision was "
                "carried out. event=task_steering_resumed_turn_guidance_rerun task_id=%s",
                agent.id,
                session.task_id,
            )
            prompt = late_guidance_instruction(guidance)
    finally:
        registry.mark_turn_ended(session.task_id)


async def _run_resumed_turn(
    agent: Any,
    session: StrandsInterruptedTurnSession,
    steering: TaskSteering,
    task_info: Any,
    response_blocks: list[dict[str, Any]],
    tool_stop: ToolStopHandle,
) -> Optional[Any]:
    """Answer the SDK interrupt, then apply the turn's decision (or its work session's yield) to the task."""

    task_id = session.task_id
    decision_tool_name = getattr(session.invoke_kwargs.get("structured_output_model"), "__name__", "")
    limit_handler = find_tool_call_limit_handler(session.callback_handler)
    handover_collector = find_worker_handover_collector(session.callback_handler)
    partial_finalization_requested = bool(
        session.start_notes is not None
        and session.start_notes.partial_tool_call_limit is not None
    )

    async def _handle_limit_exceeded(limit_error: ToolCallLimitExceeded) -> Any:
        if tool_stop.is_requested():
            raise asyncio.CancelledError(
                f"Task {task_id} stopped before handling tool-call limit."
            )
        paused_or_query = await agent.turn_executor.handle_tool_call_limit_exceeded(
            msg_content=session.msg_content,
            msg_header=session.msg_header,
            msg_meta=session.msg_meta,
            active_task_id=task_id,
            limit_error=limit_error,
            strands_agent=session.strands_agent,
            decision_tool_name=decision_tool_name,
            partial_finalization_requested=partial_finalization_requested,
            handover_collector=handover_collector,
            tool_stop=tool_stop,
        )
        if session.start_notes is not None:
            await agent.turn_executor._release_start_notes(session.start_notes, task_id)
        return await _finish_resumed_turn(agent, session, steering, task_info, paused_or_query)

    try:
        result = await _call_until_guidance_read(agent, session, response_blocks, tool_stop)
    except ToolCallLimitExceeded as exc:
        return await _handle_limit_exceeded(exc)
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
    if _tool_call_limit_cancelled_call(limit_handler):
        assert limit_handler is not None and limit_handler.limit_error is not None
        return await _handle_limit_exceeded(limit_handler.limit_error)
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

    await agent.turn_executor.prepare_turn_decision(
        msg_content=session.msg_content, msg_header=session.msg_header, msg_meta=session.msg_meta,
        task_id=task_id, decision=outcome.decision, strands_agent=session.strands_agent,
        decision_tool_name=decision_tool_name,
    )

    try:
        from custom_agents import turn_action_outbox_runtime

        content = await turn_action_outbox_runtime._execute_turn_decision_outbox(
            agent,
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
    await agent.apply_task_processing_result(task_id, task_info, content)
    agent.turn_execution.interrupted_turn_sessions.pop(task_id, None)
    _mark_strands_resumable(agent, resumed=session.strands)
    await agent.task_manager.operations_runtime.run(
        partial(_record_interrupted_turn_resumed, agent.task_manager),
        task_id=task_id,
        steering_id=steering.steering_id,
    )
    return content


# Waits trusted code ends in this process (people decide in the Inbox or on
# setup pages, or the scheduler resumes a timed wait); never sent to a requester.
_LOCAL_WAIT_KINDS = frozenset(
    {
        ACCESS_REQUEST_INTERRUPT_KIND,
        CHANGE_REVIEW_INTERRUPT_KIND,
        TOOL_SETUP_RUN_KIND,
        TIMED_WAIT_KIND,
        SHARED_WORK_WAIT_KIND,
    }
)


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


def _is_change_review(record: TaskSteeringInterruptRecord) -> bool:
    return isinstance(record.reason, dict) and record.reason.get("kind") == CHANGE_REVIEW_INTERRUPT_KIND


def _is_setup_run(record: TaskSteeringInterruptRecord) -> bool:
    return isinstance(record.reason, dict) and record.reason.get("kind") == TOOL_SETUP_RUN_KIND


def _is_timed_wait(record: TaskSteeringInterruptRecord) -> bool:
    return isinstance(record.reason, dict) and record.reason.get("kind") == TIMED_WAIT_KIND


def _is_shared_work_wait(record: TaskSteeringInterruptRecord) -> bool:
    return isinstance(record.reason, dict) and record.reason.get("kind") == SHARED_WORK_WAIT_KIND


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
    """Save a local-wait pause (access request, setup run, or timed wait) and refuse upstream interrupts.

    Upstream Strands interrupts raise ``UnroutableTaskInterruptError`` before
    mutating session state, task history, or ``ProgressState.WAITING``. For a
    local wait, the paused turn bound in this context (its work record's
    ``strands``) is kept in the session, its blocker and ``WAITING`` state are
    persisted and flushed locally, and nothing is published to a requester.
    """

    work = TURN_CONTEXT_PORT.require().current_task_work()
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
    # Only local waits (access requests, tool setup runs, timed waits) pause a
    # Strands turn on protocol 1. Upstream Strands interrupts are not supported;
    # fail cleanly BEFORE mutating turn_execution.interrupted_turn_sessions,
    # INTERRUPT_REQUEST_EVENT, or ProgressState.WAITING so the task is never
    # stranded in WAITING.
    access_interrupts = [record for record in interrupt_records if _is_access_request(record)]
    change_review_interrupts = [record for record in interrupt_records if _is_change_review(record)]
    setup_runs = [record for record in interrupt_records if _is_setup_run(record)]
    timed_waits = [record for record in interrupt_records if _is_timed_wait(record)]
    shared_work_waits = [record for record in interrupt_records if _is_shared_work_wait(record)]
    upstream_interrupts = [record for record in interrupt_records if not _is_local_wait(record)]
    if upstream_interrupts:
        strands.replace_before_next_turn = True
        raise UnroutableTaskInterruptError(
            "Upstream Strands interrupt requests are not supported; "
            "use task.question or a local wait instead."
        )
    steering = TaskSteering(
        steering_type=TaskSteeringType.INTERRUPT_REQUEST,
        target_task_id=task.task_id,
        target_correlation_id=getattr(msg_meta, "msg_correlation_id", None),
        conversation_id=getattr(msg_meta, "conversation_id", None),
        target_agent_id=agent.id,
        target_named_agent_type=agent.named_agent_type,
        interrupts=interrupt_records,
        status=TaskSteeringStatus.PENDING,
        expires_at=expires_at,
    )
    agent.turn_execution.interrupted_turn_sessions[task.task_id] = StrandsInterruptedTurnSession(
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
            partial(TASK_HUMAN_BLOCKERS_PORT.require().record_human_interaction_blocker, agent.task_manager),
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
    if change_review_interrupts:
        cr_interrupt = change_review_interrupts[0]
        assert isinstance(cr_interrupt.reason, dict)
        cr_request_id = change_review_interrupt_request_id(cr_interrupt.reason)
        await agent.task_manager.operations_runtime.run(
            partial(TASK_HUMAN_BLOCKERS_PORT.require().record_human_interaction_blocker, agent.task_manager),
            task.task_id,
            {
                "kind": CHANGE_REVIEW_BLOCKER,
                CHANGE_REVIEW_REQUEST_ID_KEY: cr_request_id,
                CHANGE_REVIEW_CASE_ID_KEY: str(cr_interrupt.reason.get(CHANGE_REVIEW_CASE_ID_KEY) or ""),
                "interrupt_id": cr_interrupt.interrupt_id,
                "summary": str(cr_interrupt.reason.get("summary") or ""),
                "correlation_id": getattr(msg_meta, "msg_correlation_id", None),
                "conversation_id": getattr(msg_meta, "conversation_id", None),
            },
        )
    staged_setup_run_ids: list[str] = []
    if setup_runs:
        # Stage setup runs (blocker record and run.interrupt_id) BEFORE
        # ProgressState.WAITING is persisted, matching access requests and
        # timed waits so a crash around WAITING never leaves an unblocked task.
        from custom_agents._ports import TOOL_SETUP_RUN_PORT

        for setup_run in setup_runs:
            assert isinstance(setup_run.reason, dict)
            staged_setup_run_ids.append(
                await TOOL_SETUP_RUN_PORT.require().stage_run(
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
        from custom_agents._ports import TIMED_WAIT_RUNTIME_PORT

        deferred_by = (
            "tool_setup_run"
            if setup_runs
            else ("change_review" if change_review_interrupts else "access_request")
        )
        defer_for_other_wait = bool(setup_runs or change_review_interrupts)
        for timed_wait in timed_waits:
            assert isinstance(timed_wait.reason, dict)
            timed_wait_decisions.append(
                await TIMED_WAIT_RUNTIME_PORT.require().stage_timed_wait(
                    agent,
                    task_id=task.task_id,
                    interrupt_id=timed_wait.interrupt_id,
                    reason=timed_wait.reason,
                    msg_meta=msg_meta,
                    defer_for_other_wait=defer_for_other_wait,
                    deferred_by=deferred_by,
                )
            )
    staged_shared_work_wait_ids: list[str] = []
    if shared_work_waits:
        from custom_agents.shared_work_runtime import stage_shared_work_wait

        for sw_wait in shared_work_waits:
            assert isinstance(sw_wait.reason, dict)
            staged_shared_work_wait_ids.append(
                await stage_shared_work_wait(
                    agent,
                    task_id=task.task_id,
                    interrupt_id=sw_wait.interrupt_id,
                    reason=sw_wait.reason,
                    msg_meta=msg_meta,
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
            INTERRUPT_WAITS_ON_REQUESTER_KEY: False,
        },
    )
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.update_main_task_state,
        task.task_id,
        ProgressState.WAITING,
        datetime.now(timezone.utc).isoformat(),
    )
    # Every interrupt waits here (access request, setup run, timed wait) and no
    # requester message follows, so the send barrier may not flush the deferred
    # SQLite commits (decision 82) for hours. Flush once now so the saved pause
    # and WAITING survive a power loss.
    await COMMIT_FLUSH_PORT.require().flush_local_pause_commits(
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
    if change_review_interrupts:
        from custom_agents.change_review_runtime import resume_live_change_review_interrupt_if_decided

        await resume_live_change_review_interrupt_if_decided(agent, task.task_id)
    for run_id in staged_setup_run_ids:
        # set_up_tools paused the turn (now waiting); trusted code announces the workflow and opens its pages.
        from custom_agents._ports import TOOL_SETUP_RUN_PORT

        await TOOL_SETUP_RUN_PORT.require().start_run(agent, task_id=task.task_id, run_id=run_id)
    if timed_wait_decisions:
        from custom_agents._ports import TIMED_WAIT_RUNTIME_PORT

        for decision in timed_wait_decisions:
            await TIMED_WAIT_RUNTIME_PORT.require().finish_timed_wait(agent, decision)
    if staged_shared_work_wait_ids:
        from custom_agents.shared_work_runtime import finish_shared_work_wait

        for sw_wait_id in staged_shared_work_wait_ids:
            await finish_shared_work_wait(agent, sw_wait_id, task_id=task.task_id)
    return steering


def saved_proactive_guidance(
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
        if not entry_written_by_this_task(entry, details=details):
            continue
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
    pending, _seen = saved_proactive_guidance(
        info,
        lambda batch_id: manager.runtime_operations_coordinator.get_turn_action_batch(batch_id) is not None,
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
    consumed = agent.turn_execution.consumed_task_steering_ids.setdefault(task_id, set())
    guidance_by_key = {
        item.idempotency_key or item.steering_id: item
        for item in agent.turn_execution.pending_proactive_task_steering.get(task_id, [])
    }
    guidance_by_key.update(saved)
    guidance_by_key = {key: item for key, item in guidance_by_key.items() if key not in consumed}
    guidance = list(guidance_by_key.values())
    if not guidance:
        agent.turn_execution.consumed_turn_guidance_view_sessions.pop(task_id, None)
        return ""
    text = await _guidance_block(agent, task_id, guidance, openable)
    rendered_view_sessions = frozenset(
        item.person_steering_id
        for item in guidance
        if item.person_steering_id
        and (item.knowledge_view is not None or bool(item.referenced_conversations))
    )
    if rendered_view_sessions:
        agent.turn_execution.consumed_turn_guidance_view_sessions[task_id] = rendered_view_sessions
    else:
        agent.turn_execution.consumed_turn_guidance_view_sessions.pop(task_id, None)
    consumed.update(guidance_by_key)
    remaining = [
        item for item in agent.turn_execution.pending_proactive_task_steering.get(task_id, [])
        if (item.idempotency_key or item.steering_id) not in guidance_by_key
    ]
    if remaining:
        agent.turn_execution.pending_proactive_task_steering[task_id] = remaining
    else:
        agent.turn_execution.pending_proactive_task_steering.pop(task_id, None)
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
        # The task of the turn this tool call belongs to (runtime_context.task_work).
        work = TURN_CONTEXT_PORT.require().current_task_work()
        if work is not None and work.peer_answer_turn:
            return
        task_id = work.task_id if work is not None else None
        if not mid_turn_steering_enabled(agent):
            # C02: Even when mid-turn steering is disabled on a worker, session steering
            # (from team_services hold/decision or timeout fallback) must still be delivered.
            pending_items = (
                agent.turn_execution.pending_proactive_task_steering.get(task_id, ())
                if task_id
                else ()
            )
            has_session_steering = any(
                getattr(item, "person_steering_id", None) is not None
                or getattr(item, "guidance_source", None) in SESSION_GUIDANCE_SOURCES
                for item in pending_items
            )
            if not has_session_steering:
                return
        config = mid_turn_steering_config(agent)
        if not bool(config.get("apply_proactive_guidance_before_tools", True)):
            return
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

    waiting = len(agent.turn_execution.pending_proactive_task_steering.get(task_id, ())) if task_id else 0
    agent.logger.info(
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


async def _guidance_block(
    agent: Any, task_id: Optional[str], guidance: List[TaskSteering], openable: frozenset[str]
) -> str:
    """The guidance as the model reads it, after recording that a turn read each one.

    ``openable`` are the ids of the files the task may open by id
    (``_pending_guidance_state``).
    """

    lines = []
    task_info = agent.task_manager.get_task_info(task_id) if task_id else None
    identity_meta = getattr(task_info, "meta", None) if task_info is not None else None
    for item in guidance:
        if task_id:
            if not await record_guidance_history(agent, task_id, item, applied=True):
                raise RuntimeCustodyLost(agent.id, CustodyStore.TASK_RUNTIME)
        lines.append(
            render_fenced_message_content(
                str(item.guidance_text or ""),
                label="STEERING GUIDANCE",
            )
        )
        lines.extend(f"  {line}" for line in _guidance_file_lines(item, openable))
        lines.extend(
            f"  {line}"
            for line in render_message_background_lines(
                replied_message=item.replied_message,
                knowledge_view=item.knowledge_view,
                subject="guidance",
            )
        )
        if item.referenced_conversations:
            from custom_agents.context_engine.thread_references import (
                render_referenced_conversations_block_for_agent,
            )

            ref_result = await asyncio.to_thread(
                render_referenced_conversations_block_for_agent,
                agent,
                item.referenced_conversations,
                identity_meta=identity_meta,
                task_id=task_id,
            )
            if ref_result.text:
                lines.append(ref_result.text)
    return "\n".join(lines)


# -- a person's guidance from tasks.steer on the holder (Step 8 A3, C02; Phase 4 Step 5 A6) ----

ProtocolFilesKeeper = Callable[..., Awaitable[list[UserTaskAttachment]]]


def answers_waiting_question(agent: Any, task_info: Any) -> bool:
    """Whether a person's guidance for this task answers the question its turn paused on (C02, C13).

    True only while the task still awaits a requester's answer: never while an answer is
    already queued in ``turn_execution.pending_interrupt_responses``, while the resumed turn is running
    (``session.resuming`` or ``task_info.state in RUNNING_STATES``), or while the live
    session is paused solely on local waits (access decision, tool setup run, timed wait).
    """

    task_id = task_info.task.task_id
    if agent.turn_execution.pending_interrupt_responses.get(task_id) is not None:
        return False
    if getattr(task_info, "state", None) in RUNNING_STATES:
        return False
    session = agent.turn_execution.interrupted_turn_sessions.get(task_id)
    if session is not None:
        if getattr(session, "resuming", False):
            return False
        return any(not _is_local_wait(record) for record in session.interrupts)
    return waits_on_requester(task_info.task)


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
                agent.stores.conversation_store,
                task_info,
                list(verified),
                logger=agent.logger,
            )
        return steering.model_copy(update={"attachments": list(verified)})

    async def accepted(steering: TaskSteering, reason: str) -> None:
        agent.logger.info(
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
        from storage.protocol1_durable_types import DeliveryRefused

        _warn_files_kept_for_refused_message(agent, task_info, steering, kept_now)
        agent.logger.warning(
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
      guidance is saved in the task's history and queued for the lead's priority steering
      turn. Delegated subtasks are never blindly auto-forwarded from here (Phase 4 Step 5 A6):
      ``team_services`` holds active workers at a safe point and delivers per-subtask actions
      only after the lead calls ``decide_steering`` (or on hold timeout / ``decisions_ahead``).

    Every refusal raises ``DeliveryRefused`` so the person is told (C03).
    """

    # Imported here: the gateway's command-line runs import this module and must not load
    # the protocol 1 wire models (tests/test_gateway_message_host.py).
    from storage.protocol1_durable_types import DeliveryRefused

    task_id = task_info.task.task_id
    text = (decoded.guidance_text or "").strip()
    if not text:
        raise DeliveryRefused("task_unknown", task_id=task_id)
    channel = _task_steer_answer_channel(agent, keep_files, decoded.attachments)
    conversation_id = getattr(getattr(task_info, "meta", None), "conversation_id", None)
    seen = agent.turn_execution.processed_task_steering_ids
    _saved, saved_keys = saved_proactive_guidance(task_info)
    # Deduplicate already-taken answers before branching on answers_waiting_question /
    # mid_turn_steering_enabled so redeliveries after resume or restart do not trigger a
    # false refusal notice or re-apply the answer as proactive guidance (C13).
    if _answer_was_taken(task_info, decoded.steer_id) or (
        decoded.steer_id in seen and decoded.steer_id not in saved_keys
    ):
        return "duplicate_answer"
    if decoded.steer_id in saved_keys:
        return "duplicate_guidance"
    if answers_waiting_question(agent, task_info):
        answer = TaskSteering(
            steering_id=decoded.steer_id,
            steering_type=TaskSteeringType.INTERRUPT_RESPONSE,
            target_task_id=task_id,
            conversation_id=conversation_id,
            guidance_text=text,
            replied_message=decoded.replied_message,
            knowledge_view=getattr(decoded, "knowledge_view", None),
            referenced_conversations=list(getattr(decoded, "referenced_conversations", ()) or ()),
            idempotency_key=decoded.steer_id,
        )
        return await _take_interrupt_response(agent, task_info, answer, decoded.steer_id, channel) or "answer_refused"

    if not mid_turn_steering_enabled(agent):
        if decoded.attachments:
            _warn_files_kept_for_refused_message(
                agent,
                task_info,
                TaskSteering(
                    steering_id=decoded.steer_id,
                    steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
                    target_task_id=task_id,
                    conversation_id=conversation_id,
                    guidance_text=text,
                    idempotency_key=decoded.steer_id,
                ),
            )
        agent.logger.info(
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
        knowledge_view=getattr(decoded, "knowledge_view", None),
        referenced_conversations=list(getattr(decoded, "referenced_conversations", ()) or ()),
        status=TaskSteeringStatus.ACCEPTED,
        idempotency_key=decoded.steer_id,
        person_steering_id=getattr(decoded, "person_steering_id", None),
        guidance_source=getattr(decoded, "guidance_source", None),
    )
    accepted = await channel.keep_files(task_info, guidance)
    if accepted is None or not await record_guidance_history(agent, task_id, accepted, applied=False):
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
    agent.turn_execution.pending_proactive_task_steering.setdefault(task_id, []).append(accepted)
    PENDING_WORK_RUNTIME_PORT.require().schedule_pending_work(agent)
    return "guidance_applied"

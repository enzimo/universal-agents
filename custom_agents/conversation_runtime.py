"""
Helpers for conversation-thread persistence and prompt-context assembly.

Whose conversation it is: a new thread and each turn are recorded as owned by
the person the task verifiably works for (its signed task context, or for a
scheduled run the schedule's owner it is signed for), passed in as
``owner_person_id``. The ``canonical_user_id`` in a message's gateway context
is a claim no signature covers, so it never decides ownership. The owner
decides who may read the conversation (``access_control.ownership``,
conversation tools), which threads topic recall offers, whose stale
conversations are reviewed, and what moves out with a person who leaves the
team. Work for no person records no owner.

Who may continue a conversation: a new top-level task joins an existing
conversation only when it works for that conversation's owner, and work for
no person only an ownerless one (``access_control.ownership.
conversation_continuation``). Joining adds the task's turn to the
conversation and shows the earlier turns to its model, so a task for someone
else would read another person's history, and a turn would be filed in a
conversation whose owner never asked for it. A task that names someone else's
conversation is refused here (``ValueError``, logged as
``conversation_owner_mismatch_refused``); its admission path reports the
refusal. Trusted code keeps work from naming such a conversation in the first
place: runs for no person start their own conversation
(``start_new_conversation``), and a schedule or heartbeat item that changes
hands continues in a conversation of its new person
(``custom_agents.person_departure_runtime``,
``team_services.schedules`` refresh mode,
``custom_agents.heartbeat_store.item_conversation_for_run``).

Which files a turn keeps: the request's own files as admission kept them
(``custom_agents.conversation_attachments.admit_request_files``, passed in
whole as ``request_files``), and files sent with its guidance and answers
while it runs (``record_turn_attachments``), which the caller checked the
same way (``keep_upload_files``). The turn records exactly the files the
task itself keeps, and is marked as not knowing all of its request's files
when admission dropped any. Later turns of the conversation find them by id.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import inspect
import logging
import threading
from datetime import datetime, timezone
from functools import partial
from typing import Any, Awaitable, Callable, Coroutine, Dict, List, Mapping, Optional

from access_control.ownership import conversation_continuation
from custom_agents.conversation_attachments import AdmittedRequestFiles
from custom_agents.prompt_caching import pop_warm_compaction_prefix
from custom_agents.structural_turn_tagging import (
    INTERACTION_CLASS_HUMAN_LEAD,
    derive_turn_interaction_class,
    extract_tool_names_from_strands_messages,
    persist_structural_tags_for_turn,
)
from custom_agents.system1_client import is_personal_bundle_active, resolve_system1_target
from custom_agents.system1_post_turn_tagger import (
    PostTurnTaggingJob,
    build_bounded_redacted_excerpt,
    get_or_create_agent_post_turn_tagger,
    persist_inline_lead_turn_tags,
    pop_pending_inline_turn_tags,
    sanitize_semantic_tags,
)
from ua_kernel.conversation_delivery_states import (
    DELIVERY_STATE_NOT_APPLICABLE,
    DELIVERY_STATE_PENDING_GATEWAY,
)
from ua_kernel.ports.agent_state import ConversationSummaryGeneratorHandle
from ua_kernel.ports.conversation import MAX_SYNOPSIS_LIST_ENTRIES
from custom_agents.conversation_summary import (
    TurnSummaryRequest,
    build_turn_summary as build_turn_summary,
    stringify_task_answer,
    stringify_task_errors,
)
from custom_agents.turn_provenance import ORIGIN_UNKNOWN, resolve_turn_provenance
from custom_agents.instance_delivery_context import has_delivery_ref
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.notification_v1 import (
    CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON,
)
from custom_messages.contracts.routing_v1 import (
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RequesterType,
    TaskHistoryImportance,
    TaskHistoryType,
)
from storage.conversation_repository import is_memory_review_turn, thread_subject_preview

logger = logging.getLogger(__name__)


def start_new_conversation(meta: MessageMeta) -> MessageMeta:
    """Make the run with this meta start a conversation of its own instead of continuing one.

    For work for no person (module docstring): its schedule may name a
    person's conversation (the session it was installed with), which such a
    run must not continue. Changes ``meta`` in place and returns it.
    """

    meta.conversation_id = None
    meta.followup_to_task_id = None
    return meta


def _require_conversation_owner(
    thread: Dict[str, Any], *, person_id: Optional[str], task_id: str
) -> None:
    """Refuse a task that would continue a conversation of someone else (module docstring); ``ValueError``."""

    conversation_id = str(thread.get("conversation_id") or "")
    owner = thread.get("owner_canonical_user_id")
    decision = conversation_continuation(
        person_id=person_id, owner_id=owner, conversation_id=conversation_id
    )
    if decision.allowed:
        return
    logger.warning(
        "A task named a conversation that belongs to someone else, so it was not added to it. "
        "event=conversation_owner_mismatch_refused conversation_id=%s task_id=%s "
        "conversation_owner=%s task_person=%s",
        conversation_id,
        task_id,
        owner or "-",
        person_id or "-",
    )
    raise ValueError(
        f"Conversation {conversation_id} belongs to someone other than the person task {task_id} "
        "works for, so the task cannot continue it. Start a new conversation instead."
    )


def _checked_followup(
    conversation_store: Any,
    followup_to_task_id: str,
    *,
    conversation_id: str,
    person_id: Optional[str],
    task_id: str,
    deleted_by_cleanup: Optional[Callable[[Optional[str], str], bool]],
) -> Optional[str]:
    """The task a new turn follows up, checked to be in its conversation; ``ValueError`` otherwise.

    None when the person deleted that whole conversation
    (``custom_agents.history_cleanup``) and the gateway has not yet cleared its
    pointer to the deleted last task: the conversation then starts afresh
    instead of failing.
    """

    followup_turn = conversation_store.get_turn_by_task_id(followup_to_task_id)
    if not followup_turn:
        if deleted_by_cleanup is not None and deleted_by_cleanup(person_id, conversation_id):
            logger.info(
                "A message followed up a conversation the person deleted; it starts afresh. "
                "event=followup_after_history_cleanup conversation_id=%s task_id=%s",
                conversation_id,
                task_id,
            )
            return None
        raise ValueError(f"followup_to_task_id {followup_to_task_id} does not exist in the conversation store.")
    if followup_turn.get("conversation_id") != conversation_id:
        raise ValueError(
            f"followup_to_task_id {followup_to_task_id} does not belong to conversation {conversation_id}."
        )
    return followup_to_task_id


def build_turn_execution_history(task_manager: Any, task_id: str) -> str:
    return task_manager.summarize_task_history_markdown(
        task_id=task_id,
        max_history_entries=40,
        include_system=True,
        include_agent=True,
    ).strip()


def record_task_conversation_history(
    *,
    task_manager: Any,
    task_id: str,
    conversation_id: str,
    followup_to_task_id: Optional[str],
) -> None:
    task_info = task_manager.get_task_info(task_id)
    if not task_info:
        return
    summary = (
        f"Conversation thread {conversation_id} started for this task."
        if not followup_to_task_id
        else f"Task linked into conversation {conversation_id} as a follow-up to {followup_to_task_id}."
    )
    task_manager.append_history_entry(
        task_id,
        summary,
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        details={
            "conversation_id": conversation_id,
            "followup_to_task_id": followup_to_task_id,
        },
    )


def ensure_task_conversation_context(
    *,
    conversation_store: Any,
    team_id: Optional[str],
    owner_agent_id: str,
    owner_agent_name: str,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    owner_person_id: Optional[str],
    owner_named_agent_type: Optional[str] = None,
    deleted_by_cleanup: Optional[Callable[[Optional[str], str], bool]] = None,
    request_files: Optional[AdmittedRequestFiles] = None,
) -> MessageMeta:
    """Record a top-level task as the next turn of its conversation (a new thread when there is none).

    ``deleted_by_cleanup(person_id, conversation_id)`` says whether the
    person deleted that whole conversation
    (``custom_agents.history_cleanup.followup_conversation_deleted``); a
    follow-up to a task it deleted then starts the conversation afresh.

    ``owner_person_id`` is the person the task verifiably works for (module
    docstring); None for work for no person. Raises ``ValueError`` (logged)
    when the named conversation belongs to someone else. The turn records
    exactly the files of ``request_files`` (the admission result for
    ``task_request``) and is marked as not knowing all of its request's files
    when admission dropped any. Without it (a scheduled run, whose payload
    carries no files) the turn records none, so no caller can save records
    that were not checked.
    """

    if task_request.parent_task_id is not None or conversation_store is None:
        return msg_meta

    normalized_meta = msg_meta.model_copy(deep=True) if msg_meta else MessageMeta()
    requester_name = getattr(normalized_meta, "from_agent_name", None)
    requester_id = getattr(msg_header, "from_agent_id", None)
    subject_preview = thread_subject_preview(task_request.problem_statement)
    gateway_context = getattr(normalized_meta, "gateway_context", None)
    owner_canonical_user_id = str(owner_person_id or "").strip() or None

    thread = conversation_store.ensure_thread(
        conversation_id=normalized_meta.conversation_id,
        team_id=team_id,
        owner_canonical_user_id=owner_canonical_user_id,
        owner_agent_id=owner_agent_id,
        owner_agent_name=owner_agent_name,
        requester_name=requester_name,
        requester_id=requester_id,
        root_task_id=task_request.task_id,
        subject_preview=subject_preview,
    )
    # A new thread is this task's own; an existing one must be its person's.
    _require_conversation_owner(
        thread, person_id=owner_canonical_user_id, task_id=task_request.task_id
    )
    normalized_meta.conversation_id = thread.get("conversation_id")

    latest_link = conversation_store.get_latest_task_link(
        normalized_meta.conversation_id
    )
    followup_to_task_id = normalized_meta.followup_to_task_id
    requester_type = getattr(normalized_meta, "requester_type", None)
    delivery_mode = (
        getattr(gateway_context, "delivery_mode", None) if gateway_context else None
    )
    review_turn = is_memory_review_turn(
        owner_named_agent_type=owner_named_agent_type,
        delivery_mode=delivery_mode,
    )
    delivery_state = (
        DELIVERY_STATE_NOT_APPLICABLE
        if review_turn
        else (
            DELIVERY_STATE_PENDING_GATEWAY
            if requester_type == RequesterType.TIMER_REQUESTER
            else DELIVERY_STATE_NOT_APPLICABLE
        )
    )

    if followup_to_task_id:
        followup_to_task_id = _checked_followup(
            conversation_store,
            followup_to_task_id,
            conversation_id=str(normalized_meta.conversation_id or ""),
            person_id=owner_canonical_user_id,
            task_id=task_request.task_id,
            deleted_by_cleanup=deleted_by_cleanup,
        )
    elif (
        requester_type != RequesterType.TIMER_REQUESTER
        and latest_link
        and latest_link.get("task_id") != task_request.task_id
    ):
        # Sharing history does not make a timer run a reply someone is awaiting.
        # Explicit follow-ups above still require normal response delivery.
        followup_to_task_id = latest_link.get("task_id")

    normalized_meta.followup_to_task_id = followup_to_task_id
    conversation_store.append_turn(
        conversation_id=normalized_meta.conversation_id,
        task_id=task_request.task_id,
        followup_to_task_id=followup_to_task_id,
        owner_agent_id=owner_agent_id,
        owner_named_agent_type=owner_named_agent_type,
        requester_name=requester_name,
        requester_id=requester_id,
        correlation_id=getattr(normalized_meta, "msg_correlation_id", None),
        problem_text=task_request.problem_statement or "",
        requester_type=requester_type,
        delivery_mode=delivery_mode,
        delivery_state=delivery_state,
        gateway_context=(
            gateway_context.model_dump(mode="json")
            if isinstance(gateway_context, GatewayContext)
            else dict(gateway_context)
            if isinstance(gateway_context, dict)
            else None
        ),
        task_status=ProgressState.ACCEPTED.value,
        owner_canonical_user_id=owner_canonical_user_id,
        attachments=list(request_files.task.attachments) if request_files is not None else [],
        request_files_known=request_files is None or request_files.not_kept == 0,
    )
    return normalized_meta


def record_turn_attachments(
    conversation_store: Any,
    task_info: Any,
    attachments: List[UserTaskAttachment],
    *,
    logger: logging.Logger = logger,
) -> Optional[int]:
    """Add the files of a guidance or answer to the turn of the top-level task in ``task_info``.

    ``attachments`` are records ``keep_upload_files`` kept. Returns how many
    were new, or None when nothing was recorded: a delegated task, no store,
    no conversation, no files, or no turn row (logged). Store errors
    propagate, so the caller does not acknowledge the message and its sender
    sends it again; the merge adds each file once.
    """

    task = task_info.task
    if task.parent_task_id is not None or conversation_store is None or not attachments:
        return None
    conversation_id = str(getattr(task_info.meta, "conversation_id", "") or "").strip()
    if not conversation_id:
        return None
    ids = ",".join(attachment.attachment_id for attachment in attachments)
    added: Optional[int] = conversation_store.merge_turn_attachments(
        conversation_id=conversation_id, task_id=task.task_id, attachments=attachments
    )
    if added is None:
        logger.warning(
            "A task has no conversation turn, so the files sent while it ran stay with the task only. "
            "event=conversation_turn_missing_for_attachments conversation_id=%s task_id=%s attachment_ids=%s",
            conversation_id,
            task.task_id,
            ids,
        )
        return None
    logger.info(
        "Recorded files sent while a task ran in its conversation turn. "
        "event=conversation_turn_attachments_merged conversation_id=%s task_id=%s attachment_ids=%s added=%d",
        conversation_id,
        task.task_id,
        ids,
        added,
    )
    return added


def build_conversation_prompt_context(
    *,
    conversation_store: Any,
    conversation_compactor: Any,
    task_request: Task,
    msg_meta: MessageMeta,
) -> str:
    if (
        conversation_store is None
        or task_request.parent_task_id is not None
        or task_request.task_type != MessageMetaType.REQUEST
        or not getattr(msg_meta, "conversation_id", None)
        or conversation_compactor is None
    ):
        return ""

    return conversation_compactor.build_prompt_context(
        store=conversation_store,
        conversation_id=msg_meta.conversation_id,
        latest_request_text=task_request.problem_statement or "",
        exclude_task_id=task_request.task_id,
    )


def extract_conversation_tool_artifacts(
    *,
    conversation_store: Any,
    conversation_artifact_offloader: Any,
    strands_messages: List[Dict[str, Any]],
    task_info: Any,
    logger: logging.Logger,
    agent_id: str,
) -> List[Dict[str, Any]]:
    if (
        conversation_store is None
        or conversation_artifact_offloader is None
        or not task_info.meta
        or not getattr(task_info.meta, "conversation_id", None)
        or not strands_messages
    ):
        return []
    try:
        return conversation_artifact_offloader.extract_large_text_artifacts(
            store=conversation_store,
            conversation_id=task_info.meta.conversation_id,
            task_id=task_info.task.task_id,
            messages=list(strands_messages),
        )
    except Exception as exc:
        logger.warning(
            f"[{agent_id}] Failed to extract conversation artifacts for task {task_info.task.task_id}: {exc}"
        )
        return []


def _conversation_summary_trimmed_notification_id(conversation_id: str) -> str:
    digest = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()[:16]
    return f"{CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON}_{digest}"


def _conversation_summary_trimmed_notice_text() -> str:
    return (
        f"This conversation's rolling summary has grown past {MAX_SYNOPSIS_LIST_ENTRIES} entries, "
        "so older summary items are now being trimmed to keep context current. "
        "For ongoing topics, consider starting a new thread with /new or New Chat, "
        "or saving long-term notes to a knowledge page."
    )


def _interactive_summary_notice_route(
    *,
    parent_task_id: Optional[str],
    msg_meta: Any,
    msg_header: Any,
    agent_id: str,
) -> tuple[Optional[str], Any]:
    """Return ``(routing_key, gateway_context)`` only for interactive user-facing top-level runs."""
    if parent_task_id is not None or msg_meta is None:
        return None, None
    if getattr(msg_meta, "requester_type", None) != RequesterType.USER_REQUESTER:
        return None, None
    gateway_context = getattr(msg_meta, "gateway_context", None)
    if gateway_context is None:
        return None, None
    delivery_mode = str(getattr(gateway_context, "delivery_mode", "") or "").strip().lower()
    if delivery_mode != DELIVERY_MODE_INTERACTIVE:
        return None, None
    if not has_delivery_ref(gateway_context):
        return None, None
    routing_key = str(getattr(msg_header, "response_routing_key", "") or "").strip()
    if not routing_key or routing_key == agent_id:
        return None, None
    return routing_key, gateway_context


async def _run_conversation_store_op(
    operations_runtime: Optional[Any],
    func: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    if operations_runtime is not None and callable(getattr(operations_runtime, "run", None)):
        return await operations_runtime.run(partial(func, *args, **kwargs))
    return func(*args, **kwargs)


async def maybe_notify_conversation_summary_trimmed(
    *,
    conversation_store: Any,
    conversation_id: Optional[str],
    compaction_result: Any,
    task_id: Optional[str],
    parent_task_id: Optional[str],
    msg_meta: Any,
    msg_header: Any,
    agent_id: str,
    agent_name: Optional[str],
    publish: Optional[Callable[..., Awaitable[Any]]],
    operations_runtime: Optional[Any] = None,
    logger: logging.Logger = logger,
) -> bool:
    """Emit a one-time inline system notice when an interactive thread's summary trims past 40 entries."""
    if compaction_result is None or not getattr(compaction_result, "summary_trimmed", False):
        return False
    if getattr(compaction_result, "summary_trim_already_warned", False):
        return False
    if not conversation_id or conversation_store is None or not callable(publish):
        return False
    mark_warned = getattr(conversation_store, "mark_summary_trim_warned", None)
    if not callable(mark_warned):
        return False
    routing_key, gateway_context = _interactive_summary_notice_route(
        parent_task_id=parent_task_id,
        msg_meta=msg_meta,
        msg_header=msg_header,
        agent_id=agent_id,
    )
    if not routing_key or gateway_context is None:
        return False

    warned_at = datetime.now(timezone.utc).isoformat()
    try:
        claimed = bool(
            await _run_conversation_store_op(
                operations_runtime,
                mark_warned,
                conversation_id,
                warned_at=warned_at,
            )
        )
    except Exception as exc:
        logger.warning(
            "[%s] event=conversation_summary_trimmed_claim_failed conversation_id=%s task_id=%s error_type=%s error=%s",
            agent_id,
            conversation_id,
            task_id or "unknown",
            type(exc).__name__,
            exc,
        )
        return False
    if not claimed:
        return False

    notification_id = _conversation_summary_trimmed_notification_id(conversation_id)
    resolved_agent_name = str(agent_name or agent_id or "Assistant")
    gateway_context_copy = (
        gateway_context.model_copy(deep=True)
        if hasattr(gateway_context, "model_copy")
        else gateway_context
    )
    envelope = MessageEnvelope(
        msg_content=UserNotification(
            notification_id=notification_id,
            text=_conversation_summary_trimmed_notice_text(),
            urgency="normal",
            reason=CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON,
            source_task_id=task_id,
            source_agent_id=agent_id,
            source_agent_name=resolved_agent_name,
        ),
        msg_meta=MessageMeta(
            from_agent_name=resolved_agent_name,
            msg_correlation_id=notification_id,
            conversation_id=conversation_id,
            followup_to_task_id=task_id,
            objective_id=getattr(msg_meta, "objective_id", None),
            request_timezone=getattr(msg_meta, "request_timezone", None),
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
            gateway_context=gateway_context_copy,
        ),
        msg_header=MessageHeader(
            from_agent_id=agent_id,
            to_routing_path=routing_key,
            response_routing_key=agent_id,
            idempotency_key=notification_id,
            agent_signature="",
        ),
    )
    try:
        await publish(message=envelope, routing_key=routing_key)
    except Exception as exc:
        logger.warning(
            "[%s] event=conversation_summary_trimmed_notification_failed conversation_id=%s task_id=%s notification_id=%s error_type=%s error=%s",
            agent_id,
            conversation_id,
            task_id or "unknown",
            notification_id,
            type(exc).__name__,
            exc,
        )
        clear_warned = getattr(conversation_store, "clear_summary_trim_warned", None)
        if callable(clear_warned):
            try:
                await _run_conversation_store_op(
                    operations_runtime,
                    clear_warned,
                    conversation_id,
                    expected_warned_at=warned_at,
                )
            except Exception as rollback_exc:
                logger.warning(
                    "[%s] event=conversation_summary_trimmed_claim_rollback_failed conversation_id=%s task_id=%s notification_id=%s error_type=%s error=%s",
                    agent_id,
                    conversation_id,
                    task_id or "unknown",
                    notification_id,
                    type(rollback_exc).__name__,
                    rollback_exc,
                )
        return False

    logger.info(
        "[%s] event=conversation_summary_trimmed_notification_sent conversation_id=%s task_id=%s notification_id=%s",
        agent_id,
        conversation_id,
        task_id or "unknown",
        notification_id,
    )
    return True


_IN_FLIGHT_COMPACTIONS_LOCK = threading.Lock()
_IN_FLIGHT_COMPACTIONS: set[str] = set()


def background_compaction_scheduler_for_agent(
    agent: Any,
) -> Optional[Callable[[Coroutine[Any, Any, None]], asyncio.Task[Any]]]:
    """Return a tracked background task scheduler bound to ``agent.turn_execution.background_compaction_tasks``."""
    turn_execution = getattr(agent, "turn_execution", None)
    tasks = getattr(turn_execution, "background_compaction_tasks", None)
    if not isinstance(tasks, set):
        return None

    def _schedule(coro: Coroutine[Any, Any, None]) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return task

    return _schedule


async def cancel_agent_background_compactions(agent: Any) -> None:
    """Cancel and await any tracked post-turn compaction tasks on agent shutdown."""
    turn_execution = getattr(agent, "turn_execution", None)
    tasks = getattr(turn_execution, "background_compaction_tasks", None)
    if not isinstance(tasks, set) or not tasks:
        return
    snapshot = list(tasks)
    for task in snapshot:
        if not task.done():
            task.cancel()
    await asyncio.gather(*snapshot, return_exceptions=True)
    tasks.clear()


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


async def finalize_conversation_turn(
    *,
    conversation_store: Any,
    conversation_compactor: Any,
    conversation_artifact_offloader: Any,
    strands_messages: List[Dict[str, Any]],
    task_manager: Any,
    task_info: Any,
    task_status: str,
    logger: logging.Logger,
    agent_id: str,
    team_id: Optional[str],
    named_agent_type: Optional[str],
    agent: Any,
    summary_generator: Optional[ConversationSummaryGeneratorHandle] = None,
    publish: Optional[Callable[..., Awaitable[Any]]] = None,
    agent_name: Optional[str] = None,
    schedule_background: Optional[Callable[[Coroutine[Any, Any, None]], Any]] = None,
) -> None:
    """Persist detached turn data in Stage 1, then run single-flight off-lane compaction in Stage 2.

    When ``schedule_background`` is supplied, Stage 2 is scheduled on the caller's
    tracked background task registry so finished answers publish without waiting
    for post-turn compaction. When omitted, Stage 2 runs inline off the task lane.
    """
    task_id = getattr(getattr(task_info, "task", None), "task_id", None)
    warm_prefix = pop_warm_compaction_prefix(task_id)
    inline_turn_tags = pop_pending_inline_turn_tags(agent, task_id) if agent is not None else []
    is_team_lead = bool(getattr(agent, "is_team_lead", False)) if agent is not None else None

    operation = partial(
        _finalize_conversation_turn_storage,
        conversation_store=conversation_store,
        conversation_artifact_offloader=conversation_artifact_offloader,
        task_manager=task_manager,
        logger=logger,
        agent_id=agent_id,
        team_id=team_id,
        named_agent_type=named_agent_type,
        summary_generator=summary_generator,
        is_team_lead=is_team_lead,
    )
    stage1_meta = await task_manager.operations_runtime.run(
        operation,
        strands_messages=strands_messages,
        task_info=task_info,
        task_status=task_status,
    )
    if not stage1_meta:
        return

    # Schedule off-path System 1 post-turn semantic tagging (0ms added latency) or persist
    # stripped lead_inline turn_tags fallback when System 1 is inactive/personal-model-isolated.
    if (
        stage1_meta.get("allow_semantic_tagging")
        and stage1_meta.get("turn_index") is not None
        and stage1_meta.get("owner_person_id")
    ):
        await _schedule_or_persist_semantic_turn_tags(
            agent=agent,
            conversation_store=conversation_store,
            task_manager=task_manager,
            task_info=task_info,
            stage1_meta=stage1_meta,
            inline_turn_tags=inline_turn_tags,
            team_id=team_id,
            agent_id=agent_id,
            logger=logger,
        )

    if not stage1_meta.get("should_compact") or conversation_compactor is None:
        return

    conversation_id = str(stage1_meta["conversation_id"])
    # Complete all setup before reserving the single-flight marker so any setup
    # error cannot leave a stale entry in _IN_FLIGHT_COMPACTIONS.
    if warm_prefix is not None:
        warm_prefix["assistant_reply_text"] = str(stage1_meta.get("final_answer_text") or "")

    meta_snapshot = deepcopy(getattr(task_info, "meta", None))
    header_snapshot = deepcopy(getattr(task_info, "header", None))
    parent_task_id = getattr(getattr(task_info, "task", None), "parent_task_id", None)
    raw_timeout = getattr(
        getattr(conversation_compactor, "config", None),
        "compaction_timeout_seconds",
        45.0,
    )
    timeout_seconds = max(0.05, float(raw_timeout or 45.0))
    compact_fn = conversation_compactor.compact_if_needed
    accepts_warm = _supports_kwarg(compact_fn, "warm_prefix")
    accepts_timeout = _supports_kwarg(compact_fn, "timeout_seconds")

    async def _run_stage2_compaction() -> None:
        with _IN_FLIGHT_COMPACTIONS_LOCK:
            if conversation_id in _IN_FLIGHT_COMPACTIONS:
                logger.info(
                    "[%s] Skipping post-turn compaction because one is already in flight for this conversation. "
                    "event=conversation_compaction_skipped_in_flight conversation_id=%s task_id=%s",
                    agent_id,
                    conversation_id,
                    task_id or "unknown",
                )
                return
            _IN_FLIGHT_COMPACTIONS.add(conversation_id)

        worker_state = {"entered": False, "abandoned": False}

        def _run_off_lane_compaction() -> Any:
            with _IN_FLIGHT_COMPACTIONS_LOCK:
                if worker_state["abandoned"]:
                    return None
                worker_state["entered"] = True
            try:
                from custom_agents.person_model_runtime import summaries_with_person_model

                with summaries_with_person_model(meta_snapshot):
                    kwargs: Dict[str, Any] = {
                        "store": conversation_store,
                        "conversation_id": conversation_id,
                        "latest_request_text": "",
                    }
                    if warm_prefix is not None and accepts_warm:
                        kwargs["warm_prefix"] = warm_prefix
                    if accepts_timeout:
                        kwargs["timeout_seconds"] = timeout_seconds
                    return compact_fn(**kwargs)
            finally:
                with _IN_FLIGHT_COMPACTIONS_LOCK:
                    _IN_FLIGHT_COMPACTIONS.discard(conversation_id)

        # Allow a generous outer safety buffer when the compactor enforces a shared deadline
        # internally so async cancellation + heuristic fallback always finish cleanly.
        outer_timeout = timeout_seconds + 5.0 if accepts_timeout else timeout_seconds
        compaction_result = None
        try:
            compaction_result = await asyncio.wait_for(
                asyncio.to_thread(_run_off_lane_compaction),
                timeout=outer_timeout,
            )
        except asyncio.CancelledError:
            logger.info(
                "[%s] Post-turn conversation compaction cancelled; turn completion is already persisted. "
                "event=conversation_compaction_cancelled conversation_id=%s task_id=%s",
                agent_id,
                conversation_id,
                task_id or "unknown",
            )
            raise
        except asyncio.TimeoutError:
            logger.warning(
                "[%s] Post-turn conversation compaction timed out after %.2fs; "
                "turn completion is already persisted. "
                "event=conversation_compaction_timeout conversation_id=%s task_id=%s timeout_seconds=%.2f",
                agent_id,
                timeout_seconds,
                conversation_id,
                task_id or "unknown",
                timeout_seconds,
            )
            return
        except Exception as exc:
            logger.warning(
                "[%s] Post-turn conversation compaction failed; turn completion is already persisted. "
                "event=conversation_compaction_failed conversation_id=%s task_id=%s error_type=%s error=%s",
                agent_id,
                conversation_id,
                task_id or "unknown",
                type(exc).__name__,
                exc,
            )
            return
        finally:
            # If setup/to_thread failed or this coroutine was cancelled before the
            # worker thread entered its try/finally block, release the marker here
            # and mark the queued worker abandoned so it exits immediately if started.
            with _IN_FLIGHT_COMPACTIONS_LOCK:
                if not worker_state["entered"]:
                    worker_state["abandoned"] = True
                    _IN_FLIGHT_COMPACTIONS.discard(conversation_id)

        if compaction_result is not None and getattr(compaction_result, "summary_trimmed", False):
            await maybe_notify_conversation_summary_trimmed(
                conversation_store=conversation_store,
                conversation_id=conversation_id,
                compaction_result=compaction_result,
                task_id=task_id,
                parent_task_id=parent_task_id,
                msg_meta=meta_snapshot,
                msg_header=header_snapshot,
                agent_id=agent_id,
                agent_name=agent_name or named_agent_type,
                publish=publish,
                operations_runtime=getattr(task_manager, "operations_runtime", None),
                logger=logger,
            )

    if schedule_background is not None:
        with _IN_FLIGHT_COMPACTIONS_LOCK:
            if conversation_id in _IN_FLIGHT_COMPACTIONS:
                logger.info(
                    "[%s] Skipping post-turn compaction because one is already in flight for this conversation. "
                    "event=conversation_compaction_skipped_in_flight conversation_id=%s task_id=%s",
                    agent_id,
                    conversation_id,
                    task_id or "unknown",
                )
                return
        coro = _run_stage2_compaction()
        try:
            schedule_background(coro)
        except Exception as exc:
            coro.close()
            logger.warning(
                "[%s] Failed to schedule background post-turn compaction; turn completion is already persisted. "
                "event=conversation_compaction_schedule_failed conversation_id=%s task_id=%s error_type=%s error=%s",
                agent_id,
                conversation_id,
                task_id or "unknown",
                type(exc).__name__,
                exc,
            )
        return

    await _run_stage2_compaction()


async def _schedule_or_persist_semantic_turn_tags(
    *,
    agent: Any,
    conversation_store: Any,
    task_manager: Any,
    task_info: Any,
    stage1_meta: Mapping[str, Any],
    inline_turn_tags: list[str],
    team_id: Optional[str],
    agent_id: str,
    logger: logging.Logger,
) -> None:
    """Enqueue async System 1 post-turn tagging (0ms latency) or persist lead_inline fallback."""

    from custom_agents.person_model_runtime import broker_key_context_from_meta

    conversation_id = str(stage1_meta["conversation_id"])
    turn_index = int(stage1_meta["turn_index"])
    owner_person_id = str(stage1_meta["owner_person_id"])
    from_tainted_turn = bool(stage1_meta.get("from_tainted_turn", False))
    sanitized_inline_tags = sanitize_semantic_tags(inline_turn_tags)

    personal_bundle_active = is_personal_bundle_active(agent) if agent is not None else False

    key_context = broker_key_context_from_meta(
        getattr(task_info, "meta", None),
        person_id=owner_person_id,
        agent=agent,
    )
    target = resolve_system1_target(agent) if agent is not None else None
    tagger = get_or_create_agent_post_turn_tagger(agent) if agent is not None else None
    expected_task_id = str(getattr(getattr(task_info, "task", None), "task_id", "") or "").strip() or None

    if (
        target is not None
        and tagger is not None
        and not personal_bundle_active
        and key_context is not None
    ):
        job = PostTurnTaggingJob(
            conversation_id=conversation_id,
            turn_index=turn_index,
            team_id=team_id,
            agent_id=agent_id,
            owner_person_id=owner_person_id,
            key_context=key_context,
            user_message_excerpt=str(stage1_meta.get("user_message_excerpt") or ""),
            assistant_answer_summary=str(stage1_meta.get("assistant_response_summary") or ""),
            tool_names=tuple(stage1_meta.get("tool_names") or ()),
            recent_person_tags=tuple(stage1_meta.get("recent_person_tags") or ()),
            from_tainted_turn=from_tainted_turn,
            timeout_ms=target.post_turn_timeout_ms,
            inline_turn_tags=tuple(sanitized_inline_tags),
            expected_task_id=expected_task_id,
        )
        enqueued = tagger.enqueue(
            agent=agent,
            conversation_store=conversation_store,
            job=job,
            operations_runtime=getattr(task_manager, "operations_runtime", None),
        )
        if enqueued is not None:
            return

    if sanitized_inline_tags:
        try:
            await task_manager.operations_runtime.run(
                partial(
                    persist_inline_lead_turn_tags,
                    conversation_store=conversation_store,
                    conversation_id=conversation_id,
                    turn_index=turn_index,
                    owner_person_id=owner_person_id,
                    raw_tags=sanitized_inline_tags,
                    team_id=team_id,
                    agent_id=agent_id,
                    from_tainted_turn=from_tainted_turn,
                    expected_task_id=expected_task_id,
                )
            )
        except Exception as exc:  # noqa: BLE001 - inline fallback tagging must never fail a turn
            logger.warning(
                "Failed to persist stripped lead_inline turn tags; turn completion is already persisted. "
                "event=lead_inline_turn_tags_failed conversation_id=%s turn_index=%s error_type=%s",
                conversation_id,
                turn_index,
                type(exc).__name__,
            )


def _finalize_conversation_turn_storage(
    *,
    conversation_store: Any,
    conversation_artifact_offloader: Any,
    strands_messages: List[Dict[str, Any]],
    task_manager: Any,
    task_info: Any,
    task_status: str,
    logger: logging.Logger,
    agent_id: str,
    team_id: Optional[str],
    named_agent_type: Optional[str],
    summary_generator: Optional[ConversationSummaryGeneratorHandle] = None,
    is_team_lead: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    if (
        conversation_store is None
        or not task_info.meta
        or not getattr(task_info.meta, "conversation_id", None)
        or task_info.task.parent_task_id is not None
    ):
        return None

    is_terminal_status = task_status in {
        ProgressState.COMPLETED.value,
        ProgressState.FAILED.value,
        ProgressState.CANCELLED.value,
    }
    interrupted = task_status in {ProgressState.FAILED.value, ProgressState.CANCELLED.value}
    try:
        from storage.task_runtime_state import partial_task_note

        final_answer_text = stringify_task_answer(task_info.task.answer)
        partial_note = (
            partial_task_note(task_manager, task_info.task)
            if task_status == ProgressState.COMPLETED.value
            else None
        )
        if partial_note:
            final_answer_text = f"{final_answer_text}\n\n{partial_note}".strip() if final_answer_text else partial_note
        elif task_info.task.errors:
            error_text = stringify_task_errors(task_info.task.errors)
            if error_text:
                final_answer_text = (
                    f"{final_answer_text}\n\nErrors:\n{error_text}".strip()
                    if final_answer_text
                    else f"Errors:\n{error_text}"
                )
        artifact_manifest = extract_conversation_tool_artifacts(
            conversation_store=conversation_store,
            conversation_artifact_offloader=conversation_artifact_offloader,
            strands_messages=strands_messages,
            task_info=task_info,
            logger=logger,
            agent_id=agent_id,
        )
        # Stop and failure cleanup must finish even when the model service is down.
        # Use deterministic summaries here and defer optional compaction to a normal turn.
        generator = None if interrupted else summary_generator
        if generator is None:
            from custom_agents.conversation_summary import (
                HeuristicConversationSummaryGenerator,
            )

            generator = HeuristicConversationSummaryGenerator()
        from custom_agents.person_model_runtime import summaries_with_person_model

        # LLM summaries of a person's conversation use their own model when they have one.
        with summaries_with_person_model(task_info.meta):
            summary_result = generator.summarize_turn(
                TurnSummaryRequest(
                    task=task_info.task,
                    final_answer_text=final_answer_text,
                    artifact_manifest=artifact_manifest,
                )
            )
        turn_summary = (
            summary_result.legacy_turn_summary_text or summary_result.context_summary_text
        )
        execution_history_text = build_turn_execution_history(
            task_manager, task_info.task.task_id
        )
        review_turn = is_memory_review_turn(
            owner_named_agent_type=named_agent_type,
            delivery_mode=getattr(getattr(task_info.meta, "gateway_context", None), "delivery_mode", None),
        )
        provenance = resolve_turn_provenance(
            conversation_store=conversation_store,
            task_manager=task_manager,
            task_info=task_info,
            strands_messages=strands_messages,
            named_agent_type=named_agent_type,
            is_review_turn=review_turn,
        )
        completion_kwargs: Dict[str, Any] = {
            "task_id": task_info.task.task_id,
            "task_status": task_status,
            "final_answer_text": final_answer_text,
            "execution_history_text": execution_history_text,
            "turn_summary_text": turn_summary,
            "user_request_summary": summary_result.user_request_summary,
            "assistant_response_summary": summary_result.assistant_response_summary,
            "context_summary_text": summary_result.context_summary_text,
            "artifact_summary": summary_result.artifact_summary,
            "summary_generator": summary_result.summary_generator,
            "clarification_summary_text": None,
            "tool_artifact_manifest": artifact_manifest,
        }
        if _supports_kwarg(conversation_store.update_turn_completion, "origin_class"):
            completion_kwargs["origin_class"] = provenance.origin_class
            completion_kwargs["external_content_tainted"] = provenance.external_content_tainted
            completion_kwargs["taint_sources"] = provenance.taint_sources
        conversation_store.update_turn_completion(**completion_kwargs)

        # Fail closed for tag taint: turns with unknown provenance (for example a transient
        # taint-read failure or an empty transcript) are treated as tainted for all tag writes.
        effective_tag_tainted = bool(provenance.external_content_tainted) or (
            provenance.origin_class == ORIGIN_UNKNOWN
        )

        # Deterministic zero-LLM structural turn tagging scoped by interaction_class.
        # Everything after update_turn_completion is non-critical and wrapped so a transient
        # DB error never aborts answer delivery or fails a completed task.
        turn_index_value: Optional[int] = None
        owner_person_id = str(getattr(task_info, "owner_person_id", None) or "").strip()
        recent_person_tags: list[str] = []
        tool_names: list[str] = []
        interaction_class = "system_automation"
        try:
            tool_names = extract_tool_names_from_strands_messages(strands_messages)
            interaction_class = derive_turn_interaction_class(
                is_team_lead=is_team_lead,
                named_agent_type=named_agent_type,
                task_info=task_info,
                is_review_turn=review_turn,
            )
            turn_getter = getattr(conversation_store, "get_turn_by_task_id", None)
            turn_row = turn_getter(task_info.task.task_id) if callable(turn_getter) else None
            if isinstance(turn_row, Mapping):
                raw_turn_index = turn_row.get("turn_index")
                if raw_turn_index is not None:
                    turn_index_value = int(raw_turn_index)
                if not owner_person_id:
                    owner_person_id = str(turn_row.get("owner_canonical_user_id") or "").strip()
            if (
                turn_index_value is not None
                and interaction_class == INTERACTION_CLASS_HUMAN_LEAD
                and owner_person_id
                and not review_turn
            ):
                work_ledger_labels: list[Any] = []
                runtime_state_store = getattr(task_manager, "runtime_state_store", None)
                list_labels_fn = getattr(runtime_state_store, "list_work_ledger_labels", None)
                if callable(list_labels_fn) and team_id and agent_id:
                    try:
                        work_ledger_labels = list(
                            list_labels_fn(
                                team_id=team_id,
                                owner_agent_id=agent_id,
                                task_id=task_info.task.task_id,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001 - WorkLedger lookup is best-effort
                        logger.debug(
                            "Failed to read WorkLedger labels for structural turn tagging: %s",
                            exc,
                        )
                try:
                    persist_structural_tags_for_turn(
                        conversation_store=conversation_store,
                        conversation_id=str(task_info.meta.conversation_id),
                        turn_index=turn_index_value,
                        expected_owner_canonical_user_id=owner_person_id,
                        interaction_class=interaction_class,
                        team_id=team_id,
                        agent_id=agent_id,
                        from_tainted_turn=effective_tag_tainted,
                        task_info=task_info,
                        strands_messages=strands_messages,
                        work_ledger_labels=work_ledger_labels,
                        expected_task_id=task_info.task.task_id,
                    )
                except Exception as exc:  # noqa: BLE001 - structural tagging must never fail turn finalization
                    logger.warning(
                        "[%s] Structural turn tagging failed for task %s: %s",
                        agent_id,
                        task_info.task.task_id,
                        exc,
                    )
                recent_fn = getattr(conversation_store, "list_recent_person_turn_tags", None)
                if callable(recent_fn) and not interrupted:
                    try:
                        recent_rows = recent_fn(
                            team_id=team_id,
                            canonical_user_id=owner_person_id,
                            limit=16,
                            include_tainted=False,
                        )
                        recent_person_tags = [
                            str(row["tag"])
                            for row in recent_rows
                            if isinstance(row, Mapping) and row.get("tag")
                        ]
                    except Exception as exc:  # noqa: BLE001 - recent-tag lookup is best-effort
                        logger.debug(
                            "Failed to read recent person turn tags for post-turn snapshot: %s",
                            exc,
                        )
        except Exception as exc:  # noqa: BLE001 - post-completion tagging must never abort answer delivery
            logger.warning(
                "[%s] Post-completion turn tagging setup failed for task %s; continuing delivery. "
                "event=post_completion_turn_tagging_failed error=%s",
                agent_id,
                task_info.task.task_id,
                exc,
            )
    finally:
        if is_terminal_status:
            delete_briefs = getattr(conversation_store, "delete_working_briefs_for_task", None)
            if callable(delete_briefs):
                try:
                    delete_briefs(task_info.task.task_id)
                except Exception as exc:
                    logger.warning(
                        "[%s] Failed to clean up working brief for terminal task %s. "
                        "event=working_brief_cleanup_failed error=%s",
                        agent_id,
                        task_info.task.task_id,
                        exc,
                    )
    user_excerpt = build_bounded_redacted_excerpt(
        getattr(task_info.task, "problem_statement", None)
        or summary_result.user_request_summary
        or "",
        max_chars=900,
    )
    assistant_excerpt = build_bounded_redacted_excerpt(
        summary_result.assistant_response_summary or final_answer_text or "",
        max_chars=900,
    )
    return {
        "should_compact": bool(not interrupted and not review_turn),
        "conversation_id": task_info.meta.conversation_id,
        "final_answer_text": final_answer_text,
        "turn_index": turn_index_value,
        "owner_person_id": owner_person_id,
        "external_content_tainted": bool(provenance.external_content_tainted),
        "from_tainted_turn": effective_tag_tainted,
        "allow_semantic_tagging": bool(
            not interrupted
            and not review_turn
            and interaction_class == INTERACTION_CLASS_HUMAN_LEAD
            and bool(owner_person_id)
        ),
        "user_message_excerpt": user_excerpt,
        "assistant_response_summary": assistant_excerpt,
        "tool_names": tool_names,
        "recent_person_tags": recent_person_tags,
    }


def _finalize_conversation_turn(
    *,
    conversation_store: Any,
    conversation_compactor: Any,
    conversation_artifact_offloader: Any,
    strands_messages: List[Dict[str, Any]],
    task_manager: Any,
    task_info: Any,
    task_status: str,
    logger: logging.Logger,
    agent_id: str,
    team_id: Optional[str],
    named_agent_type: Optional[str],
    summary_generator: Optional[ConversationSummaryGeneratorHandle] = None,
) -> Any:
    """Synchronous two-stage turn finalization helper used in unit tests."""
    stage1 = _finalize_conversation_turn_storage(
        conversation_store=conversation_store,
        conversation_artifact_offloader=conversation_artifact_offloader,
        strands_messages=strands_messages,
        task_manager=task_manager,
        task_info=task_info,
        task_status=task_status,
        logger=logger,
        agent_id=agent_id,
        team_id=team_id,
        named_agent_type=named_agent_type,
        summary_generator=summary_generator,
    )
    if not stage1 or not stage1.get("should_compact") or conversation_compactor is None:
        return None
    from custom_agents.person_model_runtime import summaries_with_person_model

    with summaries_with_person_model(task_info.meta):
        return conversation_compactor.compact_if_needed(
            store=conversation_store,
            conversation_id=stage1["conversation_id"],
            latest_request_text="",
        )

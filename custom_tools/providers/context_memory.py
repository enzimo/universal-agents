"""Context memory support for the trusted Strands tool surface."""

import json
import logging
from typing import Any, Dict, Optional

from strands import tool

from access_control.ownership import PRIVATE_UPDATE
from custom_agents.after_action_report_knowledge import LessonRefused, save_review_lesson
from access_control.call_arg_rules.knowledge_aar import KnowledgeLesson, lesson_problem
from custom_agents.conversation_attachments import INVENTORY_LIMIT
from custom_agents.context_engine.topic_state import (
    coerce_topic_checkpoint,
    merge_topic_states_heuristic,
    render_topic_checkpoint_markdown,
)
from custom_agents.conversation_compaction.synopsis import build_manual_epoch_summary_json
from custom_agents.conversation_compaction.watermark_policy import contiguous_completed_prefix
from custom_agents.dream_recall_tools import (
    enrich_search_past_threads_with_dream_topics,
    recall_topic_history_for_agent,
)
from custom_agents.saved_output_retention import SavedOutputRetention, with_deleted_outputs_marked
from custom_agents.turn_provenance import neutralize_fence_tags, peek_unpersisted_taint
from custom_agents.verified_sender import sanitize_single_line_metadata
from ua_kernel.redaction import redact_text
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.enums import AfterActionReportReviewStatus
from access_control.call_arg_rules.knowledge_aar import (
    lookup_pending_aar_review_for_lesson,
    parse_after_action_report_review_status,
)
from ua_kernel.provider_contract import ToolProvider
from custom_tools.providers._runtime import (
    _new_conversation_id,
)
from custom_tools.providers._user_scope import (
    _conversation_owner_denial,
    _current_private_history_owner,
    _private_user_scope,
)
from custom_tools.runtime_context import (
    current_task_work,
    bound_task_id,
    get_agent_ref,
)
from custom_tools.tool_results import failed
from id_generation import (
    new_id,
)
from storage.conversation_repository import (
    ContextEpochConflictError,
    is_memory_review_turn,
)

logger = logging.getLogger(__name__)


@tool
def list_archived_tasks(limit: int = 10, status: str = "") -> str:
    """
    List recently archived tasks from the task-history database.

    Use this when you need prior task IDs or summaries but no task is currently
    in progress. After finding a relevant ID, call `get_task_history_window`
    with that explicit task_id to inspect detailed history.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})

    current_owner, denial = _private_user_scope(
        agent, resource_name="Archived task history"
    )
    if denial is not None:
        return json.dumps(denial)

    archived_tasks = agent.task_manager.operations_runtime.run_sync(
        agent.task_manager.list_archived_tasks,
        limit=limit,
        status=status or None,
        owner_canonical_user_id=current_owner,
    )
    return json.dumps(
        {
            "db_path": agent.task_manager.db_path,
            "returned": len(archived_tasks),
            "tasks": archived_tasks,
        },
        default=str,
    )


@tool
def list_conversations(limit: int = 10) -> str:
    """
    List recently active conversation threads known to this agent.

    Use this when you need durable multi-turn conversation identifiers rather
    than individual archived task ids.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if not agent.stores.conversation_store:
        return json.dumps({"error": "ConversationStore not initialized"})

    current_owner = _current_private_history_owner(agent)
    if not current_owner:
        return json.dumps(
            {
                "error": "conversation_history_requires_registered_user",
                "message": "Private conversation history is available only for registered users.",
            }
        )
    conversations = agent.stores.conversation_store.list_conversations(
        limit=limit,
        owner_canonical_user_id=current_owner,
    )
    return json.dumps(
        {
            "db_path": agent.task_manager.db_path,
            "returned": len(conversations),
            "conversations": conversations,
        },
        default=str,
    )


@tool
def get_conversation_summary(conversation_id: str) -> str:
    """
    Retrieve the stored synopsis and metadata for one conversation thread.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if not agent.stores.conversation_store:
        return json.dumps({"error": "ConversationStore not initialized"})
    denial = _conversation_owner_denial(agent, conversation_id=conversation_id)
    if denial is not None:
        return json.dumps(denial)

    return json.dumps(
        agent.stores.conversation_store.get_conversation_summary(conversation_id),
        default=str,
    )


@tool
def get_conversation_turns(
    conversation_id: str,
    start_turn: int = 1,
    limit: int = 10,
    created_after: str = "",
    created_before: str = "",
) -> str:
    """
    Retrieve a chronological slice of turns from one conversation thread.

    `created_after` is an inclusive lower bound. `created_before` is an
    exclusive upper bound. Both accept ISO-8601 timestamps or `YYYY-MM-DD`
    dates interpreted in UTC.

    Each turn lists its files in `attachments` (id, name, type and size). An
    id opens with inspect_user_attachment only for a file of this task's own
    conversation (a task delegated to you opens only the files its delegation
    gave it); a file seen in another conversation must be sent again here.
    `attachments_recorded` is false on turns that do not record all of their
    request's files (saved before files were recorded, or some were not
    accepted): their `attachments` lists only the recorded ones (kept request
    files, files sent later), so ask the person to send again a file from
    such a request that is not listed.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if not agent.stores.conversation_store:
        return json.dumps({"error": "ConversationStore not initialized"})
    denial = _conversation_owner_denial(agent, conversation_id=conversation_id)
    if denial is not None:
        return json.dumps(denial)
    try:
        turns = agent.stores.conversation_store.get_conversation_turns(
            conversation_id=conversation_id,
            start_turn=start_turn,
            limit=limit,
            created_after=created_after or None,
            created_before=created_before or None,
            include_memory_review_turns=False,
        )
        turns = [turn for turn in turns if not is_memory_review_turn(turn)]
        _overlay_running_turn_taint(
            agent.stores.conversation_store,
            turns,
            conversation_id=conversation_id,
        )
        return json.dumps(
            {
                "conversation_id": conversation_id,
                "start_turn": start_turn,
                "limit": limit,
                "created_after": created_after or None,
                "created_before": created_before or None,
                "returned": len(turns),
                "turns": turns,
            },
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


_TERMINAL_TURN_STATUSES_TOOL = frozenset({"completed", "failed", "cancelled"})


def _overlay_running_turn_taint(
    store: Any,
    turns: list[dict[str, Any]],
    *,
    conversation_id: str,
) -> None:
    """Propagate live durable or latched taint onto non-terminal turns returned by get_conversation_turns.

    Fails closed when the provenance lookup raises: logs a structured warning with
    conversation and task ids and marks the affected non-terminal turns tainted.
    """
    running_set = {
        str(turn.get("task_id") or "").strip()
        for turn in turns
        if str(turn.get("task_status") or "").strip().lower() not in _TERMINAL_TURN_STATUSES_TOOL
    }
    running_set.discard("")
    if not running_set:
        return
    running_ids = sorted(running_set)
    lookup_failed = False
    durable_map: dict[str, Any] = {}
    try:
        durable_map = dict(store.get_tasks_provenance_taint(running_ids) or {})
    except Exception as exc:  # noqa: BLE001 - fail closed on any storage failure while logging context
        lookup_failed = True
        logger.warning(
            "Failed to read durable provenance taint for running turns; marking affected turns tainted. "
            "event=conversation_turns_provenance_lookup_failed conversation_id=%s task_ids=%s error=%s",
            conversation_id,
            running_ids,
            exc,
        )
    for turn in turns:
        tid = str(turn.get("task_id") or "").strip()
        if tid not in running_set:
            continue
        durable_row = durable_map.get(tid) or {}
        latched = peek_unpersisted_taint([tid])
        if not lookup_failed and not bool(durable_row.get("external_content_tainted")) and not latched:
            continue
        turn["external_content_tainted"] = True
        extra_sources = ("provenance_lookup_failed",) if lookup_failed else ()
        merged = {
            str(s)
            for s in (
                *(turn.get("taint_sources") or ()),
                *(durable_row.get("taint_sources") or ()),
                *latched,
                *extra_sources,
            )
            if str(s or "").strip()
        }
        turn["taint_sources"] = sorted(merged)[:32]


def _sanitize_search_synopsis(text: Any, *, max_chars: int = 240) -> str:
    redacted = redact_text(str(text or ""))
    neutralized = neutralize_fence_tags(redacted)
    lines = [
        sanitize_single_line_metadata(line, fallback="", max_chars=max_chars)
        for line in neutralized.splitlines()
        if line.strip()
    ]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    joined = "\n".join(lines[:2])
    if len(joined) <= max_chars:
        return joined
    return joined[: max(0, max_chars - 1)].rstrip() + "…"


def _format_past_thread_card(item: dict[str, Any]) -> tuple[dict[str, Any], Optional[str]]:
    cid = str(item.get("conversation_id") or "").strip()
    active_task_ids = list(item.get("active_turn_task_ids") or ())
    is_tainted = bool(item.get("external_content_tainted")) or bool(
        active_task_ids and peek_unpersisted_taint(active_task_ids)
    )
    safe_title = sanitize_single_line_metadata(
        neutralize_fence_tags(redact_text(str(item.get("title") or ""))),
        fallback="(untitled conversation)",
        max_chars=160,
    )
    safe_tags = [
        clean
        for tag in (item.get("matched_tags") or ())
        if (
            clean := sanitize_single_line_metadata(
                neutralize_fence_tags(redact_text(str(tag))),
                fallback="",
                max_chars=64,
            )
        )
    ][:8]
    card = {
        "conversation_id": cid,
        "title": safe_title,
        "date_range": sanitize_single_line_metadata(str(item.get("date_range") or ""), fallback="", max_chars=40),
        "status": sanitize_single_line_metadata(str(item.get("status") or ""), fallback="", max_chars=40),
        "matched_tags": safe_tags,
        "synopsis": _sanitize_search_synopsis(item.get("synopsis") or ""),
        "artifact_count": int(item.get("artifact_count") or 0),
        "external_content_tainted": is_tainted,
    }
    return card, (cid if is_tainted and cid else None)


@tool
def search_past_threads(
    query: str = "",
    tags: Optional[list[str]] = None,
    date_from: str = "",
    date_to: str = "",
    include_archived: bool = True,
    limit: int = 8,
) -> str:
    """Search the verified person's past conversation threads by text, tags, or date range.

    Searches thread titles, thread and turn topic tags, and epoch synopses/summaries
    strictly within the verified person's own threads. The ``tags`` filter accepts both
    free-form topic slugs and deterministic structural tags such as
    ``repo:<owner/repo>``, ``pr:<number>``, ``issue:<number>``, ``obj:<id>``,
    ``sched:<id>``, and ``kb:<slug>``. Returns compact metadata cards so you can
    choose which conversation_id to inspect further with ``get_conversation_turns``
    or ``inspect_with_subagent``.

    Note: ``include_archived=False`` is accepted for forward compatibility, but archive
    status is not yet filtered on the agent side; when ``include_archived=False`` is
    passed, the result includes ``archive_filter_applied: false`` and a note.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    store = agent.stores.conversation_store
    if not store:
        return json.dumps({"error": "ConversationStore not initialized"})

    current_owner = _current_private_history_owner(agent)
    if not current_owner:
        return json.dumps(
            {
                "error": "conversation_history_requires_registered_user",
                "message": "Private conversation history is available only for registered users.",
            }
        )

    safe_limit = max(1, min(int(limit or 8), 20))
    tag_list = [str(tag) for tag in tags] if isinstance(tags, list) else None
    try:
        search_result = store.search_past_threads(
            owner_canonical_user_id=current_owner,
            team_id=getattr(agent, "team_id", None),
            query=str(query or ""),
            tags=tag_list,
            date_from=str(date_from or "").strip() or None,
            date_to=str(date_to or "").strip() or None,
            limit=safe_limit,
        )
    except ValueError as exc:
        return json.dumps({"error": str(exc)})
    except Exception as exc:
        logger.warning(
            "search_past_threads failed. event=search_past_threads_failed agent_id=%s error=%s",
            getattr(agent, "id", None),
            exc,
        )
        return json.dumps({"error": "Could not search past threads right now."})

    raw_cards = list(search_result.get("threads") or ())
    scan_truncated = bool(search_result.get("scan_truncated"))
    scanned_count = int(search_result.get("scanned_count") or 0)

    cards: list[dict[str, Any]] = []
    tainted_ids: list[str] = []
    for item in raw_cards:
        card, tainted_cid = _format_past_thread_card(item)
        cards.append(card)
        if tainted_cid:
            tainted_ids.append(tainted_cid)

    dream_topics, tainted_topic_ids = enrich_search_past_threads_with_dream_topics(
        agent,
        owner_canonical_user_id=current_owner,
        query=str(query or ""),
        tags=tag_list,
        cards=cards,
        limit=min(safe_limit, 5),
    )

    payload: dict[str, Any] = {
        "returned": len(cards),
        "external_content_tainted": bool(tainted_ids or tainted_topic_ids),
        "tainted_conversation_ids": tainted_ids,
        "threads": cards,
    }
    if dream_topics:
        payload["dream_topics"] = dream_topics
    if tainted_topic_ids:
        payload["tainted_topic_ids"] = tainted_topic_ids
    if scan_truncated:
        payload["scan_truncated"] = True
        payload["scanned_count"] = scanned_count
        payload["scan_truncated_note"] = (
            f"Search stopped after scanning the {scanned_count} most recently updated threads; "
            "narrow by date_from, date_to, or tags to search older threads."
        )
    if not bool(include_archived):
        payload["archive_filter_applied"] = False
        payload["archive_filter_note"] = (
            "Archive state is tracked on Web Chat sessions rather than agent conversation records, "
            "so results may include archived threads."
        )
    return json.dumps(payload, default=str)


@tool
def recall_topic_history(
    topic_id: str = "",
    query: str = "",
    include_superseded: bool = True,
    include_retracted: bool = True,
    include_dormant: bool = True,
    changed_since: str = "",
    limit: int = 5,
) -> str:
    """Recall a verified person's longitudinal personal topic history, decisions, episodes, and linked changes.

    TeamLead-only read-only tool. Resolves ``merged_into_topic_id`` redirects, enforces
    private ownership and active standing, propagates external-content taint, and reports
    per-resource authorized ``changed_since`` deltas for explicitly linked records updated
    after ``changed_since`` (or the topic's ``last_active_at_utc``).
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    current_owner = _current_private_history_owner(agent)
    payload = recall_topic_history_for_agent(
        agent,
        owner_canonical_user_id=current_owner,
        topic_id=topic_id,
        query=query,
        include_superseded=include_superseded,
        include_retracted=include_retracted,
        include_dormant=include_dormant,
        changed_since=changed_since,
        limit=limit,
    )
    return json.dumps(payload, default=str)


@tool
def get_history_overview(limit: int = 20) -> str:
    """
    See how much chat history and how many finished tasks the person you work for has stored.

    Lists their conversations (newest first, with ids, the start of the first
    request as a title, turns, dates and size) and how much is older than 30,
    90, 180 and 365 days. Use it before `plan_history_cleanup` and to tell the
    person what they have. It only reads, and only this person's history.
    """
    from access_control.identity import IdentityRejected
    from custom_agents.history_cleanup import HistoryCleanupRefused, history_overview

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    try:
        return json.dumps(history_overview(agent, limit=limit), default=str)
    except (HistoryCleanupRefused, IdentityRejected) as exc:
        return json.dumps({"error": str(exc)})


@tool
def plan_history_cleanup(what: str, older_than: str = "", conversation_ids: list[str] | None = None) -> str | dict[str, Any]:
    """
    Stage a clean-up of the person's own chat history; it deletes nothing yet.

    Only when the person asks you to delete their history. `what` is
    `conversations` (their chats everywhere, with summaries and saved tool
    outputs), `tasks` (finished tasks) or `both`. Give `older_than` (a date,
    YYYY-MM-DD: everything from before it) and/or `conversation_ids` (from
    `get_history_overview`); with both, only those conversations' older part.
    It always works on the history of the person this task is for. The
    conversation you are answering in and conversations with work still
    running are kept. Then show the person the result's `effect` and call
    `apply_change(change_id, reason)`: it applies at once if they let you
    clean up their history without asking (Settings > Access), otherwise they
    approve this exact clean-up in the Inbox. Remembered facts are kept.
    """
    from access_control.identity import IdentityRejected
    from custom_agents.history_cleanup import HistoryCleanupRefused, stage_history_cleanup

    agent = get_agent_ref()
    if agent is None:
        return failed({"error": "Agent reference not set"})
    try:
        return json.dumps(
            stage_history_cleanup(
                agent, what=what, older_than=older_than, conversation_ids=list(conversation_ids or ())
            ),
            default=str,
        )
    except (HistoryCleanupRefused, IdentityRejected) as exc:
        return failed({"status": "refused", "reason": str(exc)})


def _conversation_turn_summary_payload(
    turn: dict[str, Any], saved_outputs: Optional[SavedOutputRetention] = None
) -> dict[str, Any]:
    user_text = str(turn.get("problem_text") or "")
    user_summary = str(turn.get("user_request_summary") or user_text[:600])
    assistant_summary = str(
        turn.get("assistant_response_summary")
        or turn.get("context_summary_text")
        or turn.get("turn_summary_text")
        or turn.get("final_answer_text")
        or ""
    )
    artifacts = turn.get("tool_artifact_manifest") or []
    artifact_summary = turn.get("artifact_summary") or []
    # The turn's files, descriptive fields only (the store's turn rows carry no
    # storage references); a model opens one by its attachment_id.
    attachments = turn.get("attachments") or []
    # A turn that does not record all of its request's files (saved before
    # turns kept their files, or some were not accepted) has no count: the
    # missing ones are unknown, not absent, and its list holds only the
    # recorded ones (storage.turn_attachments). The count stays null rather
    # than counting those, so it never reads as "all the files it received".
    recorded = bool(turn.get("attachments_recorded"))
    return {
        "turn_index": turn.get("turn_index"),
        "task_id": turn.get("task_id"),
        "followup_to_task_id": turn.get("followup_to_task_id"),
        "task_status": turn.get("task_status"),
        "user_request_summary": user_summary[:1200],
        "assistant_summary": assistant_summary[:1200],
        "context_summary": str(
            turn.get("context_summary_text") or turn.get("turn_summary_text") or ""
        )[:1600],
        "summary_generator": turn.get("summary_generator") or "",
        "summary_generated_at": turn.get("summary_generated_at"),
        # A saved output deleted under the retention policy says so instead of naming its file.
        "artifact_summary": with_deleted_outputs_marked(artifact_summary[:10], saved_outputs)
        if isinstance(artifact_summary, list)
        else [],
        "has_full_user_text": bool(user_text),
        "has_full_assistant_text": bool(turn.get("final_answer_text")),
        "artifact_count": len(artifacts) if isinstance(artifacts, list) else 0,
        "attachments": attachments[:INVENTORY_LIMIT],
        "attachments_recorded": recorded,
        "attachment_count": len(attachments) if recorded else None,
    }


def _parse_turn_index_filter(raw_value: str) -> Optional[set[int]]:
    raw_text = str(raw_value or "").strip()
    if not raw_text:
        return None
    try:
        decoded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "source_turn_indices_json must be a JSON array of turn indexes."
        ) from exc
    if decoded in (None, []):
        return None
    if not isinstance(decoded, list):
        raise ValueError(
            "source_turn_indices_json must be a JSON array of turn indexes."
        )
    indexes: set[int] = set()
    for item in decoded:
        try:
            parsed = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "source_turn_indices_json must contain only integers."
            ) from exc
        if parsed < 1:
            raise ValueError(
                "source_turn_indices_json must contain positive turn indexes."
            )
        indexes.add(parsed)
    return indexes


def _focused_conversation_summary_markdown(
    *,
    title: str,
    summary: str,
    source_conversation_id: str,
    selected_turns: list[dict[str, Any]],
) -> str:
    lines = [
        f"# {title or 'Focused Conversation'}",
        "",
        summary.strip() or "Focused context copied from an earlier conversation.",
        "",
        f"Source conversation: `{source_conversation_id}`",
    ]
    if selected_turns:
        lines.extend(["", "Relevant source turns:"])
        for turn in selected_turns:
            payload = _conversation_turn_summary_payload(turn)
            user_summary = str(payload.get("user_request_summary") or "").strip()
            assistant_summary = str(payload.get("assistant_summary") or "").strip()
            lines.append(
                f"- Turn {payload.get('turn_index')} task={payload.get('task_id')}: "
                f"user={user_summary[:240]!r}; assistant={assistant_summary[:240]!r}"
            )
    return "\n".join(lines).strip()


@tool
def create_focused_conversation(
    title: str,
    summary: str,
    source_conversation_id: str = "",
    source_turn_indices_json: str = "[]",
    max_recent_turns: int = 8,
) -> str:
    """
    Create a fresh conversation thread seeded with selected context from another thread.

    This does not move or rewrite prior turns. It creates a new conversation_id
    with a context epoch that summarizes the relevant source turns, so future
    follow-ups can stay focused while the original conversation remains intact.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if not agent.stores.conversation_store:
        return json.dumps({"error": "ConversationStore not initialized"})

    current_task_id = bound_task_id()
    current_task_info = (
        agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.get_task_info, current_task_id
        )
        if current_task_id
        else None
    )
    current_conversation_id = getattr(
        getattr(current_task_info, "meta", None), "conversation_id", None
    )
    resolved_source_conversation_id = (
        source_conversation_id or current_conversation_id or ""
    ).strip()
    if not resolved_source_conversation_id:
        return json.dumps(
            {
                "error": "source_conversation_id is required when no active conversation task exists"
            }
        )
    denial = _conversation_owner_denial(
        agent, conversation_id=resolved_source_conversation_id
    )
    if denial is not None:
        return json.dumps(denial)

    try:
        selected_indexes = _parse_turn_index_filter(source_turn_indices_json)
        safe_limit = max(1, min(int(max_recent_turns or 8), 25))
        source_turns = agent.stores.conversation_store.get_conversation_turns(
            conversation_id=resolved_source_conversation_id,
            start_turn=1,
            limit=200,
            include_memory_review_turns=False,
        )
        source_turns = [
            turn
            for turn in source_turns
            if turn.get("task_id") != current_task_id and not is_memory_review_turn(turn)
        ]
        if selected_indexes is not None:
            selected_turns = [
                turn
                for turn in source_turns
                if int(turn.get("turn_index") or 0) in selected_indexes
            ]
        else:
            selected_turns = source_turns[-safe_limit:]
        selected_turns = selected_turns[:25]

        resolved_title = str(title or "").strip() or "Focused Conversation"
        resolved_summary = str(summary or "").strip()
        summary_markdown = _focused_conversation_summary_markdown(
            title=resolved_title,
            summary=resolved_summary,
            source_conversation_id=resolved_source_conversation_id,
            selected_turns=selected_turns,
        )
        synopsis = agent.stores.conversation_store.default_synopsis()
        synopsis["goals"] = [resolved_title]
        synopsis["current_state"] = resolved_summary or summary_markdown
        synopsis["important_facts"] = [
            {
                "source_conversation_id": resolved_source_conversation_id,
                "turn_index": turn.get("turn_index"),
                "task_id": turn.get("task_id"),
                "user_request_summary": _conversation_turn_summary_payload(turn).get(
                    "user_request_summary"
                ),
                "assistant_summary": _conversation_turn_summary_payload(turn).get(
                    "assistant_summary"
                ),
            }
            for turn in selected_turns
        ]
        synopsis["summary_markdown"] = summary_markdown

        from storage.conversation_repository import thread_subject_preview

        # Propagate external_content_tainted from the source thread, selected turns,
        # or the current task writing the summary (durable or unpersisted in-memory taint)
        # so focused conversations seeded from tainted context never appear clean.
        source_tainted = False
        source_taint_sources: list[str] = []
        get_snap = getattr(agent.stores.conversation_store, "get_thread_reference_snapshot", None)
        if callable(get_snap):
            source_snap = get_snap(resolved_source_conversation_id)
            if isinstance(source_snap, dict) and source_snap.get("external_content_tainted"):
                source_tainted = True
                source_taint_sources.append(f"focused_source:{resolved_source_conversation_id}")
        for turn in selected_turns:
            turn_origin = str(turn.get("origin_class") or "").strip().lower()
            if (
                bool(turn.get("external_content_tainted"))
                or turn_origin in ("external_tainted", "unknown")
                or bool(turn.get("taint_sources"))
            ):
                source_tainted = True
                if f"focused_source:{resolved_source_conversation_id}" not in source_taint_sources:
                    source_taint_sources.append(f"focused_source:{resolved_source_conversation_id}")
                for raw_src in (turn.get("taint_sources") or ()):
                    clean_src = str(raw_src or "").strip()
                    if clean_src and clean_src not in source_taint_sources:
                        source_taint_sources.append(clean_src)

        creator_task_ids: list[str] = []
        if current_task_id:
            from custom_agents.turn_provenance import (
                peek_unpersisted_taint,
                resolve_provenance_root_task_ids,
            )

            for candidate_tid in (
                current_task_id,
                *resolve_provenance_root_task_ids(agent, task_id=current_task_id),
            ):
                clean_tid = str(candidate_tid or "").strip()
                if clean_tid and clean_tid not in creator_task_ids:
                    creator_task_ids.append(clean_tid)

            get_taint = getattr(agent.stores.conversation_store, "get_task_provenance_taint", None)
            for tid in creator_task_ids:
                if callable(get_taint):
                    durable_taint = get_taint(tid)
                    if isinstance(durable_taint, dict) and durable_taint.get("external_content_tainted"):
                        source_tainted = True
                        marker = f"focused_creator_task:{tid}"
                        if marker not in source_taint_sources:
                            source_taint_sources.append(marker)
                        for raw_src in (durable_taint.get("taint_sources") or ()):
                            clean_src = str(raw_src or "").strip()
                            if clean_src and clean_src not in source_taint_sources:
                                source_taint_sources.append(clean_src)
            unpersisted_creator = peek_unpersisted_taint(creator_task_ids)
            if unpersisted_creator:
                source_tainted = True
                marker = f"focused_creator_task:{creator_task_ids[0]}"
                if marker not in source_taint_sources:
                    source_taint_sources.append(marker)
                for raw_src in sorted(unpersisted_creator):
                    if raw_src and raw_src not in source_taint_sources:
                        source_taint_sources.append(raw_src)

        new_conversation_id = _new_conversation_id()
        seed_task_id = new_id("focus_conv_seed")
        thread = agent.stores.conversation_store.ensure_thread(
            conversation_id=new_conversation_id,
            team_id=getattr(agent, "team_id", None),
            owner_canonical_user_id=_current_private_history_owner(agent),
            owner_agent_id=getattr(agent, "id", None),
            owner_agent_name=getattr(agent, "named_agent_type", None),
            requester_name=getattr(
                getattr(current_task_info, "meta", None), "from_agent_name", None
            ),
            requester_id=None,
            root_task_id=seed_task_id,
            subject_preview=thread_subject_preview(resolved_title),
        )
        epoch = agent.stores.conversation_store.commit_context_epoch(
            conversation_id=new_conversation_id,
            trigger="focused_conversation_seed",
            expected_epoch_id=None,
            through_turn_index=0,
            preserved_suffix_start_turn=1,
            latest_task_id=seed_task_id,
            summary_json=synopsis,
            summary_markdown=summary_markdown,
            rehydration_manifest={
                "source_conversation_id": resolved_source_conversation_id,
                "source_turn_indices": [
                    turn.get("turn_index") for turn in selected_turns
                ],
                "source_task_ids": [turn.get("task_id") for turn in selected_turns],
                "current_task_id": current_task_id,
                "external_content_tainted": source_tainted,
                "taint_sources": source_taint_sources[:32],
            },
            compactor_type="focused_conversation_seed",
            created_by_agent_id=getattr(agent, "id", None),
            base_snapshot_sha256=None,
            base_snapshot_json=None,
            delta_rev=0,
            deltas=[],
            rebake_required=True,
            rebake_reason="focused_conversation_seed",
            thread_compaction_update={
                "synopsis_json": synopsis,
                "synopsis_markdown": summary_markdown,
                "summarized_through_turn_index": 0,
                "compactor_type": "focused_conversation_seed",
                "compaction_state": {
                    "source_conversation_id": resolved_source_conversation_id,
                    "source_turn_indices": [
                        turn.get("turn_index") for turn in selected_turns
                    ],
                    "external_content_tainted": source_tainted,
                    "taint_sources": source_taint_sources[:32],
                },
                "latest_task_id": seed_task_id,
            },
        )
        return json.dumps(
            {
                "status": "success",
                "conversation_id": new_conversation_id,
                "source_conversation_id": resolved_source_conversation_id,
                "source_turn_indices": [
                    turn.get("turn_index") for turn in selected_turns
                ],
                "context_epoch_id": epoch.get("context_epoch_id"),
                "thread": thread,
                "next_step_hint": (
                    "Use this conversation_id in the generated site spec when publishing a website "
                    "so browser chat attaches to this focused thread."
                ),
            },
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_conversation_context_slice(
    conversation_id: str,
    start_turn: int = 1,
    limit: int = 10,
    mode: str = "summary",
) -> str:
    """
    Retrieve a bounded slice of one conversation thread for context recovery.

    `mode="summary"` returns compact per-turn summaries and identifiers,
    including each turn's files (`attachments`: id, name, type and size, at
    most 20 per turn; `attachment_count`: how many it received). An id opens
    with inspect_user_attachment only for a file of this task's own
    conversation (a task delegated to you opens only the files its delegation
    gave it); a file seen in another conversation must be sent again here.
    `mode="full"` returns the full stored turn rows, with every file of each
    turn. The limit is capped at 50.
    `attachments_recorded` is false (and `attachment_count` null) on turns
    that do not record all of their request's files (saved before files were
    recorded, or some were not accepted): their `attachments` lists only the
    recorded ones (kept request files, files sent later), so ask the person to
    send again a file from such a request that is not listed.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if not agent.stores.conversation_store:
        return json.dumps({"error": "ConversationStore not initialized"})
    denial = _conversation_owner_denial(agent, conversation_id=conversation_id)
    if denial is not None:
        return json.dumps(denial)

    normalized_mode = (mode or "summary").strip().lower()
    if normalized_mode not in {"summary", "full"}:
        return json.dumps({"error": "mode must be either 'summary' or 'full'"})

    safe_start = max(1, int(start_turn or 1))
    safe_limit = max(1, min(int(limit or 10), 50))
    try:
        rows = agent.stores.conversation_store.get_conversation_turns(
            conversation_id=conversation_id,
            start_turn=safe_start,
            limit=safe_limit + 1,
            include_memory_review_turns=False,
        )
        rows = [turn for turn in rows if not is_memory_review_turn(turn)]
        has_more = len(rows) > safe_limit
        visible_rows = rows[:safe_limit]
        next_start_turn = None
        if has_more and visible_rows:
            next_start_turn = int(visible_rows[-1].get("turn_index") or safe_start) + 1
        payload_turns = (
            [
                _conversation_turn_summary_payload(turn, SavedOutputRetention.for_agent(agent))
                for turn in visible_rows
            ]
            if normalized_mode == "summary"
            else visible_rows
        )
        return json.dumps(
            {
                "conversation_id": conversation_id,
                "start_turn": safe_start,
                "limit": safe_limit,
                "mode": normalized_mode,
                "returned": len(payload_turns),
                "has_more": has_more,
                "next_start_turn": next_start_turn,
                "turns": payload_turns,
            },
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


_PUBLIC_EPOCH_SUMMARY_FIELDS: tuple[str, ...] = (
    "context_epoch_id",
    "conversation_id",
    "epoch_index",
    "owner_canonical_user_id",
    "trigger",
    "status",
    "through_turn_index",
    "preserved_suffix_start_turn",
    "latest_task_id",
    "summary_json",
    "summary_markdown",
    "rehydration_manifest",
    "pre_compact_estimated_tokens",
    "post_compact_estimated_tokens",
    "compactor_type",
    "created_by_agent_id",
    "created_at",
    "updated_at",
    "error_text",
    "base_snapshot_sha256",
    "delta_rev",
    "snapshot_revision",
    "topic_states",
    "quality_degraded",
    "verification_report",
    "rebake_required",
    "rebake_reason",
)
_PUBLIC_EPOCH_FULL_EXTRA_FIELDS: tuple[str, ...] = (
    "source_lengths_before",
    "source_lengths_after",
)


def _public_context_epoch(
    epoch: Optional[dict[str, Any]],
    *,
    mode: str = "summary",
) -> Optional[dict[str, Any]]:
    """Return an explicit allowlisted view of an epoch, never exposing stored snapshot or delta payloads."""
    if not isinstance(epoch, dict):
        return None
    allowed = (
        (*_PUBLIC_EPOCH_SUMMARY_FIELDS, *_PUBLIC_EPOCH_FULL_EXTRA_FIELDS)
        if mode == "full"
        else _PUBLIC_EPOCH_SUMMARY_FIELDS
    )
    return {field: epoch[field] for field in allowed if field in epoch}


@tool
def get_context_status() -> str:
    """
    Return current outer-loop context pressure, latest context epoch, and source accounting.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    work = current_task_work()
    assembly = work.context_assembly if work is not None else None
    current_task_id = bound_task_id()
    task_info = (
        agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.get_task_info, current_task_id
        )
        if current_task_id
        else None
    )
    conversation_id = getattr(getattr(task_info, "meta", None), "conversation_id", None)
    latest_epoch = None
    if conversation_id and agent.stores.conversation_store:
        latest_epoch = _public_context_epoch(
            agent.stores.conversation_store.get_latest_context_epoch(conversation_id),
            mode="summary",
        )
    return json.dumps(
        {
            "current_task_id": current_task_id,
            "conversation_id": conversation_id,
            "context_window_tokens": getattr(assembly, "max_context_tokens", None),
            "estimated_tokens": getattr(assembly, "estimated_tokens", None),
            "hard_limit_tokens": getattr(assembly, "hard_limit_tokens", None),
            "soft_limit_tokens": getattr(assembly, "soft_limit_tokens", None),
            "context_fill_ratio": getattr(assembly, "context_fill_ratio", None),
            "context_epoch_id": getattr(assembly, "context_epoch_id", None),
            "recovery_attempt": getattr(assembly, "recovery_attempt", 0),
            "degraded_sections": getattr(assembly, "degraded_sections", []),
            "warnings": getattr(assembly, "warnings", []),
            "source_lengths": getattr(assembly, "source_lengths", []),
            "latest_epoch": latest_epoch,
        },
        default=str,
    )


@tool
def compact_conversation_context(
    conversation_id: str = "", reason: str = "manual"
) -> str:
    """
    Compact a conversation thread and create a context epoch when thresholds require it.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if not agent.stores.conversation_store or not agent.stores.conversation_compactor:
        return json.dumps(
            {"error": "Conversation context components are not initialized"}
        )
    current_task_id = bound_task_id()
    task_info = (
        agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.get_task_info, current_task_id
        )
        if current_task_id
        else None
    )
    resolved_conversation_id = conversation_id or getattr(
        getattr(task_info, "meta", None), "conversation_id", None
    )
    if not resolved_conversation_id:
        return json.dumps(
            {
                "error": "conversation_id is required when no active conversation task exists"
            }
        )
    denial = _conversation_owner_denial(
        agent,
        conversation_id=resolved_conversation_id,
        action=PRIVATE_UPDATE,
    )
    if denial is not None:
        return json.dumps(denial)
    try:
        is_manual = reason == "manual"
        result = agent.stores.conversation_compactor.compact_if_needed(
            store=agent.stores.conversation_store,
            conversation_id=resolved_conversation_id,
            latest_request_text="",
            exclude_task_id=current_task_id,
            force=is_manual,
            trigger=reason or "manual",
        )
        if is_manual and getattr(result, "compacted", False) and getattr(result, "context_epoch_id", None):
            epoch = agent.stores.conversation_store.get_context_epoch(result.context_epoch_id)
            if epoch is not None:
                return json.dumps(
                    {
                        "conversation_id": resolved_conversation_id,
                        "compaction": result.__dict__,
                        "manual_epoch": _public_context_epoch(epoch, mode="summary"),
                    },
                    default=str,
                )
        if not getattr(result, "compacted", False) and is_manual:
            thread = (
                agent.stores.conversation_store.get_thread(resolved_conversation_id) or {}
            )
            latest_epoch = agent.stores.conversation_store.get_latest_context_epoch(
                resolved_conversation_id
            )
            summarized_through = max(
                int(thread.get("summarized_through_turn_index") or 0),
                int((latest_epoch or {}).get("through_turn_index") or 0),
            )
            stored_thread_md = str(thread.get("synopsis_markdown") or "").strip()
            stored_epoch_md = str((latest_epoch or {}).get("summary_markdown") or "").strip()
            # Only repair a legacy empty manual epoch when a boundary already exists with blank summary text.
            # Never skip over unfinished turns or the in-flight current task.
            if summarized_through > 0 and not stored_thread_md and not stored_epoch_md:
                all_turns = agent.stores.conversation_store.get_recent_turns(
                    resolved_conversation_id,
                    include_pending_delivery=False,
                )
                eligible_turns = [
                    turn
                    for turn in all_turns
                    if not is_memory_review_turn(turn)
                    and turn.get("task_id") != current_task_id
                    and int(turn.get("turn_index") or 0) <= summarized_through
                ]
                completed_prefix, _blocked = contiguous_completed_prefix(eligible_turns)
                if completed_prefix:
                    prior_checkpoint = coerce_topic_checkpoint(
                        (latest_epoch or {}).get("topic_states") if isinstance(latest_epoch, dict) else None
                    )
                    prior_checkpoint, _topic_trimmed = merge_topic_states_heuristic(
                        prior_checkpoint,
                        completed_prefix,
                        saved_outputs=SavedOutputRetention.for_agent(agent),
                    )
                    summary_markdown = render_topic_checkpoint_markdown(prior_checkpoint).strip()
                    if summary_markdown:
                        commit_kwargs: Dict[str, Any] = {
                            "conversation_id": resolved_conversation_id,
                            "trigger": "manual",
                            "expected_epoch_id": (
                                latest_epoch.get("context_epoch_id")
                                if isinstance(latest_epoch, dict)
                                else None
                            ),
                            "through_turn_index": summarized_through,
                            "preserved_suffix_start_turn": summarized_through + 1,
                            "latest_task_id": thread.get("latest_task_id"),
                            "summary_json": build_manual_epoch_summary_json(
                                thread.get("synopsis_json") or {},
                                through_turn_index=summarized_through,
                            ),
                            "summary_markdown": summary_markdown,
                            "rehydration_manifest": {
                                "source_turn_range": [1, summarized_through],
                                "source_summary_fields": [
                                    "user_request_summary",
                                    "assistant_response_summary",
                                    "context_summary_text",
                                    "artifact_summary_json",
                                    "tool_artifact_manifest_json",
                                ],
                                "summary_layering": "manual_epoch_rollup; lower-level turn summaries are not overwritten",
                            },
                            "pre_compact_estimated_tokens": getattr(
                                result, "token_estimate", None
                            ),
                            "post_compact_estimated_tokens": getattr(
                                result, "token_estimate", None
                            ),
                            "compactor_type": getattr(
                                agent.stores.conversation_compactor, "compactor_type", None
                            ),
                            "created_by_agent_id": getattr(agent, "id", None),
                            "base_snapshot_sha256": None,
                            "base_snapshot_json": None,
                            "delta_rev": 0,
                            "deltas": [],
                            "topic_states": prior_checkpoint.model_dump(mode="json"),
                            "rebake_required": True,
                            "rebake_reason": "manual_compaction",
                            "thread_compaction_update": {
                                "synopsis_markdown": summary_markdown,
                                "summarized_through_turn_index": summarized_through,
                            },
                        }
                        if isinstance(latest_epoch, dict) and latest_epoch.get("context_epoch_id"):
                            commit_kwargs["expected_snapshot_revision"] = int(
                                latest_epoch.get("snapshot_revision") or 0
                            )
                        try:
                            epoch = agent.stores.conversation_store.commit_context_epoch(
                                **commit_kwargs
                            )
                        except ContextEpochConflictError:
                            epoch = agent.stores.conversation_store.get_latest_context_epoch(
                                resolved_conversation_id
                            )
                        if epoch is not None:
                            return json.dumps(
                                {
                                    "conversation_id": resolved_conversation_id,
                                    "compaction": result.__dict__,
                                    "manual_epoch": _public_context_epoch(epoch, mode="summary"),
                                },
                                default=str,
                            )
            return json.dumps(
                {
                    "conversation_id": resolved_conversation_id,
                    "status": "nothing_to_compact",
                    "compaction": result.__dict__,
                },
                default=str,
            )
        return json.dumps(
            {
                "conversation_id": resolved_conversation_id,
                "compaction": result.__dict__,
            },
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@tool
def list_context_epochs(conversation_id: str, limit: int = 20) -> str:
    """
    List durable context epochs for a conversation.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if not agent.stores.conversation_store:
        return json.dumps({"error": "ConversationStore not initialized"})
    denial = _conversation_owner_denial(agent, conversation_id=conversation_id)
    if denial is not None:
        return json.dumps(denial)
    try:
        epochs = [
            _public_context_epoch(item, mode="summary")
            for item in agent.stores.conversation_store.list_context_epochs(
                conversation_id, limit=limit
            )
        ]
        return json.dumps(
            {
                "conversation_id": conversation_id,
                "returned": len(epochs),
                "epochs": epochs,
            },
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_context_epoch(context_epoch_id: str, mode: str = "summary") -> str:
    """
    Retrieve one context epoch. Summary mode omits large source accounting arrays.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if not agent.stores.conversation_store:
        return json.dumps({"error": "ConversationStore not initialized"})
    normalized_mode = (mode or "summary").strip().lower()
    if normalized_mode not in {"summary", "full"}:
        return json.dumps({"error": "mode must be 'summary' or 'full'"})
    try:
        epoch = agent.stores.conversation_store.get_context_epoch(context_epoch_id)
        if not epoch:
            return json.dumps({"error": f"Context epoch {context_epoch_id} not found"})
        denial = _conversation_owner_denial(
            agent, conversation_id=str(epoch.get("conversation_id") or "")
        )
        if denial is not None:
            return json.dumps({"error": f"Context epoch {context_epoch_id} not found"})
        return json.dumps(
            {"mode": normalized_mode, "epoch": _public_context_epoch(epoch, mode=normalized_mode)},
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


# The statuses a review is resolved with.
_RESOLUTION_STATUSES = tuple(
    item for item in AfterActionReportReviewStatus if item != AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW
)


def _parse_after_action_report_review_status(
    status: str,
) -> Optional[AfterActionReportReviewStatus]:
    return parse_after_action_report_review_status(status)


def _render_after_action_report_review(review: Any) -> Dict[str, Any]:
    return {
        "review_id": review.review_id,
        "report_id": review.report_id,
        "batch_id": getattr(review, "batch_id", None),
        "status": review.status.value,
        "summary": review.summary,
        "recommended_importance": review.recommended_importance.value,
        "source_agent_name": review.source_agent_name,
        "source_named_agent_type": review.source_named_agent_type,
        "durable_context_candidates": list(review.durable_context_candidates or []),
        "risks_or_followups": list(review.risks_or_followups or []),
        "evidence_refs": list(review.evidence_refs or []),
        "decision_summary": review.decision_summary,
        "review_rationale": review.review_rationale,
        "stale_reason": getattr(review, "stale_reason", None),
        "created_at": review.created_at,
        "updated_at": review.updated_at,
        "reviewed_at": review.reviewed_at,
    }


@tool
def list_pending_after_action_reports(
    limit: int = 10, status: str = "pending_manager_review"
) -> str:
    """
    List manager-owned AfterActionReport reviews awaiting or recently given a decision.

    Use this to inspect specialist lessons-learned reports. Resolve each useful
    report with resolve_after_action_report_review after deciding whether to
    ignore it, keep it in task history, summarize it, promote it to memory, or
    mark it as requiring follow-up. Only reports about the work of the person
    this task works for are listed.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if getattr(agent, "named_agent_type", None) != TEAM_ARCHITECT_AGENT_TYPE:
        return json.dumps(
            {
                "error": "list_pending_after_action_reports is manager-only.",
                "manager_only": True,
            }
        )
    parsed_status = _parse_after_action_report_review_status(status)
    if parsed_status is None:
        return json.dumps(
            {
                "error": f"Unknown AfterActionReport review status: {status}",
                "allowed_statuses": [
                    item.value for item in AfterActionReportReviewStatus
                ],
            }
        )
    try:
        # Reports about other people's work stay out of view: the person comes
        # from the task's verified identity (custom_agents.after_action_report_identity).
        reviews = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.after_action_report_coordinator.list_after_action_report_reviews,
            person_id=_current_private_history_owner(agent),
            status=parsed_status,
            limit=limit,
        )
        return json.dumps(
            {
                "status": parsed_status.value,
                "returned": len(reviews),
                "reviews": [
                    _render_after_action_report_review(review) for review in reviews
                ],
            },
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


@tool
def resolve_after_action_report_review(
    review_id: str = "",
    status: str = "",
    decision_summary: str = "",
    review_rationale: str = "",
    report_id: str = "",
    knowledge_page: str = "",
    knowledge_title: str = "",
    knowledge_summary: Optional[str] = None,
    knowledge_body: str = "",
    knowledge_base_revision: int = 0,
) -> str:
    """
    Resolve one manager-owned AfterActionReport review.

    Prefer `report_id` when resolving a scheduled late-AAR review task because
    the runtime injects report ids directly into that task context. `review_id`
    remains supported for manual/debug workflows.

    Valid statuses are ignored, kept_in_task_history, summarized_to_task_history,
    promoted_to_memory, saved_to_knowledge, and needs_followup. If using
    promoted_to_memory, store the short durable fact with
    `memory(action="create", bank="coremem")` (or bank="usermem") first or
    immediately after, then record that promotion decision here.

    For a longer lesson, use saved_to_knowledge with knowledge_page (such as
    "team/release-lessons"), knowledge_title, knowledge_summary and
    knowledge_body: the page is saved first, and the review is resolved only
    when that worked. In a review of a person's work a team page is proposed
    for the Knowledge Curator, who publishes it without the person's private
    details; in a review of work for nobody it is published at once. To add
    to an existing page, read it and pass its revision as
    knowledge_base_revision with the whole new text. Omit knowledge_summary
    to keep the page's existing summary, or send "" to clear it. Never put passwords,
    keys or the person's private details in it. Only reports about the work
    of the person this task works for can be resolved.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    if getattr(agent, "named_agent_type", None) != TEAM_ARCHITECT_AGENT_TYPE:
        return json.dumps(
            {
                "error": "resolve_after_action_report_review is manager-only.",
                "manager_only": True,
            }
        )
    parsed_status = _parse_after_action_report_review_status(status)
    if parsed_status is None or parsed_status == AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW:
        return json.dumps(
            {
                "error": f"Invalid resolution status: {status}",
                "allowed_statuses": [item.value for item in _RESOLUTION_STATUSES],
            }
        )
    if not (review_id or report_id):
        return json.dumps({"error": "Either review_id or report_id is required."})
    lesson = KnowledgeLesson(
        page=knowledge_page,
        title=knowledge_title,
        summary=knowledge_summary,
        body=knowledge_body,
        base_revision=int(knowledge_base_revision or 0),
    )
    saved = _lesson_first(agent, parsed_status, lesson, decision_summary, review_id=review_id, report_id=report_id)
    if "error" in saved:
        return json.dumps(saved, default=str)
    saved_note = saved.get("note", "")
    decision_summary = saved.get("decision_summary", decision_summary)
    try:
        review = agent.task_manager.operations_runtime.run_sync(
            agent.task_manager.after_action_report_coordinator.resolve_after_action_report_review,
            review_id or None,
            person_id=_current_private_history_owner(agent),
            report_id=report_id or None,
            status=parsed_status,
            decision_summary=decision_summary,
            review_rationale=review_rationale or None,
            agent_name=getattr(agent, "name", None),
            agent_id=getattr(agent, "id", None),
        )
    except Exception as exc:
        return json.dumps(_resolution_failed(exc, saved_note, review_id=review_id, report_id=report_id))
    if review is None:
        return json.dumps(
            {
                "error": "AfterActionReport review not found",
                "review_id": review_id or None,
                "report_id": report_id or None,
            }
        )
    return json.dumps(
        {
            "review": _render_after_action_report_review(review),
            "history_entry_id": review.resolution_history_entry_id,
        },
        default=str,
    )


def _lesson_first(
    agent: Any,
    status: AfterActionReportReviewStatus,
    lesson: KnowledgeLesson,
    decision_summary: str,
    *,
    review_id: str,
    report_id: str,
) -> Dict[str, Any]:
    """Before resolving: ``{}`` for most statuses; for saved_to_knowledge the saved lesson's note and the
    decision summary that records it, or an error."""

    saving = status is AfterActionReportReviewStatus.SAVED_TO_KNOWLEDGE
    problem = lesson_problem(saving, lesson)
    if problem:
        return {"error": problem}
    if not saving:
        return {}
    if not (decision_summary or "").strip():
        return {"error": "decision_summary is required."}
    saved = _save_lesson(agent, lesson, review_id=review_id, report_id=report_id)
    if "note" in saved:
        saved["decision_summary"] = f"{decision_summary.strip()} {saved['note']}"
    return saved


def _resolution_failed(exc: Exception, saved_note: str, *, review_id: str, report_id: str) -> Dict[str, Any]:
    if not saved_note:
        return {"error": str(exc)}
    # The page and its receipt are saved. Retrying the original lesson fields
    # resumes this resolution without another knowledge write, after a restart too.
    logger.warning(
        "Saved a review's lesson but could not resolve the review. "
        "event=aar_knowledge_saved_review_unresolved review_id=%s report_id=%s error=%s",
        review_id or None,
        report_id or None,
        type(exc).__name__,
    )
    return {"error": str(exc), "knowledge_saved": saved_note}


def _save_lesson(agent: Any, lesson: KnowledgeLesson, *, review_id: str, report_id: str) -> Dict[str, Any]:
    """Save a pending review's lesson; ``{"note": ...}`` to record on the review, or an error answer."""

    person_id = _current_private_history_owner(agent)
    review, error = lookup_pending_aar_review_for_lesson(
        agent,
        person_id=person_id,
        review_id=review_id,
        report_id=report_id,
    )
    if error is not None:
        return error
    if review is None:
        return {"error": "AfterActionReport review not found", "review_id": review_id or None, "report_id": report_id or None}
    try:
        return {"note": save_review_lesson(agent, review, lesson)}
    except LessonRefused as refused:
        return {"error": str(refused), **refused.payload}


# Two providers by who needs them, matching the catalog tools fn:own_context
# (every agent) and fn:conversations (the team lead) in
# ua_definitions/access/tools/functions.yaml; fn:memory is
# custom_tools.providers.memory.
OWN_CONTEXT_PROVIDER = ToolProvider(
    name="own_context",
    tools=(
        list_archived_tasks,
        get_context_status,
        compact_conversation_context,
        list_context_epochs,
        get_context_epoch,
    ),
)

CONVERSATIONS_PROVIDER = ToolProvider(
    name="conversations",
    tools=(
        list_conversations,
        get_conversation_summary,
        get_conversation_turns,
        search_past_threads,
        recall_topic_history,
        create_focused_conversation,
        get_conversation_context_slice,
        list_pending_after_action_reports,
        resolve_after_action_report_review,
        get_history_overview,
        plan_history_cleanup,
    ),
)

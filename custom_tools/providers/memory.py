"""The team lead's and the memory review agent's memory tools (catalog tool ``fn:memory``).

- ``memory``: pinned memory facts, the team's (coremem) or the person's
  (usermem), one action per call (list, create, replace, delete, undo, summarize).
- ``topic_tags``: topic tags on conversations and their turns.
- ``resolve_memory_review_job``: record the outcome of one memory review job.

``memory`` and ``topic_tags`` each replace several functions (owner's decision
2026-10-10): a model request may carry only so many tools, and these were
fourteen. The catalog keeps a level per action (``argument: action``), so the
access hook decides ``memory(action="delete")`` at full as it did
``delete_coremem``, and each tool checks which inputs its action takes
(``custom_tools.action_inputs``). usermem and topic tags always belong to the
person the task works for, from its signed context
(``custom_tools.providers._user_scope``); no input names another person.

A memory change can arrive long after the model read the fact, and another
request may have changed the fact, or deleted it and given its number to a new
fact, meanwhile. So ``replace``, ``delete``, and ``summarize`` take the fact's
``record_digest`` from the result the model read (a list, ``read_memory_facts``,
or its own create or replace), and the store acts only on that exact version
(``storage.pinned_memory_repository``). ``summarize`` writes only a derived
summary bound to the exact fact text, leaving the fact, its ``record_digest``,
undo history, and the change ledger untouched. A change or summary refused
because the fact is no longer that version, and an undo refused because the
fact changed after the event, are failed results with the shared reason
``changed_since_read``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Literal, Optional

from strands import tool

from access_control.ownership import PRIVATE_UPDATE
from custom_agents.memory_review_runtime import (
    CONVERSATION_WINDOW_REVIEW_KIND,
    COREMEM_AUDIT_REVIEW_KIND,
    FACT_SUMMARY_REVIEW_KIND,
    USERMEM_AUDIT_REVIEW_KIND,
    expected_fact_summary_hashes,
    fact_summary_conversation_id,
    handle_failed_memory_review_job,
)
from custom_agents.pinned_memory_runtime import PINNED_MEMORY_BANKS, PinnedMemoryCommand
from custom_agents.turn_provenance import (
    PERSON_EVIDENCE_ORIGIN_CLASSES,
    collect_turn_assistant_texts,
    extract_person_authored_text,
    has_any_person_topic_overlap,
    has_unbacked_tainted_overlap,
    is_grounded_in_person_text,
    is_turn_tainted_or_post_taint,
    normalize_origin_class,
)
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from custom_messages.enums import ChangeRefusal
from custom_tools.action_inputs import actions, input_problem
from ua_kernel.provider_contract import ToolProvider
from custom_tools.providers._user_scope import (
    _conversation_owner_denial,
    _conversation_store_for_agent,
    _pinned_memory_context_for_agent,
    _pinned_memory_scope_denial_payload,
    _pinned_memory_service_for_agent,
    _private_user_scope,
)
from custom_tools.providers.memory_review_inspection import review_job_in_scope
from custom_tools.runtime_context import get_agent_ref
from custom_tools.tool_results import failed
from topic_tags import normalize_topic_tag, normalize_topic_tags
from storage.change_ledger import ChangeRefused
from storage.pinned_memory_repository import (
    COREMEM_BANK,
    USERMEM_BANK,
    PinnedMemoryCapacityError,
    PinnedMemoryConflictError,
    PinnedMemoryInputError,
    PinnedMemoryNotFoundError,
)

logger = logging.getLogger(__name__)

MemoryAction = Literal["list", "create", "replace", "delete", "undo", "summarize", "clear_summary"]
MemoryBank = Literal["coremem", "usermem"]
MemorySort = Literal["memory_id", "newest", "valid_from_utc", "invalid_after_utc"]
TopicTagsAction = Literal["list", "tag_thread", "tag_turn", "untag", "find"]

_FACT_DETAILS = ("tags", "valid_from_utc", "invalid_after_utc", "metadata")
_REVIEW_PROVENANCE = ("review_job_id", "source_turn_index")
MEMORY_ACTIONS = actions(
    list=((), ("start", "end", "sort")),
    create=(("fact_text",), (*_FACT_DETAILS, *_REVIEW_PROVENANCE)),
    replace=(("memory_id", "record_digest"), ("fact_text", *_FACT_DETAILS, *_REVIEW_PROVENANCE)),
    delete=(("memory_id", "record_digest"), _REVIEW_PROVENANCE),
    undo=(("event_id",), _REVIEW_PROVENANCE),
    summarize=(("memory_id", "record_digest", "summary_text"), ()),
    clear_summary=(("memory_id", "record_digest"), ("review_job_id",)),
)
TOPIC_TAGS_ACTIONS = actions(
    list=((), ("limit",)),
    tag_thread=(("conversation_id", "tags"), ()),
    tag_turn=(("conversation_id", "turn_index", "tags"), ()),
    untag=(("conversation_id", "tags"), ()),
    find=(("tags",), ("limit",)),
)


# -- pinned memory facts ----------------------------------------------------------


def _memory_error(error_code: str, message: str) -> dict[str, Any]:
    return failed({"ok": False, "error_code": error_code, "message": message, "error": message})


def _refuse_memory(
    action: Any,
    bank: Any,
    memory_id: Any,
    reason: str,
    message: str,
    *,
    agent: Any = None,
    error_code: str | None = None,
) -> dict[str, Any]:
    logger.warning(
        "Refused memory request. event=pinned_memory_request_refused "
        "action=%s bank=%s memory_id=%s reason=%s agent_id=%s team_id=%s",
        action,
        bank,
        memory_id,
        reason,
        getattr(agent, "id", None),
        getattr(agent, "team_id", None),
    )
    return _memory_error(error_code or reason, message)


def _validate_memory_inputs(action: Any, bank: Any, inputs: dict[str, Any]) -> str | None:
    problem = input_problem("memory", action, MEMORY_ACTIONS, inputs)
    if problem is not None:
        return problem
    if bank not in PINNED_MEMORY_BANKS:
        return f"memory takes bank {' or '.join(sorted(PINNED_MEMORY_BANKS))}, not {bank!r}."
    memory_id = inputs.get("memory_id")
    if "memory_id" in MEMORY_ACTIONS[action].required and (
        isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0
    ):
        return f"memory_id must be a positive integer, not {memory_id!r}."
    source_turn_index = inputs.get("source_turn_index")
    if source_turn_index is not None and (
        isinstance(source_turn_index, bool) or not isinstance(source_turn_index, int) or source_turn_index <= 0
    ):
        return f"source_turn_index must be a positive integer, not {source_turn_index!r}."
    review_job_id = inputs.get("review_job_id")
    if review_job_id is not None and (not isinstance(review_job_id, str) or not review_job_id.strip()):
        return f"review_job_id must be a non-empty string, not {review_job_id!r}."
    return None


def _changed_since_read(action: str, bank: str, memory_id: Optional[int], error: PinnedMemoryConflictError) -> dict[str, Any]:
    """The failed result of a change or undo refused because the fact is no longer the version it was based on."""

    if action == "undo":
        message = f"{error} Nothing was undone. List {bank} again to see the fact as it is now."
    elif action == "summarize":
        message = (
            f"{bank} #{memory_id} changed after you read it, so no summary was saved. "
            f"Read it again with read_memory_facts(bank={bank!r}, memory_ids=[{memory_id}]) and, "
            "if a summary is still needed, send it with the fact's current record_digest."
        )
    elif action == "clear_summary":
        message = (
            f"{bank} #{memory_id} changed after you read it, so its summary was not cleared. "
            f"Read it again with read_memory_facts(bank={bank!r}, memory_ids=[{memory_id}]) and, "
            "if clearing is still needed, send it with the fact's current record_digest."
        )
    else:
        message = (
            f"{bank} #{memory_id} changed after you read it, so nothing was changed. List {bank} again and, "
            "if the change is still right, send it with the fact's current record_digest."
        )
    return _memory_error(ChangeRefusal.CHANGED_SINCE_READ.value, message)


def _refused_by_ledger(bank: str, memory_id: Optional[int], refused: ChangeRefused) -> dict[str, Any]:
    """The failed result of a change the change ledger refused: its reason, message, case id and brief."""

    from custom_agents.record_busy_enrichment import refusal_details

    message = refused.message
    details = refusal_details(get_agent_ref(), refused.reason, refused.details)
    return failed(
        {
            "ok": False,
            "error_code": refused.reason.value,
            "message": message,
            "error": message,
            "bank": bank,
            "memory_id": memory_id,
            **details,
        }
    )


def _authorize_fact_summary_write(
    agent: Any,
    *,
    bank: str,
    memory_id: int,
    person: str,
) -> tuple[Optional[tuple[str, ...]], Optional[str], Optional[tuple[str, str]]]:
    """Verify the calling agent owns an active in-scope fact_summary job listing ``(bank, memory_id)``.

    Looks up pending jobs directly by the deterministic queue key
    (``fact_summary_conversation_id``) and matches the job's ``owner_team_id``
    and ``owner_named_agent_type`` against the calling agent rather than
    hardcoding an agent type.

    Returns ``(allowed_fact_text_hashes, review_job_id, refusal)`` where
    ``refusal`` is ``(reason, message)`` on denial.
    """
    store = agent.stores.memory_review_store
    if store is None:
        return (
            None,
            None,
            (
                "review_store_missing",
                "Memory review store is not initialized, so fact_summary job scope cannot be verified.",
            ),
        )
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    agent_named_type = str(getattr(agent, "named_agent_type", "") or "").strip()
    agent_id = getattr(agent, "id", None)
    if not team_id or not agent_named_type:
        return (
            None,
            None,
            (
                "fact_summary_job_required",
                f"No active in-scope fact_summary review job owned by this agent lists {bank} #{memory_id}.",
            ),
        )
    queue_key = fact_summary_conversation_id(
        team_id=team_id,
        bank=bank,
        canonical_user_id=person,
    )
    jobs = store.list_review_jobs(
        limit=20,
        owner_team_id=team_id,
        owner_named_agent_type=agent_named_type,
        conversation_id=queue_key,
        pending_only=True,
    )
    allowed_hashes: list[str] = []
    matched_job_id: Optional[str] = None
    for job in jobs:
        if job.owner_team_id != team_id or job.owner_named_agent_type != agent_named_type:
            continue
        if job.status == "claimed" and job.claim_owner_agent_id != agent_id:
            continue
        payload = dict(job.source_payload or {})
        if payload.get("review_kind") != FACT_SUMMARY_REVIEW_KIND:
            continue
        if str(payload.get("bank") or "").strip().lower() != bank:
            continue
        if bank == USERMEM_BANK and str(payload.get("canonical_user_id") or "").strip() != person:
            continue
        if not review_job_in_scope(agent, job, action=PRIVATE_UPDATE):
            continue
        expected_hashes = expected_fact_summary_hashes(payload.get("facts"))
        matched_hash = expected_hashes.get(memory_id)
        if matched_hash:
            if matched_hash not in allowed_hashes:
                allowed_hashes.append(matched_hash)
            if matched_job_id is None:
                matched_job_id = str(job.review_job_id)
    if not allowed_hashes:
        return (
            None,
            None,
            (
                "fact_summary_job_required",
                f"No active in-scope fact_summary review job owned by this agent lists {bank} #{memory_id}.",
            ),
        )
    return tuple(allowed_hashes), matched_job_id, None


def _audit_job_fact_ids(payload: dict[str, Any]) -> set[int]:
    """Extract all memory_ids listed in a coremem_audit or usermem_audit job payload."""
    ids: set[int] = set()
    raw_facts = payload.get("facts")
    if not isinstance(raw_facts, list):
        return ids
    for entry in raw_facts:
        if not isinstance(entry, dict):
            continue
        if "memory_id" in entry:
            try:
                ids.add(int(entry["memory_id"]))
            except (TypeError, ValueError):
                pass
        nested = entry.get("facts")
        if isinstance(nested, list):
            for fact in nested:
                if isinstance(fact, dict) and "memory_id" in fact:
                    try:
                        ids.add(int(fact["memory_id"]))
                    except (TypeError, ValueError):
                        pass
    return ids


def _load_existing_pinned_fact(
    agent: Any,
    *,
    bank: str,
    memory_id: int,
    person: str,
) -> Optional[Any]:
    repo = getattr(getattr(agent, "stores", None), "pinned_memory_repository", None)
    if repo is None:
        return None
    if bank == COREMEM_BANK:
        rows = repo.list_coremem(team_id=str(getattr(agent, "team_id", "") or ""))
    else:
        rows = repo.list_usermem(canonical_user_id=person)
    for row in rows:
        if int(getattr(row, "memory_id", -1)) == int(memory_id):
            return row
    return None


def _load_and_verify_undo_event(
    agent: Any,
    *,
    bank: str,
    person: str,
    event_id: Optional[str],
) -> tuple[Optional[Any], Optional[tuple[str, str]]]:
    """Load an event for MemReviewAgent undo and confirm it belongs to the requested bank and scope."""
    repo = getattr(getattr(agent, "stores", None), "pinned_memory_repository", None)
    normalized_id = str(event_id or "").strip()
    if repo is None or not normalized_id:
        return (
            None,
            (
                "undo_event_not_found",
                f"Memory event {event_id!r} cannot be verified because the repository or event_id is missing.",
            ),
        )
    event = repo.get_event(normalized_id)
    if event is None:
        return (
            None,
            (
                "undo_event_not_found",
                f"Memory event {normalized_id} was not found.",
            ),
        )
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if str(getattr(event, "bank", "") or "") != bank:
        return (
            None,
            (
                "undo_event_scope_mismatch",
                f"Memory event {normalized_id} does not belong to {bank}.",
            ),
        )
    if bank == COREMEM_BANK and str(getattr(event, "team_id", "") or "") != team_id:
        return (
            None,
            (
                "undo_event_scope_mismatch",
                f"Memory event {normalized_id} does not belong to team {team_id}.",
            ),
        )
    if bank == USERMEM_BANK and str(getattr(event, "canonical_user_id", "") or "") != person:
        return (
            None,
            (
                "undo_event_scope_mismatch",
                f"Memory event {normalized_id} does not belong to the current person.",
            ),
        )
    return event, None


def _event_fact_texts(event: Any) -> tuple[str, str]:
    """Extract (before_fact_text, after_fact_text) from a stored PinnedMemoryEventRow."""

    def _extract(raw_json: Any) -> str:
        raw = str(raw_json or "").strip()
        if not raw:
            return ""
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return ""
        if isinstance(parsed, dict):
            return str(parsed.get("fact_text") or "").strip()
        return ""

    return _extract(getattr(event, "before_json", "")), _extract(getattr(event, "after_json", ""))


def _collect_post_taint_assistant_texts(
    conv_store: Any,
    *,
    conversation_id: str,
    turn: dict[str, Any],
    source_turn_index: int,
    earliest_tainted_turn: Optional[int],
) -> list[str]:
    texts = collect_turn_assistant_texts(turn)
    if earliest_tainted_turn is None or earliest_tainted_turn >= source_turn_index:
        return texts
    start_turn = max(1, int(earliest_tainted_turn), source_turn_index - 49)
    try:
        prior_turns = conv_store.get_conversation_turns(
            conversation_id=conversation_id,
            start_turn=start_turn,
            limit=min(50, max(1, source_turn_index - start_turn)),
        )
    except Exception as exc:  # noqa: BLE001 - best-effort expansion of prior tainted context
        logger.warning(
            "Failed to read prior tainted turns while checking memory review write. "
            "event=memory_review_prior_taint_read_failed conversation_id=%s error=%s",
            conversation_id,
            exc,
        )
        return texts
    for prior in prior_turns or ():
        if not isinstance(prior, dict):
            continue
        try:
            idx = int(prior.get("turn_index") or 0)
        except (TypeError, ValueError):
            continue
        if idx < source_turn_index:
            texts.extend(collect_turn_assistant_texts(prior))
    return texts


_SAFE_METADATA_KEYS: frozenset[str] = frozenset(
    {"domain", "category", "topic", "source", "confidence", "scope", "kind"}
)
_TEMPORAL_GROUNDING_WORDS: frozenset[str] = frozenset(
    {
        "until",
        "after",
        "before",
        "expire",
        "expires",
        "expired",
        "expiry",
        "expiration",
        "temporary",
        "temporarily",
        "permanent",
        "permanently",
        "forever",
        "never",
        "starting",
        "start",
        "from",
        "through",
        "thru",
        "today",
        "tomorrow",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "day",
        "days",
    }
)


def _metadata_and_tags_text(
    *,
    tags: Optional[List[str]],
    metadata: Optional[Dict[str, Any]],
) -> str:
    parts: list[str] = []
    if tags:
        parts.append(" ".join(str(tag) for tag in tags))
    if metadata:
        parts.append(json.dumps(metadata, sort_keys=True, default=str))
    return " ".join(parts).strip()


def _groundable_tags_and_metadata_text(
    *,
    tags: Optional[List[str]],
    metadata: Optional[Dict[str, Any]],
) -> str:
    """Extract tag values plus metadata values (and non-standard metadata keys) for person-text grounding."""
    parts: list[str] = []
    if tags:
        parts.extend(str(tag).strip() for tag in tags if str(tag or "").strip())
    if isinstance(metadata, dict):
        for key, value in sorted(metadata.items()):
            clean_key = str(key or "").strip()
            if clean_key and clean_key.lower() not in _SAFE_METADATA_KEYS:
                parts.append(clean_key)
            if isinstance(value, (dict, list)):
                parts.append(json.dumps(value, sort_keys=True, default=str))
            elif value is not None:
                text = str(value).strip()
                if text:
                    parts.append(text)
    return " ".join(parts).strip()


def _validity_bound_is_grounded(
    bound_value: str,
    person_authored_text: str,
    *,
    tainted_or_post_taint: bool,
) -> bool:
    clean_bound = str(bound_value or "").strip()
    if not clean_bound:
        return True
    if is_grounded_in_person_text(clean_bound, person_authored_text):
        return True
    if tainted_or_post_taint:
        return False
    lowered_person = person_authored_text.lower()
    words = {tok.strip(".,:;!?()[]{}\"'") for tok in lowered_person.split()}
    if clean_bound.lower() == "never":
        return bool(words & {"never", "permanent", "permanently", "forever", "indefinitely", "remove", "clear"})
    return bool(words & _TEMPORAL_GROUNDING_WORDS) or any(ch.isdigit() for ch in person_authored_text)


_CLEAR_FIELD_WORDS: frozenset[str] = frozenset(
    {
        "clear",
        "remove",
        "delete",
        "drop",
        "empty",
        "erase",
        "reset",
        "strip",
        "wipe",
        "untag",
    }
)


def _check_task_review_job_binding(
    agent: Any,
    *,
    job: Any,
    job_id: str,
    review_kind: str,
) -> Optional[tuple[str, str]]:
    """Bind MemReviewAgent writes strictly to the running task's Protocol 1 task_id or scheduled batch."""
    from custom_agents.memory_review_runtime import memory_review_schedule_kind
    from custom_tools.runtime_context import active_task_context

    active_task_id, meta = active_task_context(agent)
    msg_corr = str(getattr(meta, "msg_correlation_id", "") or "").strip()
    gw_ctx = getattr(meta, "gateway_context", None)

    # 1. Verify signed schedule kind and collect signed root_task_id when running under a signed context.
    signed_schedule_id = str(getattr(gw_ctx, "scheduled_job_id", "") or "").strip()
    signed_root_task_id = ""
    try:
        from custom_agents.access_runtime import runtime_access, task_access

        principal, _person, _tid = task_access(agent, runtime_access(agent))
        if getattr(principal, "schedule_id", None):
            signed_schedule_id = str(principal.schedule_id).strip()
        if getattr(principal, "root_task_id", None):
            signed_root_task_id = str(principal.root_task_id).strip()
    except (AttributeError, RuntimeError, ValueError):
        pass
    task_ctx = getattr(gw_ctx, "task_context", None)
    bound_to = getattr(task_ctx, "bound_to", None)
    if not signed_root_task_id and getattr(bound_to, "root_task_id", None):
        signed_root_task_id = str(bound_to.root_task_id).strip()

    if signed_schedule_id:
        sched_store = getattr(getattr(agent, "stores", None), "schedule_store", None)
        getter = getattr(sched_store, "get_schedule", None) if sched_store is not None else None
        sched = getter(signed_schedule_id) if callable(getter) else None
        sched_name = getattr(sched, "schedule_name", None) if sched is not None else signed_schedule_id
        sched_kind = memory_review_schedule_kind(sched_name)
        if sched_kind is not None:
            allowed_kinds = (
                {CONVERSATION_WINDOW_REVIEW_KIND, FACT_SUMMARY_REVIEW_KIND}
                if sched_kind == CONVERSATION_WINDOW_REVIEW_KIND
                else {sched_kind}
            )
            if review_kind not in allowed_kinds:
                return (
                    "review_job_schedule_mismatch",
                    f"Running {sched_kind} review schedule cannot authorize {review_kind} job {job_id}.",
                )

    running_task_ids = {
        tid
        for tid in (str(active_task_id or "").strip(), signed_root_task_id)
        if tid
    }
    job_dispatch_task_id = str(getattr(job, "dispatch_task_id", "") or "").strip()

    # 2. Check explicit in-process batch or single-job correlation binding when present.
    if msg_corr.startswith("memory_review:"):
        bound_id = msg_corr[len("memory_review:") :].strip()
        if not bound_id or job_id != bound_id:
            return (
                "review_job_not_bound_to_task",
                f"Active memory review task is bound to review_job_id {bound_id!r}, not {job_id!r}.",
            )
        if job_dispatch_task_id and running_task_ids and job_dispatch_task_id not in running_task_ids:
            return (
                "review_job_not_bound_to_task",
                f"Review job {job_id!r} is bound to dispatch_task_id {job_dispatch_task_id!r}, not this task.",
            )
        return None
    if msg_corr.startswith("memory_review_batch:"):
        rest = msg_corr[len("memory_review_batch:") :]
        batch_kind, _, ids_csv = rest.partition(":")
        allowed_kinds = (
            {CONVERSATION_WINDOW_REVIEW_KIND, FACT_SUMMARY_REVIEW_KIND}
            if batch_kind == CONVERSATION_WINDOW_REVIEW_KIND
            else {batch_kind}
        )
        bound_ids = {item.strip() for item in ids_csv.split(",") if item.strip()}
        if review_kind not in allowed_kinds or job_id not in bound_ids:
            return (
                "review_job_not_bound_to_task",
                f"Review job {job_id!r} ({review_kind}) is not bound to this scheduled memory review batch.",
            )
        return None

    # 3. Verify durable Protocol 1 dispatch_task_id binding against the running/signed task_id.
    if job_dispatch_task_id:
        if job_dispatch_task_id in running_task_ids:
            return None
        return (
            "review_job_not_bound_to_task",
            f"Review job {job_id!r} is bound to dispatch_task_id {job_dispatch_task_id!r}, not this task.",
        )

    # 4. Fail closed: MemReviewAgent cannot authorize writes when no task or batch binding matches.
    return (
        "review_job_binding_missing",
        f"Active memory review task carries no matching binding for review job {job_id!r}.",
    )


def _authorize_conversation_window_write(
    agent: Any,
    *,
    action: str,
    bank: str,
    person: str,
    payload: dict[str, Any],
    job: Any,
    source_turn_index: Optional[int],
    memory_id: Optional[int],
    event_id: Optional[str],
    fact_text: Optional[str],
    tags: Optional[List[str]],
    metadata: Optional[Dict[str, Any]],
    valid_from_utc: Optional[str] = None,
    invalid_after_utc: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    if source_turn_index is None or isinstance(source_turn_index, bool) or source_turn_index <= 0:
        return (
            "source_turn_required",
            f"MemReviewAgent must pass source_turn_index when calling memory(action={action!r}) on a conversation_window review job.",
        )
    reviewed_range = payload.get("reviewed_turn_range")
    raw_indexes = reviewed_range.get("unreviewed_turn_indexes") if isinstance(reviewed_range, dict) else None
    unreviewed_indexes = {
        int(idx) for idx in (raw_indexes or ()) if isinstance(idx, int) and not isinstance(idx, bool)
    }
    if source_turn_index not in unreviewed_indexes:
        return (
            "source_turn_not_in_job",
            f"Turn {source_turn_index} is not an unreviewed turn in review job {job.review_job_id}.",
        )
    conv_store = _conversation_store_for_agent(agent)
    conversation_id = str(payload.get("conversation_id") or getattr(job, "conversation_id", "") or "").strip()
    if conv_store is None or not conversation_id:
        return (
            "conversation_store_missing",
            "Conversation store is unavailable, so source turn provenance cannot be verified.",
        )
    turns = conv_store.get_conversation_turns(
        conversation_id=conversation_id,
        start_turn=source_turn_index,
        limit=1,
    )
    turn = next(
        (row for row in (turns or ()) if isinstance(row, dict) and int(row.get("turn_index") or -1) == source_turn_index),
        None,
    )
    if turn is None:
        return (
            "source_turn_not_found",
            f"Turn {source_turn_index} could not be found in conversation {conversation_id}.",
        )
    origin_class = normalize_origin_class(turn.get("origin_class"))
    if origin_class not in PERSON_EVIDENCE_ORIGIN_CLASSES:
        return (
            "non_person_origin",
            f"Turn {source_turn_index} has origin_class={origin_class!r} and cannot authorize memory changes.",
        )
    person_authored_text = extract_person_authored_text(turn)
    if not person_authored_text:
        return (
            "person_evidence_required",
            f"Turn {source_turn_index} contains no person-authored text to authorize memory changes.",
        )
    try:
        earliest_tainted = conv_store.get_earliest_tainted_turn_index(conversation_id)
    except Exception as exc:  # noqa: BLE001 - fail closed to post-taint on read error
        logger.warning(
            "Failed to read earliest tainted turn index; failing closed to post-taint. "
            "event=memory_review_taint_history_read_failed conversation_id=%s error=%s",
            conversation_id,
            exc,
        )
        earliest_tainted = 1
    tainted_or_post_taint = is_turn_tainted_or_post_taint(turn, earliest_tainted_turn=earliest_tainted)
    omitted_texts = (
        _collect_post_taint_assistant_texts(
            conv_store,
            conversation_id=conversation_id,
            turn=turn,
            source_turn_index=source_turn_index,
            earliest_tainted_turn=earliest_tainted,
        )
        if tainted_or_post_taint
        else []
    )
    extra_text = _metadata_and_tags_text(tags=tags, metadata=metadata)
    if tainted_or_post_taint and extra_text and has_unbacked_tainted_overlap(
        extra_text,
        person_texts=[person_authored_text],
        tainted_texts=omitted_texts,
    ):
        return (
            "tainted_content_overlap",
            "Refused memory change whose tags or metadata copy unbacked content from tainted or post-taint output.",
        )
    if action in {"create", "replace"}:
        groundable_extra = _groundable_tags_and_metadata_text(tags=tags, metadata=metadata)
        if groundable_extra and not is_grounded_in_person_text(groundable_extra, person_authored_text):
            return (
                "person_evidence_required",
                f"Turn {source_turn_index}'s person-authored text does not support the proposed tags or metadata.",
            )
        if (
            action == "replace"
            and tainted_or_post_taint
            and not fact_text
            and ((tags is not None and len(tags) == 0) or (metadata is not None and len(metadata) == 0))
        ):
            person_words = {
                tok.strip(".,:;!?()[]{}\"'") for tok in person_authored_text.lower().split()
            }
            if not (person_words & _CLEAR_FIELD_WORDS):
                return (
                    "person_evidence_required",
                    f"Turn {source_turn_index}'s person-authored text does not support clearing tags or metadata on a tainted or post-taint turn.",
                )
        for bound_name, bound_val in (
            ("valid_from_utc", valid_from_utc),
            ("invalid_after_utc", invalid_after_utc),
        ):
            if bound_val is not None and not _validity_bound_is_grounded(
                str(bound_val),
                person_authored_text,
                tainted_or_post_taint=tainted_or_post_taint,
            ):
                return (
                    "person_evidence_required",
                    f"Turn {source_turn_index}'s person-authored text does not support setting {bound_name}.",
                )
    if action == "create" or (action == "replace" and fact_text):
        candidate = str(fact_text or "")
        if tainted_or_post_taint and has_unbacked_tainted_overlap(
            candidate,
            person_texts=[person_authored_text],
            tainted_texts=omitted_texts,
        ):
            return (
                "tainted_content_overlap",
                "Refused memory fact that copies unbacked content from tainted or post-taint output.",
            )
        if not is_grounded_in_person_text(candidate, person_authored_text):
            return (
                "person_evidence_required",
                f"Turn {source_turn_index}'s person-authored text does not support the proposed memory fact.",
            )
    if action in {"replace", "delete"} and memory_id is not None:
        existing = _load_existing_pinned_fact(agent, bank=bank, memory_id=memory_id, person=person)
        if existing is not None and not has_any_person_topic_overlap(
            str(getattr(existing, "fact_text", "") or ""),
            person_authored_text,
        ):
            return (
                "person_evidence_required",
                f"Turn {source_turn_index}'s person-authored text does not reference {bank} #{memory_id}.",
            )
    if action == "undo":
        event, refusal = _load_and_verify_undo_event(
            agent,
            bank=bank,
            person=person,
            event_id=event_id,
        )
        if refusal is not None:
            return refusal
        before_text, after_text = _event_fact_texts(event)
        event_texts = [text for text in (before_text, after_text) if text]
        if not event_texts or not any(
            has_any_person_topic_overlap(text, person_authored_text) for text in event_texts
        ):
            return (
                "person_evidence_required",
                f"Turn {source_turn_index}'s person-authored text does not support undoing event {event_id}.",
            )
        if tainted_or_post_taint and before_text and has_unbacked_tainted_overlap(
            before_text,
            person_texts=[person_authored_text],
            tainted_texts=omitted_texts,
        ):
            return (
                "tainted_content_overlap",
                "Refused undo that would restore unbacked content overlapping tainted or post-taint output.",
            )
    return None


def _authorize_memory_review_write(
    agent: Any,
    *,
    action: str,
    bank: str,
    person: str,
    review_job_id: Optional[str],
    source_turn_index: Optional[int],
    memory_id: Optional[int],
    event_id: Optional[str],
    fact_text: Optional[str],
    tags: Optional[List[str]],
    metadata: Optional[Dict[str, Any]],
    valid_from_utc: Optional[str] = None,
    invalid_after_utc: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Hard write/undo gate enforcing provenance and job binding for MemReviewAgent."""
    if getattr(agent, "named_agent_type", None) != MEM_REVIEW_AGENT_TYPE:
        return None
    if action not in {"create", "replace", "delete", "undo", "clear_summary"}:
        return None
    job_id = str(review_job_id or "").strip()
    if not job_id:
        return (
            "review_job_required",
            f"MemReviewAgent must pass an active review_job_id when calling memory(action={action!r}).",
        )
    store = getattr(getattr(agent, "stores", None), "memory_review_store", None)
    if store is None:
        return (
            "review_store_missing",
            "Memory review store is not initialized, so review job provenance cannot be verified.",
        )
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    agent_named_type = str(getattr(agent, "named_agent_type", "") or "").strip()
    agent_id = getattr(agent, "id", None)
    job = store.get_review_job(job_id)
    if (
        job is None
        or job.owner_team_id != team_id
        or job.owner_named_agent_type != agent_named_type
        or not review_job_in_scope(agent, job, action=PRIVATE_UPDATE)
    ):
        return (
            "review_job_not_found",
            f"Review job {job_id} was not found for this team, agent type, and person.",
        )
    if job.status not in {"queued", "claimed"}:
        return (
            "review_job_not_active",
            f"Review job {job_id} is {job.status} and can no longer authorize memory changes.",
        )
    if job.status == "claimed" and job.claim_owner_agent_id != agent_id:
        return (
            "claimed_by_other_agent",
            f"Review job {job_id} is claimed by another agent.",
        )
    payload = dict(job.source_payload or {})
    if bank == USERMEM_BANK and str(payload.get("canonical_user_id") or "").strip() != person:
        return (
            "review_job_scope_mismatch",
            f"Review job {job_id} does not match the person scope for usermem.",
        )
    review_kind = str(payload.get("review_kind") or "").strip()
    binding_refusal = _check_task_review_job_binding(
        agent,
        job=job,
        job_id=job_id,
        review_kind=review_kind,
    )
    if binding_refusal is not None:
        return binding_refusal
    if review_kind == CONVERSATION_WINDOW_REVIEW_KIND:
        if action == "clear_summary":
            return (
                "review_kind_not_allowed",
                f"Review job {job_id} ({review_kind}) cannot authorize clear_summary; use an audit or fact_summary job.",
            )
        return _authorize_conversation_window_write(
            agent,
            action=action,
            bank=bank,
            person=person,
            payload=payload,
            job=job,
            source_turn_index=source_turn_index,
            memory_id=memory_id,
            event_id=event_id,
            fact_text=fact_text,
            tags=tags,
            metadata=metadata,
            valid_from_utc=valid_from_utc,
            invalid_after_utc=invalid_after_utc,
        )
    if review_kind == FACT_SUMMARY_REVIEW_KIND and action == "clear_summary":
        job_bank = str(payload.get("bank") or "").strip().lower()
        if job_bank != bank:
            return (
                "review_job_bank_mismatch",
                f"Review job {job_id} ({review_kind}) only authorizes {job_bank}, not {bank}.",
            )
        listed_ids = _audit_job_fact_ids(payload)
        if memory_id is None or int(memory_id) not in listed_ids:
            return (
                "audit_fact_not_in_job",
                f"{bank} #{memory_id} is not listed in fact_summary review job {job_id}.",
            )
        return None
    if review_kind in {COREMEM_AUDIT_REVIEW_KIND, USERMEM_AUDIT_REVIEW_KIND}:
        expected_bank = COREMEM_BANK if review_kind == COREMEM_AUDIT_REVIEW_KIND else USERMEM_BANK
        if bank != expected_bank:
            return (
                "review_job_bank_mismatch",
                f"Review job {job_id} ({review_kind}) only authorizes {expected_bank}, not {bank}.",
            )
        if action == "create":
            return (
                "audit_create_not_allowed",
                f"Audit job {job_id} ({review_kind}) may only replace, delete, undo, or clear summaries for listed facts.",
            )
        listed_ids = _audit_job_fact_ids(payload)
        if action in {"replace", "delete", "clear_summary"}:
            if memory_id is None or int(memory_id) not in listed_ids:
                return (
                    "audit_fact_not_in_job",
                    f"{bank} #{memory_id} is not listed in audit review job {job_id}.",
                )
        elif action == "undo":
            event, refusal = _load_and_verify_undo_event(
                agent,
                bank=bank,
                person=person,
                event_id=event_id,
            )
            if refusal is not None:
                return refusal
            if int(getattr(event, "memory_id", -1)) not in listed_ids:
                return (
                    "audit_fact_not_in_job",
                    f"Event {event_id} targets {bank} #{getattr(event, 'memory_id', None)}, which is not listed in audit review job {job_id}.",
                )
        return None
    return (
        "review_kind_not_allowed",
        f"Review job {job_id} with review_kind={review_kind!r} cannot authorize memory(action={action!r}).",
    )


@tool
def memory(
    action: MemoryAction,
    bank: MemoryBank,
    memory_id: Optional[int] = None,
    record_digest: Optional[str] = None,
    fact_text: Optional[str] = None,
    summary_text: Optional[str] = None,
    tags: Optional[List[str]] = None,
    valid_from_utc: Optional[str] = None,
    invalid_after_utc: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    event_id: Optional[str] = None,
    start: Optional[int] = None,
    end: Optional[int] = None,
    sort: Optional[MemorySort] = None,
    review_job_id: Optional[str] = None,
    source_turn_index: Optional[int] = None,
) -> str | dict[str, Any]:
    """Read and change pinned memory facts: team (`coremem`) or this person (`usermem`).

    Each fact has a numeric `memory_id` and `record_digest`; each change returns an `event_id`
    that `undo` reverses. Deleted numbers are reused by new facts.

    Actions:
    - `list`: active facts (`start`/`end` 1-50 default, `sort`).
    - `create`: add `fact_text`, optional `tags`, `valid_from_utc`, `invalid_after_utc`, `metadata`.
    - `replace`: update `memory_id` (`"never"` clears expiry). Needs `record_digest`.
    - `delete`: remove `memory_id`. Needs `record_digest`.
    - `undo`: reverse by `event_id` while the fact is still as that change left it.
    - `summarize`: `fact_summary` jobs only; store `summary_text` for `memory_id`; the fact itself is unchanged. Needs `record_digest`.
    - `clear_summary`: remove bad summary for `memory_id`; fact unchanged. Needs `record_digest`.

    Get `record_digest` from `list`, `read_memory_facts`, `create`, or `replace` (never prompt text).
    Stale writes fail with `changed_since_read`; list or read again first.

    If another request, schedule, Settings, or team member changes a fact during this request,
    Your next change to that fact is refused once with `change_conflict`, `case_id`, and `brief`.
    After that, only untouched fields may change; same-field edits or deletes fail with
    `needs_person_decision` (leave the fact as is and inform the person). Creating is never refused.

    Args:
        action: Action to run.
        bank: `coremem` or `usermem`.
        memory_id: Target fact ID.
        record_digest: Fact's `record_digest` as read.
        fact_text: Durable fact statement.
        summary_text: Summary text (`fact_summary` jobs only).
        tags: Topic tags.
        valid_from_utc: Start time (ISO 8601 UTC).
        invalid_after_utc: Expiry time (ISO 8601 UTC, or `"never"`).
        metadata: Structured details.
        event_id: Event to undo.
        start: First row to list (from 1).
        end: Last row to list.
        sort: Row order for `list`.
        review_job_id: Active review job ID (required for MemReviewAgent writes/undo).
        source_turn_index: Unreviewed turn index (required for MemReviewAgent conversation_window writes/undo).
    """

    agent = get_agent_ref()
    if agent is None:
        return _refuse_memory(action, bank, memory_id, "agent_ref_missing", "Agent reference not set")
    inputs = {
        "memory_id": memory_id,
        "record_digest": record_digest,
        "fact_text": fact_text,
        "summary_text": summary_text,
        "tags": tags,
        "valid_from_utc": valid_from_utc,
        "invalid_after_utc": invalid_after_utc,
        "metadata": metadata,
        "event_id": event_id,
        "start": start,
        "end": end,
        "sort": sort,
        "review_job_id": review_job_id,
        "source_turn_index": source_turn_index,
    }
    problem = _validate_memory_inputs(action, bank, inputs)
    if problem is not None:
        return _refuse_memory(action, bank, memory_id, "invalid_input", problem, agent=agent)
    try:
        person = ""
        if bank == USERMEM_BANK:
            # The person the task works for; usermem has no other owner here.
            resolved, denial = _private_user_scope(agent, resource_name="User memory")
            if denial is not None:
                payload = _pinned_memory_scope_denial_payload(denial)
                return _refuse_memory(action, bank, memory_id, payload["error_code"], payload["message"], agent=agent)
            person = resolved or ""
        allowed_summary_hashes: Optional[tuple[str, ...]] = None
        summary_review_job_id: Optional[str] = None
        if action == "summarize":
            assert memory_id is not None
            allowed_summary_hashes, summary_review_job_id, refusal = _authorize_fact_summary_write(
                agent,
                bank=bank,
                memory_id=int(memory_id),
                person=person,
            )
            if refusal is not None:
                reason, message = refusal
                return _refuse_memory(action, bank, memory_id, reason, message, agent=agent)
        else:
            review_refusal = _authorize_memory_review_write(
                agent,
                action=action,
                bank=bank,
                person=person,
                review_job_id=review_job_id,
                source_turn_index=source_turn_index,
                memory_id=memory_id,
                event_id=event_id,
                fact_text=fact_text,
                tags=tags,
                metadata=metadata,
                valid_from_utc=valid_from_utc,
                invalid_after_utc=invalid_after_utc,
            )
            if review_refusal is not None:
                reason, message = review_refusal
                return _refuse_memory(action, bank, memory_id, reason, message, agent=agent)
            if action == "clear_summary":
                summary_review_job_id = str(review_job_id or "").strip() or None
        command = PinnedMemoryCommand(
            bank=bank,
            action=action,
            memory_id=memory_id,
            event_id=event_id or None,
            fact_text=fact_text or None,
            summary_text=summary_text or None,
            tags=tags,
            metadata=metadata,
            valid_from_utc=valid_from_utc or None,
            invalid_after_utc=invalid_after_utc or None,
            sort=sort or "memory_id",
            range_start=start or 1,
            range_end=end or 50,
            expected_record_digest=record_digest or None,
            allowed_summary_fact_text_hashes=allowed_summary_hashes,
            summary_review_job_id=summary_review_job_id,
        )
        result = _pinned_memory_service_for_agent(agent).execute(
            command, context=_pinned_memory_context_for_agent(agent, canonical_user_id=person)
        )
        return json.dumps(result, default=str)
    except PinnedMemoryConflictError as exc:
        return _changed_since_read(action, bank, memory_id, exc)
    except ChangeRefused as refused:
        return _refused_by_ledger(bank, memory_id, refused)
    except PinnedMemoryInputError as exc:
        return _refuse_memory(action, bank, memory_id, "invalid_input", str(exc), agent=agent)
    except PinnedMemoryNotFoundError as exc:
        return _refuse_memory(action, bank, memory_id, "not_found", str(exc), agent=agent)
    except PinnedMemoryCapacityError as exc:
        return _refuse_memory(action, bank, memory_id, "capacity_reached", str(exc), agent=agent)
    except Exception as exc:  # noqa: BLE001 - the model gets the reason and may try again
        logger.error(
            "Failed memory request. event=pinned_memory_request_failed "
            "action=%s bank=%s memory_id=%s error_type=%s agent_id=%s team_id=%s",
            action,
            bank,
            memory_id,
            type(exc).__name__,
            getattr(agent, "id", None),
            getattr(agent, "team_id", None),
            exc_info=True,
        )
        return _memory_error("pinned_memory_error", str(exc))


# -- topic tags -------------------------------------------------------------------


def _list_tags(agent: Any, person: Optional[str], **inputs: Any) -> dict[str, Any]:
    tags = _conversation_store_for_agent(agent).list_known_thread_tags(
        team_id=getattr(agent, "team_id", None), canonical_user_id=person, limit=inputs["limit"] or 200
    )
    return {"team_id": getattr(agent, "team_id", None), "tags": tags}


def _tag_thread(agent: Any, person: Optional[str], **inputs: Any) -> dict[str, Any]:
    store = _conversation_store_for_agent(agent)
    from_tainted = _is_active_task_tainted_for_tag_write(agent, store)
    rows = store.tag_thread_with_tags(
        conversation_id=inputs["conversation_id"], tags=normalize_topic_tags(inputs["tags"]),
        team_id=getattr(agent, "team_id", None), canonical_user_id=person,
        source="agent_tool", created_by_agent_id=getattr(agent, "id", None),
        from_tainted_turn=from_tainted,
    )
    return {"conversation_id": inputs["conversation_id"], "tags": rows}


def _is_active_task_tainted_for_tag_write(agent: Any, store: Any) -> bool:
    """Return True if the currently executing task is durably or in-memory tainted (fail closed on store error)."""

    from custom_agents.turn_provenance import (
        peek_unpersisted_taint,
        resolve_provenance_root_task_ids,
    )

    root_ids = resolve_provenance_root_task_ids(agent)
    if not root_ids:
        return False
    if peek_unpersisted_taint(root_ids):
        return True
    getter = getattr(store, "get_tasks_provenance_taint", None)
    if not callable(getter):
        return False
    try:
        rows = getter(root_ids)
    except Exception:
        logger.warning(
            "Failed to read durable task taint while tagging turn; failing closed as tainted. "
            "event=tag_turn_taint_read_failed agent_id=%s root_task_ids=%s",
            getattr(agent, "id", None),
            root_ids,
        )
        return True
    if isinstance(rows, dict):
        for row in rows.values():
            if isinstance(row, dict) and bool(row.get("external_content_tainted")):
                return True
    get_turn = getattr(store, "get_turn_by_task_id", None)
    get_earliest = getattr(store, "get_earliest_tainted_turn_index", None)
    if callable(get_turn) and callable(get_earliest):
        try:
            for tid in root_ids:
                trow = get_turn(tid)
                if not isinstance(trow, dict):
                    continue
                if bool(trow.get("external_content_tainted")):
                    return True
                t_cid = str(trow.get("conversation_id") or "").strip()
                t_idx = int(trow.get("turn_index") or 0)
                if t_cid and t_idx > 0:
                    earliest = get_earliest(t_cid)
                    if earliest is not None and t_idx >= int(earliest):
                        return True
        except Exception:
            logger.warning(
                "Failed to read conversation taint history while tagging; failing closed as tainted. "
                "event=tag_turn_conv_taint_read_failed agent_id=%s root_task_ids=%s",
                getattr(agent, "id", None),
                root_ids,
            )
            return True
    return False


def _tag_turn(agent: Any, person: Optional[str], **inputs: Any) -> dict[str, Any]:
    store = _conversation_store_for_agent(agent)
    turn_index = int(inputs["turn_index"])
    active_tainted = _is_active_task_tainted_for_tag_write(agent, store)
    rows = [
        store.tag_turn(
            conversation_id=inputs["conversation_id"],
            turn_index=turn_index,
            tag=tag,
            team_id=getattr(agent, "team_id", None),
            canonical_user_id=person,
            source="agent_tool",
            created_by_agent_id=getattr(agent, "id", None),
            tag_kind="manual",
            from_tainted_turn=active_tainted,
        )
        for tag in normalize_topic_tags(inputs["tags"])
    ]
    return {"conversation_id": inputs["conversation_id"], "turn_index": turn_index, "tags": rows}


def _untag(agent: Any, person: Optional[str], **inputs: Any) -> dict[str, Any]:
    store = _conversation_store_for_agent(agent)
    removed = [
        {
            "tag": normalize_topic_tag(tag),
            "deleted": store.untag_thread(conversation_id=inputs["conversation_id"], tag=normalize_topic_tag(tag)),
        }
        for tag in normalize_topic_tags(inputs["tags"])
    ]
    return {"conversation_id": inputs["conversation_id"], "removed": removed}


def _find(agent: Any, person: Optional[str], **inputs: Any) -> dict[str, Any]:
    threads = _conversation_store_for_agent(agent).find_threads_by_tags(
        tags=list(inputs["tags"]),
        team_id=getattr(agent, "team_id", None),
        canonical_user_id=person,
        limit=inputs["limit"] or 10,
    )
    return {"tags": [normalize_topic_tag(tag) for tag in inputs["tags"]], "threads": threads}


# Per action: its handler, whether it needs the task's person (tags are
# private to them), and whether it changes the conversation (its owner check).
_TOPIC_TAG_HANDLERS: dict[str, tuple[Callable[..., dict[str, Any]], bool, bool]] = {
    "list": (_list_tags, True, False),
    "tag_thread": (_tag_thread, True, True),
    "tag_turn": (_tag_turn, True, True),
    "untag": (_untag, False, True),
    "find": (_find, True, False),
}


@tool
def topic_tags(
    action: TopicTagsAction,
    conversation_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
    turn_index: Optional[int] = None,
    limit: Optional[int] = None,
) -> str:
    """See and change the topic tags on conversations, for the person this task works for.

    Actions:
    - `list`: the topic tags in use (up to `limit`, 200 by default).
    - `tag_thread`: add `tags` to conversation `conversation_id`.
    - `tag_turn`: add `tags` to turn `turn_index` of conversation `conversation_id`.
    - `untag`: remove `tags` from conversation `conversation_id`.
    - `find`: conversations tagged with any of `tags` (up to `limit`, 10 by default).

    Args:
        action: What to do; see Actions.
        conversation_id: The conversation to tag or untag.
        tags: Topic tags, such as "travel" or "taxes", at most 64 characters after normalization.
            Changes accept at most 20 tags per call.
        turn_index: The turn of the conversation to tag.
        limit: How many tags or conversations to return at most.
    """

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    inputs = {"conversation_id": conversation_id, "tags": tags, "turn_index": turn_index, "limit": limit}
    problem = input_problem("topic_tags", action, TOPIC_TAGS_ACTIONS, inputs)
    if problem is not None:
        return json.dumps({"error": problem, "error_code": "invalid_input"})
    handler, needs_person, changes_conversation = _TOPIC_TAG_HANDLERS[action]
    try:
        person = None
        if needs_person:
            person, denial = _private_user_scope(agent, resource_name="Topic tags")
            if denial is not None:
                return json.dumps(denial)
        if changes_conversation:
            denial = _conversation_owner_denial(agent, conversation_id=str(conversation_id), action=PRIVATE_UPDATE)
            if denial is not None:
                return json.dumps(denial)
        return json.dumps(handler(agent, person, **inputs), default=str)
    except Exception as exc:  # noqa: BLE001 - the model gets the reason and may try again
        return json.dumps({"error": str(exc)})


# -- memory review jobs -------------------------------------------------------------


def _memory_review_job_error_payload(
    *,
    review_job_id: str,
    error_code: str,
    error: str,
    job: Any = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "error": error,
        "error_code": error_code,
        "review_job_id": review_job_id,
    }
    if job is not None:
        payload.update(
            {
                "status": getattr(job, "status", None),
                "owner_team_id": getattr(job, "owner_team_id", None),
                "owner_named_agent_type": getattr(job, "owner_named_agent_type", None),
                "claim_owner_agent_id": getattr(job, "claim_owner_agent_id", None),
                "claim_expires_at": getattr(job, "claim_expires_at", None),
            }
        )
    return payload


def _memory_review_claim_error_code(job: Any, agent: Any) -> str:
    status = getattr(job, "status", None)
    claim_owner_agent_id = getattr(job, "claim_owner_agent_id", None)
    if status in {"completed", "skipped", "failed"}:
        return "already_terminal"
    if (
        status == "claimed"
        and claim_owner_agent_id
        and claim_owner_agent_id != getattr(agent, "id", None)
    ):
        return "claimed_by_other_agent"
    if status == "queued" and not claim_owner_agent_id:
        return "queued_but_not_claimable"
    return "not_claimable"



_REVIEW_JOB_STATUSES = ("completed", "skipped", "failed")


def _claimed_review_job(agent: Any, store: Any, review_job_id: str) -> tuple[Any, Optional[dict[str, Any]]]:
    """The job, claimed by this agent, or the error payload saying why not.

    Refused when the job is missing, belongs to another team or agent type, is
    made for a person other than the task's (reads as not found), or cannot be
    claimed.
    """

    job = store.get_review_job(review_job_id)
    if job is None:
        return None, _not_found_payload(review_job_id)
    if job.owner_team_id != agent.team_id or job.owner_named_agent_type != agent.named_agent_type:
        return None, _memory_review_job_error_payload(
            review_job_id=review_job_id,
            error_code="wrong_owner",
            error="Memory review job is owned by a different team or role.",
            job=job,
        )
    # A job made for another person is not in view (memory_review_inspection).
    if not review_job_in_scope(agent, job, action=PRIVATE_UPDATE):
        return None, _not_found_payload(review_job_id)
    if job.status == "claimed" and job.claim_owner_agent_id == agent.id:
        return job, None
    claimed_job = store.claim_review_job(
        review_job_id,
        owner_team_id=agent.team_id,
        owner_named_agent_type=agent.named_agent_type,
        claimer_agent_id=agent.id,
    )
    if claimed_job is not None:
        return claimed_job, None
    refreshed = store.get_review_job(review_job_id)
    return None, _memory_review_job_error_payload(
        review_job_id=review_job_id,
        error_code=_memory_review_claim_error_code(refreshed, agent),
        error="Memory review job is not claimable by this agent.",
        job=refreshed,
    )


def _not_found_payload(review_job_id: str) -> dict[str, Any]:
    return _memory_review_job_error_payload(
        review_job_id=review_job_id, error_code="not_found", error="Memory review job not found."
    )


def _finish_review_job(agent: Any, store: Any, review_job_id: str, status: str, error_text: str) -> None:
    if status == "completed":
        store.mark_review_job_completed(review_job_id, claimer_agent_id=agent.id)
    elif status == "skipped":
        store.mark_review_job_skipped(review_job_id, claimer_agent_id=agent.id, error_text=error_text or None)
    else:
        store.mark_review_job_failed(
            review_job_id, claimer_agent_id=agent.id, error_text=error_text or "Memory review failed."
        )


def _mark_reviewed_turns(agent: Any, job: Any, review_job_id: str, status: str) -> None:
    """Record a conversation-window job's outcome on the turns it covered."""

    source_payload = dict(job.source_payload or {})
    range_payload = source_payload.get("reviewed_turn_range")
    conversation_store = agent.stores.conversation_store
    if (
        not isinstance(range_payload, dict)
        or source_payload.get("review_kind") != "conversation_window"
        or conversation_store is None
    ):
        return
    start_turn = int(range_payload.get("start") or 0)
    end_turn = int(range_payload.get("end") or 0)
    if start_turn <= 0 or end_turn < start_turn:
        return
    if status == "failed":
        conversation_store.mark_turns_memory_review_failed(
            conversation_id=job.conversation_id, start_turn=start_turn, end_turn=end_turn, review_job_id=review_job_id
        )
        return
    conversation_store.mark_turns_memory_reviewed(
        conversation_id=job.conversation_id,
        start_turn=start_turn,
        end_turn=end_turn,
        review_job_id=review_job_id,
        reviewed_by_agent_id=getattr(agent, "id", None),
    )


def _mark_reviewed_fact_summaries(agent: Any, job: Any, review_job_id: str, status: str) -> None:
    """Record a fact-summary review job's outcome on the facts it listed."""
    source_payload = dict(job.source_payload or {})
    if source_payload.get("review_kind") != FACT_SUMMARY_REVIEW_KIND:
        return
    bank = str(source_payload.get("bank") or "").strip().lower()
    if bank not in {COREMEM_BANK, USERMEM_BANK}:
        return
    repo = agent.stores.pinned_memory_repository
    if status == "failed":
        handle_failed_memory_review_job(
            job,
            pinned_memory_repository=repo,
            reason="resolved_failed",
            count_as_failure=True,
            logger=logger,
        )
        return
    expected_hashes = expected_fact_summary_hashes(source_payload.get("facts"))
    if repo is None or not expected_hashes:
        return
    scope_team_id = str(job.owner_team_id or "") if bank == COREMEM_BANK else ""
    scope_user_id = str(source_payload.get("canonical_user_id") or "") if bank == USERMEM_BANK else ""
    declined_ids = repo.mark_summary_declined(
        bank=bank,
        team_id=scope_team_id,
        canonical_user_id=scope_user_id,
        expected_hashes=expected_hashes,
        review_job_id=review_job_id,
    )
    if declined_ids:
        logger.warning(
            "Fact summary job left facts unsummarized; marked declined for current version. "
            "event=fact_summary_declined bank=%s review_job_id=%s status=%s memory_ids=%s",
            bank,
            review_job_id,
            status,
            declined_ids,
        )


@tool
def resolve_memory_review_job(
    review_job_id: str, status: str = "completed", error_text: str = ""
) -> str:
    """
    Record the outcome of one memory review job for this role: completed, skipped, or failed.

    A queued job (claim_owner_agent_id is null) is claimed for you here, so a
    job your task supplied needs no separate claim step. A job already claimed
    by another worker is refused.

    Only jobs made for the person this task works for can be resolved.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    store = agent.stores.memory_review_store
    if store is None:
        return json.dumps({"error": "Memory review store not initialized"})
    normalized_status = str(status or "completed").strip().lower()
    if normalized_status not in _REVIEW_JOB_STATUSES:
        return json.dumps(
            {
                "error": f"Unknown memory review job status: {status}",
                "allowed_statuses": list(_REVIEW_JOB_STATUSES),
            }
        )
    try:
        job, refusal = _claimed_review_job(agent, store, review_job_id)
        if refusal is not None:
            return json.dumps(refusal)
        _finish_review_job(agent, store, review_job_id, normalized_status, error_text)
        _mark_reviewed_turns(agent, job, review_job_id, normalized_status)
        _mark_reviewed_fact_summaries(agent, job, review_job_id, normalized_status)
        updated = store.get_review_job(review_job_id)
        return json.dumps(
            {
                "review_job_id": review_job_id,
                "status": getattr(updated, "status", normalized_status),
                "owner_team_id": job.owner_team_id,
                "owner_named_agent_type": job.owner_named_agent_type,
            },
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


PROVIDER = ToolProvider(name="memory", tools=(memory, topic_tags, resolve_memory_review_job))

__all__ = [
    "MEMORY_ACTIONS",
    "PROVIDER",
    "TOPIC_TAGS_ACTIONS",
    "memory",
    "resolve_memory_review_job",
    "topic_tags",
]

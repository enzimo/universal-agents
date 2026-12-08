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
    FACT_SUMMARY_REVIEW_KIND,
    expected_fact_summary_hashes,
    fact_summary_conversation_id,
    handle_failed_memory_review_job,
)
from custom_agents.pinned_memory_runtime import PINNED_MEMORY_BANKS, PinnedMemoryCommand
from custom_messages.enums import ChangeRefusal
from custom_tools.action_inputs import actions, input_problem
from custom_tools.provider_contract import ToolProvider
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

MemoryAction = Literal["list", "create", "replace", "delete", "undo", "summarize"]
MemoryBank = Literal["coremem", "usermem"]
MemorySort = Literal["memory_id", "newest", "valid_from_utc", "invalid_after_utc"]
TopicTagsAction = Literal["list", "tag_thread", "tag_turn", "untag", "find"]

_FACT_DETAILS = ("tags", "valid_from_utc", "invalid_after_utc", "metadata")
MEMORY_ACTIONS = actions(
    list=((), ("start", "end", "sort")),
    create=(("fact_text",), _FACT_DETAILS),
    replace=(("memory_id", "record_digest"), ("fact_text", *_FACT_DETAILS)),
    delete=(("memory_id", "record_digest"), ()),
    undo=(("event_id",), ()),
    summarize=(("memory_id", "record_digest", "summary_text"), ()),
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
    else:
        message = (
            f"{bank} #{memory_id} changed after you read it, so nothing was changed. List {bank} again and, "
            "if the change is still right, send it with the fact's current record_digest."
        )
    return _memory_error(ChangeRefusal.CHANGED_SINCE_READ.value, message)


def _refused_by_ledger(bank: str, memory_id: Optional[int], refused: ChangeRefused) -> dict[str, Any]:
    """The failed result of a change the change ledger refused: its reason, message, case id and brief."""

    message = refused.message
    details = refused.details
    if refused.reason is ChangeRefusal.RECORD_BUSY:
        from custom_agents.record_busy_enrichment import enrich_record_busy_details

        details = enrich_record_busy_details(get_agent_ref(), refused.details)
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
    store = getattr(agent, "_memory_review_store", None)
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
) -> str | dict[str, Any]:
    """Read and change pinned memory facts: the team's (coremem) or the person's (usermem).

    coremem holds facts every team member sees; usermem holds durable facts
    about the person this task works for. Each fact has a numeric memory_id
    and a record_digest naming its current version; each change returns an
    event_id that undo reverses. A deleted fact's number is reused by the
    next new fact.

    Actions:
    - `list`: active facts; `start` and `end` pick rows (1 to 50 default), `sort` orders them.
    - `create`: add one fact (`fact_text`), optionally with `tags`, `valid_from_utc`, `invalid_after_utc`
      and `metadata`.
    - `replace`: change `memory_id`: any of `fact_text`, `tags`, `valid_from_utc`, `invalid_after_utc`
      (`"never"` clears expiry) and `metadata`. Needs `record_digest`.
    - `delete`: remove `memory_id`. Needs `record_digest`.
    - `undo`: reverse a create, replace, delete or expiry by `event_id` while the fact is still as that change left it.
    - `summarize`: memory review `fact_summary` jobs only; store `summary_text` for `memory_id`; the fact itself is unchanged. Needs `record_digest`.

    `record_digest` comes from `list`, `read_memory_facts`, or your own create or replace; facts in your
    instructions carry none, so read or list first. If the fact changed since you read it (edited, or
    deleted and its number reused), the call is refused with `changed_since_read` and nothing changes:
    read or list again and decide with the current fact.

    While this request runs, another of the person's requests, their scheduled jobs, Settings, or for
    coremem another team member may change a fact. Your next change to that fact is refused once with
    `change_conflict`, `case_id` and `brief` (who changed which of fact_text, tags, metadata,
    valid_from_utc, invalid_after_utc and when, current and planned values). After that you may change
    only untouched fields; changing the same fields or deleting is refused with `needs_person_decision`:
    leave the fact as is and tell the person in your reply what changed and what you planned. Creating
    is never refused this way.

    Args:
        action: What to do; see Actions.
        bank: coremem (team) or usermem (this person).
        memory_id: Fact to replace, delete or summarize.
        record_digest: Fact's record_digest as read (replace, delete, summarize).
        fact_text: Fact, as one durable statement.
        summary_text: Summary text (`fact_summary` review jobs only).
        tags: Topic tags for the fact.
        valid_from_utc: Start time, ISO 8601 UTC.
        invalid_after_utc: Expiry time, ISO 8601 UTC ("never" with replace clears it).
        metadata: Structured details for the fact.
        event_id: Change to undo, from an earlier result.
        start: First row to list, from 1.
        end: Last row to list.
        sort: Row order for list.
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
    rows = store.tag_thread_with_tags(
        conversation_id=inputs["conversation_id"], tags=normalize_topic_tags(inputs["tags"]),
        team_id=getattr(agent, "team_id", None), canonical_user_id=person,
        source="agent_tool", created_by_agent_id=getattr(agent, "id", None),
    )
    return {"conversation_id": inputs["conversation_id"], "tags": rows}


def _tag_turn(agent: Any, person: Optional[str], **inputs: Any) -> dict[str, Any]:
    store = _conversation_store_for_agent(agent)
    turn_index = int(inputs["turn_index"])
    rows = [
        store.tag_turn(
            conversation_id=inputs["conversation_id"],
            turn_index=turn_index,
            tag=tag,
            team_id=getattr(agent, "team_id", None),
            canonical_user_id=person,
            source="agent_tool",
            created_by_agent_id=getattr(agent, "id", None),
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
    conversation_store = getattr(agent, "_conversation_store", None)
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
    repo = getattr(agent, "_pinned_memory_repository", None)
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
    store = getattr(agent, "_memory_review_store", None)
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

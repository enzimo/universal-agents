"""Marking a person's memories as sensitive, and telling the person about it.

Both kinds of personal memory carry the same mark (``ua_kernel.memory_sensitivity``):
facts in usermem and Dream topics. They meet here, because Dream sorts topics
without a model and so cannot judge them, and because people have no controls
for topics: an agent proposes the mark, and the person answers in chat or, for
facts, in Settings.

- **Who marks.** MemReviewAgent reviews what has no mark yet on each of the
  person's hourly runs (``scheduled_runtime.prepare_memory_review_schedule``
  counts it). Any agent with the ``memory_marks`` tool may mark for the person
  it works for. A mark is stored as the person's own choice only when the team
  lead records what the person said in the request it is answering.
- **Outside content cannot make anything ordinary.** A page or email could say
  "this is not sensitive", so a task that read outside content may mark nothing
  ``ordinary``, and the topic store refuses it for topics built from such content
  (``DreamTopicRepository.set_topic_sensitivity``). Agents never turn
  ``sensitive`` into ``ordinary`` at all (``ua_kernel.memory_sensitivity``).
- **The person is told** in their own Inbox, which nobody else reads, about
  everything an agent marked sensitive. What they were told is stored with each
  memory, so a notice that could not be stored is sent by a later run, and
  nothing is told twice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import logging
from typing import Any, Optional

from custom_agents.pinned_memory_runtime import PinnedMemoryRequestContext, PinnedMemoryService
from custom_messages.contracts.access_v2 import AccessNoticeKind
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from runtime_settings.memory_config import (
    bank_agent_write_tools_enabled,
    dream_consolidation_enabled,
    memory_bank_settings,
)
from storage.change_ledger import ChangeRefused
from storage.pinned_memory_repository import (
    USERMEM_BANK,
    PinnedMemoryConflictError,
    PinnedMemoryInputError,
    PinnedMemoryNotFoundError,
    pinned_memory_record_digest,
)
from ua_kernel.context_profile_constants import TEAM_LEAD_AGENT_TYPE
from ua_kernel.memory_sensitivity import (
    SENSITIVE,
    SENSITIVITY_MARKS,
    SET_BY_AGENT,
    SET_BY_PERSON,
    PersonChoseMarkError,
)

logger = logging.getLogger(__name__)

# How many memories one list shows and one call marks; a backlog takes several calls.
MAX_MARKS = 40
_SHOWN_TEXT_CHARS = 240
_NOTICE_TEXT_CHARS = 160
# Below AccessNoticeV1's 4,000 characters, with room for the closing explanation.
_NOTICE_LIST_CHARS = 3_200
NOTICE_PREFIX = "memory_marks"


@dataclass(frozen=True)
class PersonMemories:
    """One person's facts and topics, with the marks they carry."""

    facts: tuple[Any, ...]
    topics: tuple[Any, ...]
    facts_can_be_marked: bool = True

    def can_be_reviewed(self, memory: Any) -> bool:
        """Whether an agent still has to review it, and can.

        Only the person can call a topic with outside content ordinary, and a team can keep agents from
        writing personal facts (``agent_write_tools_enabled``). Both would otherwise stay on the list for good.
        """

        if memory.sensitivity is not None:
            return False
        return not memory.external_content_tainted if hasattr(memory, "topic_id") else self.facts_can_be_marked

    @property
    def unreviewed(self) -> int:
        return sum(1 for memory in (*self.facts, *self.topics) if self.can_be_reviewed(memory))


def _usermem_enabled(agent: Any) -> bool:
    return bool(memory_bank_settings(getattr(agent, "memory_config", None), USERMEM_BANK).get("enabled", True))


def _can_access_dream_marks(agent: Any) -> bool:
    return (
        getattr(agent, "named_agent_type", None) in {TEAM_LEAD_AGENT_TYPE, MEM_REVIEW_AGENT_TYPE}
        and dream_consolidation_enabled(getattr(agent, "memory_config", None))
    )


def load_memories(agent: Any, person_id: str) -> PersonMemories:
    stores = agent.stores
    usermem_on = _usermem_enabled(agent)
    facts = (
        stores.pinned_memory_repository.list_usermem(canonical_user_id=person_id)
        if usermem_on and stores.pinned_memory_repository
        else ()
    )
    topics = (
        stores.dream_topic_repository.list_topics(
            team_id=str(agent.team_id or ""), owner_scope_key=person_id, limit=500, order_by="recent"
        )
        if _can_access_dream_marks(agent) and getattr(stores, "dream_topic_repository", None) is not None
        else ()
    )
    return PersonMemories(
        tuple(facts),
        tuple(topics),
        usermem_on and bank_agent_write_tools_enabled(getattr(agent, "memory_config", None), USERMEM_BANK),
    )


def _short(text: Any, limit: int) -> str:
    line = " ".join(str(text or "").split())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _topic_decisions(agent: Any, person_id: str, topic_ids: Sequence[str]) -> Mapping[str, Sequence[Any]]:
    if not topic_ids:
        return {}
    return agent.stores.dream_topic_repository.list_active_decisions_for_topics(
        team_id=str(agent.team_id or ""), owner_scope_key=person_id, topic_ids=list(topic_ids)
    )


def list_marks(agent: Any, person_id: str) -> dict[str, Any]:
    """What can be marked: memories to review first, then the other unmarked ones, the agents' marks, the person's."""

    memories = load_memories(agent, person_id)

    def order(item: Any) -> int:
        if memories.can_be_reviewed(item):
            return 0
        return {None: 1, SET_BY_AGENT: 2}.get(item.sensitivity_set_by, 3)

    facts = sorted(memories.facts, key=order)[:MAX_MARKS]
    topics = sorted(memories.topics, key=order)[:MAX_MARKS]
    decisions = _topic_decisions(agent, person_id, [topic.topic_id for topic in topics])
    return {
        "ok": True,
        "to_review": memories.unreviewed,
        "facts": [
            {
                "memory_id": fact.memory_id,
                "record_digest": pinned_memory_record_digest(fact),
                "text": _short(fact.fact_text, _SHOWN_TEXT_CHARS),
                "sensitivity": fact.sensitivity,
                "marked_by": fact.sensitivity_set_by,
            }
            for fact in facts
        ],
        "topics": [
            {
                "topic_id": topic.topic_id,
                "title": _short(topic.title, _SHOWN_TEXT_CHARS),
                # As on recall cards, a topic with outside content shows its title only.
                **(
                    {}
                    if topic.external_content_tainted
                    else {
                        "decisions": [
                            _short(item.decision_text, _SHOWN_TEXT_CHARS)
                            for item in decisions.get(topic.topic_id, ())
                            if not item.external_content_tainted
                        ][:5],
                        "open_loops": [_short(loop, _SHOWN_TEXT_CHARS) for loop in topic.open_loops[:3]],
                    }
                ),
                "sensitivity": topic.sensitivity,
                "marked_by": topic.sensitivity_set_by,
                "contains_outside_content": topic.external_content_tainted,
            }
            for topic in topics
        ],
        "more": max(0, len(memories.facts) - len(facts)) + max(0, len(memories.topics) - len(topics)),
    }


def _single_mark_problem(mark: Any) -> Optional[str]:
    if not isinstance(mark, Mapping):
        return "Each entry of marks must be an object."
    is_fact, is_topic = "memory_id" in mark, "topic_id" in mark
    if is_fact == is_topic:
        return "Each entry names either a memory_id or a topic_id."
    if is_fact:
        memory_id = mark["memory_id"]
        if isinstance(memory_id, bool) or not isinstance(memory_id, int) or memory_id <= 0:
            return "memory_id must be a positive integer."
        if not str(mark.get("record_digest") or "").strip():
            return f"Marking fact {memory_id} needs its record_digest."
    elif not isinstance(mark["topic_id"], str) or not mark["topic_id"].strip():
        return "topic_id must be a non-empty string."
    if mark.get("sensitivity") not in SENSITIVITY_MARKS:
        return f"sensitivity must be {' or '.join(SENSITIVITY_MARKS)}."
    return None


def marks_problem(marks: Any) -> Optional[str]:
    """Why ``marks`` cannot be read, or None."""

    if not isinstance(marks, list) or not marks:
        return "marks must be a list with at least one entry."
    if len(marks) > MAX_MARKS:
        return f"Mark at most {MAX_MARKS} memories in one call."
    for mark in marks:
        if (problem := _single_mark_problem(mark)) is not None:
            return problem
    return None


def apply_marks(
    agent: Any,
    person_id: str,
    marks: Sequence[Mapping[str, Any]],
    *,
    service: PinnedMemoryService,
    context: PinnedMemoryRequestContext,
    from_person: bool,
) -> dict[str, Any]:
    """Set each mark on its own, so one refusal does not stop the others; reports every result."""

    results = []
    for mark in marks:
        name = {key: mark[key] for key in ("memory_id", "topic_id") if key in mark}
        try:
            outcome = (
                _mark_fact(agent, service, context, mark, from_person=from_person)
                if "memory_id" in mark
                else _mark_topic(agent, person_id, mark, from_person=from_person)
            )
            results.append({**name, "ok": True, **outcome})
        except (PersonChoseMarkError, PinnedMemoryInputError, PinnedMemoryNotFoundError) as refused:
            results.append({**name, "ok": False, "reason": str(refused)})
        except PinnedMemoryConflictError as refused:
            results.append({**name, "ok": False, "error_code": "changed_since_read", "reason": str(refused)})
        except ChangeRefused as refused:
            results.append({**name, "ok": False, "error_code": refused.reason.value, "reason": str(refused)})
    marked = sum(1 for result in results if result["ok"])
    logger.info(
        "Marked personal memories. event=memory_marks_applied person=%s marked=%s refused=%s from_person=%s agent_id=%s",
        person_id, marked, len(results) - marked, from_person, getattr(agent, "id", None),
    )
    return {"ok": marked == len(results), "marked": marked, "results": results}


def _mark_fact(
    agent: Any,
    service: PinnedMemoryService,
    context: PinnedMemoryRequestContext,
    mark: Mapping[str, Any],
    *,
    from_person: bool,
) -> dict[str, Any]:
    if not _usermem_enabled(agent):
        raise PinnedMemoryInputError("Personal memory (usermem) is disabled.")
    result = service.replace(
        bank=USERMEM_BANK,
        context=context,
        memory_id=int(mark["memory_id"]),
        sensitivity=str(mark["sensitivity"]),
        mark_from_person=from_person,
        expected_record_digest=str(mark["record_digest"]),
    )
    return {"sensitivity": result["fact"]["sensitivity"], "record_digest": result["fact"]["record_digest"]}


def _mark_topic(agent: Any, person_id: str, mark: Mapping[str, Any], *, from_person: bool) -> dict[str, Any]:
    if not _can_access_dream_marks(agent):
        raise PinnedMemoryInputError("Personal topic marks are not available for this agent or configuration.")
    repository = getattr(agent.stores, "dream_topic_repository", None)
    topic = (
        repository.set_topic_sensitivity(
            team_id=str(agent.team_id or ""),
            owner_scope_key=person_id,
            topic_id=str(mark["topic_id"]).strip(),
            sensitivity=str(mark["sensitivity"]),
            set_by=SET_BY_PERSON if from_person else SET_BY_AGENT,
        )
        if repository is not None
        else None
    )
    if topic is None:
        raise PinnedMemoryNotFoundError(f"Topic {mark['topic_id']} was not found.")
    return {"sensitivity": topic.sensitivity}


def tell_person_about_marks(agent: Any, person_id: str) -> int:
    """Send the person one Inbox notice about what agents marked sensitive since the last one; how many it lists.

    Never raises: a mark already protects the memory, and the next run tries again.
    """

    from custom_agents.access_runtime import send_runtime_notice_once

    try:
        memories = load_memories(agent, person_id)
        facts = [fact for fact in memories.facts if _untold(fact)]
        topics = [topic for topic in memories.topics if _untold(topic)]
        lines = [(f"- Memory #{fact.memory_id}: {_short(fact.fact_text, _NOTICE_TEXT_CHARS)}", fact, None) for fact in facts]
        lines += [(f"- Topic: {_short(topic.title, _NOTICE_TEXT_CHARS)}", None, topic) for topic in topics]
        # What does not fit is told in the next notice.
        listed, room = [], _NOTICE_LIST_CHARS
        for line in lines:
            if len(line[0]) + 1 > room:
                break
            room -= len(line[0]) + 1
            listed.append(line)
        if not listed:
            return 0
        fact_ids = [fact.fact_uuid for _, fact, _ in listed if fact is not None]
        topic_ids = [topic.topic_id for _, _, topic in listed if topic is not None]
        # The versions make marking the same memory again, after the person changed it, a new notice.
        identity = "\n".join(
            [person_id, *(f"{fact.fact_uuid}:{fact.updated_at_utc}" for _, fact, _ in listed if fact is not None),
             *(f"{topic.topic_id}:{topic.updated_at_utc}" for _, _, topic in listed if topic is not None)]
        )
        one = len(listed) == 1
        send_runtime_notice_once(
            agent,
            notice_id=f"{NOTICE_PREFIX}:{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:32]}",
            kind=AccessNoticeKind.MEMORIES_MARKED_SENSITIVE,
            person_id=person_id,
            title="Your agents marked a memory as sensitive" if one else f"Your agents marked {len(listed)} memories as sensitive",
            summary=(
                "Your agents will not mention "
                + ("this" if one else "these")
                + " where other people can read the reply. They still act on "
                + ("it" if one else "them")
                + ", for example by respecting an allergy.\n"
                + "\n".join(line for line, _, _ in listed)
                + "\n\nIf that is right, you need to do nothing. To change a memory, open Settings → Memories or send "
                "/usermem mark <number> ordinary. To change a topic, or to name something else that should stay "
                "private, tell your team lead."
            ),
            raise_on_error=True,
        )
        if fact_ids:
            agent.stores.pinned_memory_repository.mark_sensitivity_told(canonical_user_id=person_id, fact_uuids=fact_ids)
        if topic_ids:
            agent.stores.dream_topic_repository.mark_topic_sensitivity_told(
                team_id=str(agent.team_id or ""), owner_scope_key=person_id, topic_ids=topic_ids
            )
        return len(listed)
    except Exception:  # noqa: BLE001 - see docstring
        logger.exception(
            "Could not tell a person which memories were marked sensitive; a later run tries again. "
            "event=memory_marks_notice_failed person=%s", person_id,
        )
        return 0


def _untold(memory: Any) -> bool:
    return (
        memory.sensitivity == SENSITIVE
        and memory.sensitivity_set_by == SET_BY_AGENT
        and memory.sensitivity_told_at_utc is None
    )


def review_marks_instruction(agent: Any, person_id: str) -> str:
    """What a person's memory review run is asked to do about memories without a mark; "" when there are none."""

    try:
        count = load_memories(agent, person_id).unreviewed
    except Exception:  # noqa: BLE001 - the run's other work goes on, and the next run counts again
        logger.exception("Could not count memories without a mark. event=memory_marks_count_failed person=%s", person_id)
        return ""
    if not count:
        return ""
    return (
        f"Memories without a sensitivity mark: {count}. After the review jobs (also when there are none), call "
        'memory_marks(action="list"), mark every one that has no mark with memory_marks(action="mark", ...) as '
        "your role's \"Sensitive memories\" section says, and repeat until the list's to_review is 0 or no longer falls.\n"
    )


__all__ = [
    "MAX_MARKS",
    "apply_marks",
    "list_marks",
    "load_memories",
    "marks_problem",
    "review_marks_instruction",
    "tell_person_about_marks",
]

"""Marking a person's memories as sensitive, and telling the person about it.

All three kinds of personal memory carry the same mark (``ua_kernel.memory_sensitivity``):
facts in usermem, Dream topics and personal knowledge pages. They meet here, because
Dream sorts topics without a model and so cannot judge them, and because people have
no controls for topics: an agent proposes the mark, and the person answers in chat or,
for facts and pages, in Settings and on the page.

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
from datetime import datetime, timezone
import hashlib
import logging
from typing import Any, Optional

from custom_agents.pinned_memory_runtime import PinnedMemoryRequestContext, PinnedMemoryService
from access_control.identity import IdentityRejected
from custom_agents.access_runtime import runtime_access, task_access
from custom_messages.contracts.access_v2 import AccessLevel, AccessNoticeKind, TargetKind, TargetRefV1
from custom_messages.records.knowledge import CODE_CONFLICT, KnowledgeError, PageKey, PersonalPageMark
from runtime_settings.knowledge import knowledge_settings
from runtime_settings.memory_config import bank_agent_write_tools_enabled
from storage.change_ledger import ChangeRefused
from storage.pinned_memory_repository import (
    USERMEM_BANK,
    PinnedMemoryConflictError,
    PinnedMemoryInputError,
    PinnedMemoryNotFoundError,
    pinned_memory_record_digest,
)
from ua_kernel.knowledge.vocabulary import KnowledgeSpace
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
_SHOWN_PAGE_CHARS = 600
_NOTICE_TEXT_CHARS = 160
# Below AccessNoticeV1's 4,000 characters, with room for the closing explanation.
_NOTICE_LIST_CHARS = 3_200
NOTICE_PREFIX = "memory_marks"
# How one entry of ``marks`` names its memory.
_NAMES = ("memory_id", "topic_id", "page")
_PERSONAL_PREFIX = f"{KnowledgeSpace.PERSONAL.value}/"
_KNOWLEDGE_TARGET = TargetRefV1(kind=TargetKind.TOOL, id="fn:knowledge")


@dataclass(frozen=True)
class PersonMemories:
    """One person's facts and topics, with the marks they carry."""

    facts: tuple[Any, ...]
    topics: tuple[Any, ...]
    pages: tuple[PersonalPageMark, ...] = ()
    facts_can_be_marked: bool = True

    def can_be_reviewed(self, memory: Any) -> bool:
        """Whether an agent still has to review it, and can.

        Only the person can call a topic with outside content ordinary, and a team can keep agents from
        writing personal facts (``agent_write_tools_enabled``). Both would otherwise stay on the list for good.
        """

        if memory.sensitivity is not None:
            return False
        if isinstance(memory, PersonalPageMark):
            return True
        return not memory.external_content_tainted if hasattr(memory, "topic_id") else self.facts_can_be_marked

    @property
    def unreviewed(self) -> int:
        return sum(1 for memory in (*self.facts, *self.topics, *self.pages) if self.can_be_reviewed(memory))


def may_use_pages(agent: Any, level: AccessLevel) -> bool:
    """Whether the agent and its person may use the knowledge base now, without spending a one-time grant.

    ``memory_marks`` belongs to ``fn:memory``, so a block on the knowledge base must still hold for its
    pages. A check that cannot be made counts as no access.
    """

    try:
        access = runtime_access(agent)
        if access.service is None:
            return True  # authorization off
        principal, person, _task_id = task_access(agent, access)
        return person is not None and all(
            access.service.holds(
                who, _KNOWLEDGE_TARGET, level, task_id=principal.work_id, person_id=person.person_id,
                agent_type=principal.agent_type, include_one_time=False,
            )
            for who in (person, principal)
        )
    except (IdentityRejected, RuntimeError, ValueError) as error:
        logger.warning(
            "Could not check access to knowledge pages, so their marks are left out. "
            "event=memory_marks_pages_unchecked agent_id=%s reason=%s", getattr(agent, "id", None), error,
        )
        return False


def load_memories(agent: Any, person_id: str, *, with_pages: bool = True) -> PersonMemories:
    stores = agent.stores
    facts = stores.pinned_memory_repository.list_usermem(canonical_user_id=person_id) if stores.pinned_memory_repository else ()
    topics = (
        stores.dream_topic_repository.list_topics(
            team_id=str(agent.team_id or ""), owner_scope_key=person_id, limit=500, order_by="recent"
        )
        if getattr(stores, "dream_topic_repository", None) is not None
        else ()
    )
    pages_store = _pages_store(agent)
    pages = (
        pages_store.list_personal_page_marks(team_id=str(agent.team_id or ""), owner_person_id=person_id)
        if pages_store is not None and with_pages
        else ()
    )
    return PersonMemories(
        tuple(facts), tuple(topics), tuple(pages),
        bank_agent_write_tools_enabled(getattr(agent, "memory_config", None), USERMEM_BANK),
    )


def _pages_store(agent: Any) -> Any:
    """The knowledge store, or None while the knowledge base is off (its pages then reach no prompt)."""

    if not knowledge_settings(getattr(agent, "knowledge_config", None)).enabled:
        return None
    return getattr(agent.stores, "knowledge_repository", None)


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

    memories = load_memories(agent, person_id, with_pages=may_use_pages(agent, AccessLevel.READ))

    def order(item: Any) -> int:
        if memories.can_be_reviewed(item):
            return 0
        return {None: 1, SET_BY_AGENT: 2}.get(item.sensitivity_set_by, 3)

    facts = sorted(memories.facts, key=order)[:MAX_MARKS]
    topics = sorted(memories.topics, key=order)[:MAX_MARKS]
    pages = sorted(memories.pages, key=order)[:MAX_MARKS]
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
        "pages": [
            {
                "page": page.reference(),
                "record_digest": page.record_digest,
                "title": _short(page.title, _SHOWN_TEXT_CHARS),
                "summary": _short(page.summary, _SHOWN_TEXT_CHARS),
                "topic_path": page.topic_path,
                "tags": list(page.tags),
                "text": _short(page.excerpt, _SHOWN_PAGE_CHARS),
                "notes": [_short(note, _SHOWN_TEXT_CHARS) for note in page.open_notes],
                # There is more than this to read before calling the page ordinary.
                "shortened": page.shortened or any(
                    len(text) > _SHOWN_TEXT_CHARS for text in (page.title, page.summary, *page.open_notes)
                ),
                "sensitivity": page.sensitivity,
                "marked_by": page.sensitivity_set_by,
            }
            for page in pages
        ],
        "more": sum(
            len(every) - len(shown)
            for every, shown in ((memories.facts, facts), (memories.topics, topics), (memories.pages, pages))
        ),
    }


def marks_problem(marks: Any) -> Optional[str]:
    """Why ``marks`` cannot be read, or None."""

    if not isinstance(marks, list) or not marks:
        return "marks must be a list with at least one entry."
    if len(marks) > MAX_MARKS:
        return f"Mark at most {MAX_MARKS} memories in one call."
    for mark in marks:
        if not isinstance(mark, Mapping):
            return "Each entry of marks must be an object."
        is_fact, is_page = "memory_id" in mark, "page" in mark
        if sum(name in mark for name in _NAMES) != 1:
            return "Each entry names one memory_id, topic_id or page."
        if is_fact and (isinstance(mark["memory_id"], bool) or not isinstance(mark["memory_id"], int) or mark["memory_id"] <= 0):
            return "memory_id must be a positive integer."
        if is_fact and not str(mark.get("record_digest") or "").strip():
            return f"Marking fact {mark['memory_id']} needs its record_digest."
        if is_page and not str(mark["page"] or "").startswith(_PERSONAL_PREFIX):
            return f"page must name a personal page, such as {_PERSONAL_PREFIX}travel. Team pages have no mark."
        if is_page and not str(mark.get("record_digest") or "").strip():
            return f"Marking {mark['page']} needs its record_digest."
        if mark.get("sensitivity") not in SENSITIVITY_MARKS:
            return f"sensitivity must be {' or '.join(SENSITIVITY_MARKS)}."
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
        name = {key: mark[key] for key in _NAMES if key in mark}
        try:
            if "memory_id" in mark:
                outcome = _mark_fact(service, context, mark, from_person=from_person)
            elif "page" in mark:
                outcome = _mark_page(agent, person_id, mark, from_person=from_person)
            else:
                outcome = _mark_topic(agent, person_id, mark, from_person=from_person)
            results.append({**name, "ok": True, **outcome})
        except KnowledgeError as refused:
            code = {"error_code": "changed_since_read"} if refused.code == CODE_CONFLICT else {}
            results.append({**name, "ok": False, **code, "reason": str(refused)})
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
    service: PinnedMemoryService, context: PinnedMemoryRequestContext, mark: Mapping[str, Any], *, from_person: bool
) -> dict[str, Any]:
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
    repository = getattr(agent.stores, "dream_topic_repository", None)
    topic = (
        repository.set_topic_sensitivity(
            team_id=str(agent.team_id or ""),
            owner_scope_key=person_id,
            topic_id=str(mark["topic_id"]),
            sensitivity=str(mark["sensitivity"]),
            set_by=SET_BY_PERSON if from_person else SET_BY_AGENT,
        )
        if repository is not None
        else None
    )
    if topic is None:
        raise PinnedMemoryNotFoundError(f"Topic {mark['topic_id']} was not found.")
    return {"sensitivity": topic.sensitivity}


def _mark_page(agent: Any, person_id: str, mark: Mapping[str, Any], *, from_person: bool) -> dict[str, Any]:
    repository = _pages_store(agent)
    if repository is not None and not may_use_pages(agent, AccessLevel.WRITE):
        raise PinnedMemoryNotFoundError("You have no access to knowledge pages in this work, so you cannot mark them.")
    if repository is None:
        raise PinnedMemoryNotFoundError("The knowledge base is turned off, so there are no pages to mark.")
    slug = str(mark["page"]).removeprefix(_PERSONAL_PREFIX)
    page = repository.set_page_sensitivity(
        PageKey(str(agent.team_id or ""), KnowledgeSpace.PERSONAL, person_id, slug),
        str(mark["sensitivity"]),
        set_by=SET_BY_PERSON if from_person else SET_BY_AGENT,
        record_digest=str(mark["record_digest"]),
        now=datetime.now(timezone.utc),
    )
    return {"sensitivity": page.sensitivity}


def tell_person_about_marks(agent: Any, person_id: str) -> int:
    """Send the person one Inbox notice about what agents marked sensitive since the last one; how many it lists.

    Never raises: a mark already protects the memory, and the next run tries again.
    """

    from custom_agents.access_runtime import send_runtime_notice_once

    try:
        memories = load_memories(agent, person_id)
        facts = [fact for fact in memories.facts if _untold(fact)]
        topics = [topic for topic in memories.topics if _untold(topic)]
        pages = [page for page in memories.pages if _untold(page)]
        lines = [(f"- Memory #{fact.memory_id}: {_short(fact.fact_text, _NOTICE_TEXT_CHARS)}", fact.fact_uuid, fact) for fact in facts]
        lines += [(f"- Topic: {_short(topic.title, _NOTICE_TEXT_CHARS)}", topic.topic_id, topic) for topic in topics]
        lines += [(f"- Page: {_short(page.title, _NOTICE_TEXT_CHARS)}", page.page_id, page) for page in pages]
        # What does not fit is told in the next notice.
        listed, room = [], _NOTICE_LIST_CHARS
        for line in lines:
            if len(line[0]) + 1 > room:
                break
            room -= len(line[0]) + 1
            listed.append(line)
        if not listed:
            return 0
        told = {memory_id for _, memory_id, _ in listed}
        fact_ids = [fact.fact_uuid for fact in facts if fact.fact_uuid in told]
        topic_ids = [topic.topic_id for topic in topics if topic.topic_id in told]
        page_ids = [page.page_id for page in pages if page.page_id in told]
        # The versions make marking the same memory again, after the person changed it, a new notice.
        identity = "\n".join([person_id, *(_notice_identity(memory_id, memory) for _, memory_id, memory in listed)])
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
                "/usermem mark <number> ordinary. To change a page, open it in Knowledge. To change a topic, or to "
                "name something else that should stay private, tell your team lead."
            ),
            raise_on_error=True,
        )
        if fact_ids:
            agent.stores.pinned_memory_repository.mark_sensitivity_told(canonical_user_id=person_id, fact_uuids=fact_ids)
        if topic_ids:
            agent.stores.dream_topic_repository.mark_topic_sensitivity_told(
                team_id=str(agent.team_id or ""), owner_scope_key=person_id, topic_ids=topic_ids
            )
        if page_ids:
            agent.stores.knowledge_repository.mark_page_sensitivity_told(
                team_id=str(agent.team_id or ""), owner_person_id=person_id, page_ids=page_ids
            )
        return len(listed)
    except Exception:  # noqa: BLE001 - see docstring
        logger.exception(
            "Could not tell a person which memories were marked sensitive; a later run tries again. "
            "event=memory_marks_notice_failed person=%s", person_id,
        )
        return 0


def _notice_identity(memory_id: str, memory: Any) -> str:
    # A page an agent may mark again has a new text or a new note, and so a new digest.
    version = memory.record_digest if isinstance(memory, PersonalPageMark) else memory.updated_at_utc
    return f"{memory_id}:{version}"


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

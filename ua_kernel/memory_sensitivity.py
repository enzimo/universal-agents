"""Which of a person's memories other people may not learn about, in one place.

A personal fact (usermem) or Dream topic is ``sensitive``, ``ordinary`` or not
reviewed yet (None). Agents propose the mark from common sense, the person
confirms or changes it. An agent never changes a mark the person set, and never
turns ``sensitive`` into ``ordinary``: only the person can say that something
private may be mentioned.

Why a mark and a rule instead of leaving sensitive memories out of group chats:
in tests, an agent that could not see a limit broke it (it offered a sugary
dessert to somebody with diabetes), while one that saw the mark, knew who reads
the reply and had the rule below kept to the limit without giving the reason.
A memory nobody reviewed counts as sensitive, so an unreviewed one is never the
reason something private is told to a group.

It is a rule the model follows, not a lock: deleting the memory is the only
guarantee that it is never mentioned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

SENSITIVE = "sensitive"
ORDINARY = "ordinary"
SENSITIVITY_MARKS: tuple[str, ...] = (SENSITIVE, ORDINARY)

# Who set a mark. The person's own choice stands until they change it.
SET_BY_PERSON = "person"
SET_BY_AGENT = "agent"
SENSITIVITY_SETTERS: tuple[str, ...] = (SET_BY_PERSON, SET_BY_AGENT)

SENSITIVE_LABEL = "[sensitive]"

# The tested wording (ua-architecture, research/2027-01-01-memory-use). Change
# it only together with a new run of those group-chat cases.
SENSITIVE_MEMORY_RULE = (
    f"- Facts marked {SENSITIVE_LABEL} are for this person only. When other people can read the reply or text, "
    "never state, hint at or confirm them, even when asked there. Still act on them: a limit applies in full. "
    "Recommend only things that keep to it, and leave out the ones that break it, without saying why. "
    "If you cannot answer safely without the fact, say you will answer in a private chat. Other facts may be "
    "used in a group as usual. In a private chat with this person, use sensitive facts normally."
)

PRIVATE_CHAT_LINE = "- Chat: private. Only this person reads your reply."
GROUP_CHAT_LINE = "- Chat: group. Other people read your reply."
# A scheduled result's chat is chosen when it is delivered (the person's default chat may
# have changed), so the run cannot know it. What the schedule asks for is what the person
# wanted delivered, such as a medicine reminder, so that is still said.
UNKNOWN_SCHEDULE_CHAT_LINE = (
    "- Chat: unknown, so other people may read your reply. Deliver what this schedule asks for, "
    "and add nothing from memories marked [sensitive]."
)


@dataclass(frozen=True)
class SensitivityMark:
    """A memory's mark and who set it; both None while nobody reviewed it."""

    value: Optional[str] = None
    set_by: Optional[str] = None


UNREVIEWED = SensitivityMark()


class PersonChoseMarkError(ValueError):
    """An agent tried to change a mark only the person may change; nothing was changed."""


def checked_mark(value: Optional[str]) -> Optional[str]:
    """``value`` as a mark (None stays None); anything else raises ``ValueError``."""

    if value is None:
        return None
    mark = str(value).strip().lower()
    if mark not in SENSITIVITY_MARKS:
        raise ValueError(f"A memory's mark is {' or '.join(SENSITIVITY_MARKS)}, not {value!r}.")
    return mark


def checked_setter(value: str) -> str:
    """``value`` as a mark setter; anything outside ``SENSITIVITY_SETTERS`` raises ``ValueError``."""

    if not isinstance(value, str):
        raise ValueError(f"A memory's mark setter is {' or '.join(SENSITIVITY_SETTERS)}, not {value!r}.")
    setter = value.strip().lower()
    if setter not in SENSITIVITY_SETTERS:
        raise ValueError(f"A memory's mark setter is {' or '.join(SENSITIVITY_SETTERS)}, not {value!r}.")
    return setter


def stored_mark(value: Optional[str], set_by: Optional[str]) -> tuple[SensitivityMark, bool]:
    """Normalize a stored mark pair fail-closed; second value is True when malformed data was repaired."""

    raw_value = value.strip().lower() if isinstance(value, str) else value
    raw_setter = set_by.strip().lower() if isinstance(set_by, str) else set_by
    if raw_value is None or raw_value == "":
        return UNREVIEWED, (value is not None) or (set_by is not None)
    if raw_value == SENSITIVE:
        if raw_setter in SENSITIVITY_SETTERS:
            return SensitivityMark(SENSITIVE, raw_setter), (value != SENSITIVE or set_by != raw_setter)
        # Fail closed: keep sensitive and protect against agent overwrites when setter is corrupt.
        return SensitivityMark(SENSITIVE, SET_BY_PERSON), True
    if raw_value == ORDINARY:
        if raw_setter in SENSITIVITY_SETTERS:
            return SensitivityMark(ORDINARY, raw_setter), (value != ORDINARY or set_by != raw_setter)
        # Unverified ordinary mark fails closed to unreviewed (treated as sensitive).
        return UNREVIEWED, True
    return UNREVIEWED, True


def shown_as_sensitive(value: Optional[str]) -> bool:
    """Whether the prompt marks the memory: everything except what was reviewed as ordinary."""

    return value != ORDINARY


def next_mark(
    current: SensitivityMark,
    requested: Optional[str],
    *,
    set_by: str,
    content_changed: bool = False,
) -> SensitivityMark:
    """The mark after a change to a memory.

    ``ordinary`` was decided about the words the memory had, so new words need a
    new review, unless the person both chose the mark and wrote the new words;
    ``sensitive`` stays. ``set_by`` is who makes the change. A request only the
    person may make is ignored here; the caller reports it with ``only_the_person_may``.
    """

    setter = checked_setter(set_by)
    persons_own = current.set_by == SET_BY_PERSON and setter == SET_BY_PERSON
    kept = UNREVIEWED if content_changed and current.value == ORDINARY and not persons_own else current
    if requested is None or only_the_person_may(kept, requested, set_by=setter):
        return kept
    if setter == SET_BY_AGENT and kept.value == requested:
        return kept
    return SensitivityMark(requested, setter)


def only_the_person_may(current: SensitivityMark, requested: Optional[str], *, set_by: str) -> bool:
    """Whether an agent asks for a mark that only the person may set (module docstring)."""

    setter = checked_setter(set_by)
    if requested is None or requested == current.value or setter == SET_BY_PERSON:
        return False
    return current.set_by == SET_BY_PERSON or current.value == SENSITIVE


def mark_refusal(current: SensitivityMark) -> str:
    """Why an agent's request was refused, for the agent."""

    who = "The person marked it" if current.set_by == SET_BY_PERSON else "It is marked"
    return f"{who} {current.value}. Only the person can change that."


def merged_mark(first: SensitivityMark, second: SensitivityMark) -> SensitivityMark:
    """The mark of two memories joined into one: the more careful of the two."""

    if first.value == second.value:
        return first if first.set_by == SET_BY_PERSON else second
    for mark in (first, second):
        if mark.value == SENSITIVE:
            return mark
    return UNREVIEWED  # one ordinary, one not reviewed

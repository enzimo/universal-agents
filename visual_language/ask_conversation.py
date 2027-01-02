"""Validated ``ask_conversation:`` front-matter metadata for saved Ask conversations.

Uses the same pinned failsafe YAML subset and front-matter splitter as
``visual_language.design`` so Python services and the browser reader agree
identically on every saved conversation page.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import re
from typing import Any

from visual_language.design import (
    _split_leading_front_matter_raw,
    parse_front_matter,
    raw_block_mentions_top_level_key,
)
from visual_language.yaml_subset import strip_ascii_whitespace, utf8_byte_length

ASK_CONVERSATION_KEY = "ask_conversation"
ASK_CONVERSATION_TAG = "ask-conversation"
ASK_CONVERSATION_PART_TAG = "ask-conversation-part"
SAVED_ASK_CONVERSATION_TAGS: tuple[str, ...] = (
    ASK_CONVERSATION_TAG,
    ASK_CONVERSATION_PART_TAG,
)

# Budget constants keep saved-conversation front matter compact and well under
# the 50-line / 8192-byte front-matter limits even on very long threads.
ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES = 2048
ASK_CONVERSATION_MAX_PAGES = 20
ASK_CONVERSATION_MAX_PROPOSALS = 10
ASK_CONVERSATION_MAX_THREAD_NAME_CHARS = 120
ASK_CONVERSATION_MAX_TITLE_CHARS = 160
ASK_CONVERSATION_MAX_ID_CHARS = 80
ASK_CONVERSATION_MAX_SAFE_INT = 9007199254740991

_THREAD_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{3,63}$")
_CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,79}$")
_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_PART_SLUG_RE = re.compile(r"^(?P<base>[a-z0-9]+(?:-[a-z0-9]+)*)-part-(?P<part>[0-9]+)$")
_WIKILINK_RE = re.compile(r"^\[\[(team|personal)/([a-z0-9]+(?:-[a-z0-9]+)*)\]\]$")
_PERSONAL_WIKILINK_RE = re.compile(r"^\[\[personal/([a-z0-9]+(?:-[a-z0-9]+)*)\]\]$")
_PLAIN_INT_RE = re.compile(r"^[0-9]+$")
_ISO_TIMESTAMP_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})$"
)
_DISALLOWED_TEXT_CHAR_RE = re.compile(
    r"[\x00-\x1f\x7f\u0085\u2028\u2029\ufeff\ud800-\udfff]"
)
_DEFAULT_THREAD_NAME = "Ask conversation"
_DEFAULT_LAST_PAGE_TITLE = "Knowledge page"

_ALLOWED_ROOT_KEYS = frozenset(
    {
        "thread_id",
        "conversation_id",
        "started_at",
        "ended_at",
        "message_count",
        "thread_name",
        "last_page",
        "pages",
        "pages_omitted",
        "proposals",
        "proposals_omitted",
        "part",
        "part_count",
        "previous_part",
        "next_part",
    }
)
_ALLOWED_LAST_PAGE_KEYS = frozenset({"link", "revision", "title"})
_ALLOWED_PROPOSAL_KEYS = frozenset({"id", "page", "title"})


class AskConversationValidationError(ValueError):
    """Raised when an ``ask_conversation:`` front-matter block is missing or invalid."""


@dataclass(frozen=True)
class AskConversationLastPage:
    """Most recent knowledge page the Ask conversation was tied to when saved."""

    link: str
    revision: int
    title: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "link": self.link,
            "revision": self.revision,
            "title": self.title,
        }


@dataclass(frozen=True)
class AskConversationProposal:
    """Proposal reference recorded from the conversation transcript."""

    id: str
    page: str = ""
    title: str = ""

    def to_dict(self) -> dict[str, str]:
        data: dict[str, str] = {"id": self.id}
        if self.page:
            data["page"] = self.page
        if self.title:
            data["title"] = self.title
        return data


@dataclass(frozen=True)
class AskConversationMeta:
    """Validated metadata stored in the ``ask_conversation:`` front-matter block."""

    thread_id: str
    started_at: str
    ended_at: str
    message_count: int
    thread_name: str
    conversation_id: str = ""
    last_page: AskConversationLastPage | None = None
    pages: tuple[str, ...] = ()
    pages_omitted: int = 0
    proposals: tuple[AskConversationProposal, ...] = ()
    proposals_omitted: int = 0
    part: int | None = None
    part_count: int | None = None
    previous_part: str = ""
    next_part: str = ""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "thread_id": self.thread_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "message_count": self.message_count,
            "thread_name": self.thread_name,
        }
        if self.conversation_id:
            data["conversation_id"] = self.conversation_id
        if self.last_page is not None:
            data["last_page"] = self.last_page.to_dict()
        if self.pages:
            data["pages"] = list(self.pages)
        if self.pages_omitted:
            data["pages_omitted"] = self.pages_omitted
        if self.proposals:
            data["proposals"] = [proposal.to_dict() for proposal in self.proposals]
        if self.proposals_omitted:
            data["proposals_omitted"] = self.proposals_omitted
        if self.part is not None:
            data["part"] = self.part
        if self.part_count is not None:
            data["part_count"] = self.part_count
        if self.previous_part:
            data["previous_part"] = self.previous_part
        if self.next_part:
            data["next_part"] = self.next_part
        return data

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact summary attached to ``knowledge.list`` items for the History panel."""
        summary: dict[str, Any] = {
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "message_count": self.message_count,
        }
        if self.part is not None:
            summary["part"] = self.part
        if self.part_count is not None:
            summary["part_count"] = self.part_count
        if self.last_page is not None:
            summary["last_page_title"] = self.last_page.title
        return summary


def ask_conversation_part_slug(base_slug: str, part: int | None = None) -> str:
    """Return the canonical slug for a single-part or split saved Ask conversation page (C17).

    Part 1 (or single-part, ``part is None``) uses ``base_slug`` directly; parts 2..N
    use ``<base_slug>-part-<N>``. Both the gateway builder and ``KnowledgeService``
    share this rule so stale trailing parts always share the ``<base_slug>-part-`` prefix.
    """
    cleaned = strip_ascii_whitespace(str(base_slug or ""))
    if not cleaned or len(cleaned) > 80 or not _SLUG_RE.match(cleaned):
        raise AskConversationValidationError(
            "Saved Ask conversation base slug must be a valid lowercase page slug."
        )
    if _PART_SLUG_RE.match(cleaned):
        raise AskConversationValidationError(
            "Saved Ask conversation base slug must not end with '-part-<number>'."
        )
    if part is None or part == 1:
        return cleaned
    if isinstance(part, bool) or not isinstance(part, int) or part < 2:
        raise AskConversationValidationError("Saved Ask conversation part number must be at least 1.")
    candidate = f"{cleaned}-part-{part}"
    if len(candidate) > 80:
        raise AskConversationValidationError(
            "Saved Ask conversation part slug exceeds the 80-character slug limit."
        )
    return candidate


def _extract_ask_conversation_base_slug(cleaned: str, part: int | None) -> str:
    match = _PART_SLUG_RE.match(cleaned)
    if part is None or part == 1:
        if match is not None:
            raise AskConversationValidationError(
                "Part 1 (or a single-part saved Ask conversation) must use the base slug without '-part-<number>'."
            )
        return cleaned
    if match is None or int(match.group("part")) != part:
        raise AskConversationValidationError(
            f"Part {part} of a saved Ask conversation must use a slug ending in '-part-{part}'."
        )
    base_slug = match.group("base")
    if _PART_SLUG_RE.match(base_slug):
        raise AskConversationValidationError(
            "Saved Ask conversation base slug must not end with '-part-<number>'."
        )
    return base_slug


def _validate_part_neighbor_slugs(base_slug: str, meta: AskConversationMeta) -> None:
    if meta.part is None or meta.part_count is None:
        return
    if meta.part > 1:
        expected_prev = f"[[personal/{ask_conversation_part_slug(base_slug, meta.part - 1)}]]"
        if meta.previous_part != expected_prev:
            raise AskConversationValidationError(
                f"Part {meta.part} must link previous_part to '{expected_prev}'."
            )
    if meta.part < meta.part_count:
        expected_next = f"[[personal/{ask_conversation_part_slug(base_slug, meta.part + 1)}]]"
        if meta.next_part != expected_next:
            raise AskConversationValidationError(
                f"Part {meta.part} must link next_part to '{expected_next}'."
            )


def validate_ask_conversation_slug(slug: str, meta: AskConversationMeta) -> str:
    """Validate that ``slug`` and neighbour part links follow ``ask_conversation_part_slug`` (C17).

    Returns the conversation's ``base_slug`` (Part 1's slug).
    """
    cleaned = strip_ascii_whitespace(str(slug or ""))
    if not cleaned or len(cleaned) > 80 or not _SLUG_RE.match(cleaned):
        raise AskConversationValidationError(
            "Saved Ask conversation page name must be a valid lowercase page slug."
        )
    base_slug = _extract_ask_conversation_base_slug(cleaned, meta.part)
    _validate_part_neighbor_slugs(base_slug, meta)
    return base_slug


def extract_leading_front_matter_raw(body: str) -> str | None:
    """Return the raw leading ``--- ... ---`` front-matter text, or None if absent."""

    source = str(body or "")
    parsed = parse_front_matter(source)
    if parsed.has_front_matter:
        return parsed.raw_front_matter
    raw = _split_leading_front_matter_raw(source)
    if raw is None:
        return None
    return raw.raw_block


def is_saved_ask_conversation_page(
    *,
    space: str,
    body: str,
    tags: Iterable[str],
) -> bool:
    """Return True iff a stored page is a genuine saved Ask conversation page (F3, F20).

    Uses one definition everywhere: personal space, a strictly valid
    ``ask_conversation:`` front-matter block, and the matching reserved tag
    (``ask-conversation`` for single-part / Part 1, ``ask-conversation-part``
    for continuation parts 2..N). Pre-upgrade pages that carry only the key or
    only a tag remain ordinary editable pages.
    """

    if str(space or "").strip().lower() != "personal":
        return False
    try:
        meta = validate_ask_conversation_front_matter(body)
    except AskConversationValidationError:
        return False
    normalized_tags = {str(tag or "").strip().lower() for tag in tags if str(tag or "").strip()}
    is_continuation = meta.part is not None and meta.part > 1
    expected = ASK_CONVERSATION_PART_TAG if is_continuation else ASK_CONVERSATION_TAG
    forbidden = ASK_CONVERSATION_TAG if is_continuation else ASK_CONVERSATION_PART_TAG
    return expected in normalized_tags and forbidden not in normalized_tags


def is_saved_ask_conversation_body(body: str) -> bool:
    """Return True when ``body`` carries a valid, invalid, or unreadable ``ask_conversation:`` block.

    Mirrors ``visual_language.design._raw_block_mentions_design_key`` so callers
    cannot smuggle a malformed ``ask_conversation:`` block past read-only guards
    or ordinary write checks.
    """
    source = str(body or "")
    parsed = parse_front_matter(source)
    if parsed.has_front_matter:
        if parsed.unreadable_reason is not None:
            return raw_block_mentions_top_level_key(
                parsed.raw_front_matter, ASK_CONVERSATION_KEY
            )
        return ASK_CONVERSATION_KEY in parsed.data
    raw = _split_leading_front_matter_raw(source)
    if raw is None:
        return False
    return raw_block_mentions_top_level_key(raw.raw_block, ASK_CONVERSATION_KEY)


def _validate_single_line_text(
    value: Any,
    *,
    field: str,
    max_chars: int,
    required: bool = True,
) -> str:
    if not isinstance(value, str):
        raise AskConversationValidationError(f"Field '{field}' must be text.")
    cleaned = strip_ascii_whitespace(value)
    if not cleaned:
        if required:
            raise AskConversationValidationError(f"Field '{field}' must not be empty.")
        return ""
    if _DISALLOWED_TEXT_CHAR_RE.search(cleaned):
        raise AskConversationValidationError(
            f"Field '{field}' must be a single line without control characters."
        )
    if len(cleaned) > max_chars:
        raise AskConversationValidationError(
            f"Field '{field}' exceeds the limit of {max_chars} characters."
        )
    return cleaned


def _validate_non_negative_int(
    value: Any,
    *,
    field: str,
    minimum: int = 0,
    maximum: int = ASK_CONVERSATION_MAX_SAFE_INT,
) -> int:
    if isinstance(value, bool):
        raise AskConversationValidationError(f"Field '{field}' must be a whole number.")
    if isinstance(value, int):
        num = value
    elif isinstance(value, str) and _PLAIN_INT_RE.match(strip_ascii_whitespace(value)):
        num = int(strip_ascii_whitespace(value))
    else:
        raise AskConversationValidationError(f"Field '{field}' must be a whole number.")
    if num < minimum:
        raise AskConversationValidationError(
            f"Field '{field}' must be at least {minimum}."
        )
    if num > maximum:
        raise AskConversationValidationError(
            f"Field '{field}' must be at most {maximum}."
        )
    return num


def _parse_iso_timestamp(value: Any, *, field: str) -> tuple[str, datetime]:
    text = _validate_single_line_text(value, field=field, max_chars=40)
    if not _ISO_TIMESTAMP_RE.match(text):
        raise AskConversationValidationError(
            f"Field '{field}' must be an ISO-8601 UTC timestamp with a timezone (for example 2026-12-17T20:00:00Z)."
        )
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise AskConversationValidationError(
            f"Field '{field}' must be an ISO-8601 UTC timestamp."
        ) from exc
    if parsed.tzinfo is None:
        raise AskConversationValidationError(
            f"Field '{field}' must include a timezone (for example trailing Z)."
        )
    utc_dt = parsed.astimezone(timezone.utc)
    if utc_dt.year < 1970 or utc_dt.year > 9999:
        raise AskConversationValidationError(
            f"Field '{field}' must be a UTC timestamp between 1970 and 9999."
        )
    return text, utc_dt


def _validate_wikilink(value: Any, *, field: str, personal_only: bool = False) -> str:
    text = _validate_single_line_text(value, field=field, max_chars=120)
    pattern = _PERSONAL_WIKILINK_RE if personal_only else _WIKILINK_RE
    match = pattern.match(text)
    if match is None:
        expected = "[[personal/<slug>]]" if personal_only else "[[team/<slug>]] or [[personal/<slug>]]"
        raise AskConversationValidationError(
            f"Field '{field}' must be a page link in the form {expected}."
        )
    slug = match.group(1) if personal_only else match.group(2)
    if len(slug) > 80:
        raise AskConversationValidationError(
            f"Field '{field}' contains a page slug longer than 80 characters."
        )
    return text


def _validate_last_page(raw: Any) -> AskConversationLastPage:
    if not isinstance(raw, Mapping):
        raise AskConversationValidationError("Field 'ask_conversation.last_page' must be a mapping.")
    unknown = [str(k) for k in raw.keys() if str(k) not in _ALLOWED_LAST_PAGE_KEYS]
    if unknown:
        raise AskConversationValidationError(
            f"Unknown last_page field(s): {', '.join(sorted(unknown))}."
        )
    link = _validate_wikilink(raw.get("link"), field="ask_conversation.last_page.link")
    revision = _validate_non_negative_int(
        raw.get("revision"), field="ask_conversation.last_page.revision", minimum=1
    )
    title = _validate_single_line_text(
        raw.get("title"),
        field="ask_conversation.last_page.title",
        max_chars=ASK_CONVERSATION_MAX_TITLE_CHARS,
    )
    return AskConversationLastPage(link=link, revision=revision, title=title)


def _validate_pages(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise AskConversationValidationError("Field 'ask_conversation.pages' must be a list.")
    if len(raw) > ASK_CONVERSATION_MAX_PAGES:
        raise AskConversationValidationError(
            f"Field 'ask_conversation.pages' may list at most {ASK_CONVERSATION_MAX_PAGES} pages."
        )
    seen: list[str] = []
    for idx, item in enumerate(raw):
        link = _validate_wikilink(item, field=f"ask_conversation.pages[{idx}]")
        if link not in seen:
            seen.append(link)
    return tuple(seen)


def _validate_proposals(raw: Any) -> tuple[AskConversationProposal, ...]:
    if not isinstance(raw, list):
        raise AskConversationValidationError("Field 'ask_conversation.proposals' must be a list.")
    if len(raw) > ASK_CONVERSATION_MAX_PROPOSALS:
        raise AskConversationValidationError(
            f"Field 'ask_conversation.proposals' may list at most {ASK_CONVERSATION_MAX_PROPOSALS} proposals."
        )
    items: list[AskConversationProposal] = []
    for idx, entry in enumerate(raw):
        prefix = f"ask_conversation.proposals[{idx}]"
        if not isinstance(entry, Mapping):
            raise AskConversationValidationError(f"Field '{prefix}' must be a mapping.")
        unknown = [str(k) for k in entry.keys() if str(k) not in _ALLOWED_PROPOSAL_KEYS]
        if unknown:
            raise AskConversationValidationError(
                f"Unknown field(s) in {prefix}: {', '.join(sorted(unknown))}."
            )
        proposal_id = _validate_single_line_text(
            entry.get("id"), field=f"{prefix}.id", max_chars=ASK_CONVERSATION_MAX_ID_CHARS
        )
        raw_page = entry.get("page")
        if raw_page is None:
            page = ""
        elif not isinstance(raw_page, str):
            raise AskConversationValidationError(f"Field '{prefix}.page' must be text.")
        elif not strip_ascii_whitespace(raw_page):
            page = ""
        else:
            page = _validate_wikilink(raw_page, field=f"{prefix}.page")
        raw_title = entry.get("title")
        title = (
            _validate_single_line_text(
                raw_title,
                field=f"{prefix}.title",
                max_chars=ASK_CONVERSATION_MAX_TITLE_CHARS,
                required=False,
            )
            if raw_title is not None
            else ""
        )
        items.append(AskConversationProposal(id=proposal_id, page=page, title=title))
    return tuple(items)


def _validate_part_neighbor(
    raw: Mapping[str, Any],
    *,
    key: str,
    required: bool,
    forbidden_message: str,
    missing_message: str,
) -> str:
    present = key in raw
    if required:
        if not present:
            raise AskConversationValidationError(missing_message)
        return _validate_wikilink(
            raw.get(key),
            field=f"ask_conversation.{key}",
            personal_only=True,
        )
    if present:
        raise AskConversationValidationError(forbidden_message)
    return ""


def _validate_part_fields(
    raw: Mapping[str, Any],
) -> tuple[int | None, int | None, str, str]:
    has_part = "part" in raw
    has_count = "part_count" in raw
    if not has_part and not has_count:
        if "previous_part" in raw or "next_part" in raw:
            raise AskConversationValidationError(
                "previous_part and next_part require part and part_count."
            )
        return None, None, "", ""
    if not (has_part and has_count):
        raise AskConversationValidationError(
            "Split saved conversations must include both part and part_count."
        )
    part = _validate_non_negative_int(raw.get("part"), field="ask_conversation.part", minimum=1)
    part_count = _validate_non_negative_int(
        raw.get("part_count"), field="ask_conversation.part_count", minimum=2
    )
    if part > part_count:
        raise AskConversationValidationError("Field 'ask_conversation.part' cannot exceed part_count.")
    previous_part = _validate_part_neighbor(
        raw,
        key="previous_part",
        required=(part > 1),
        missing_message="Split parts after Part 1 must include previous_part.",
        forbidden_message="Part 1 must not include previous_part.",
    )
    next_part = _validate_part_neighbor(
        raw,
        key="next_part",
        required=(part < part_count),
        missing_message="Split parts before the last part must include next_part.",
        forbidden_message="The last part must not include next_part.",
    )
    return part, part_count, previous_part, next_part


def validate_ask_conversation_mapping(raw: Any) -> AskConversationMeta:
    """Validate a parsed ``ask_conversation`` mapping into ``AskConversationMeta``."""
    if not isinstance(raw, Mapping):
        raise AskConversationValidationError("Field 'ask_conversation' must be a mapping.")
    unknown = [str(k) for k in raw.keys() if str(k) not in _ALLOWED_ROOT_KEYS]
    if unknown:
        raise AskConversationValidationError(
            f"Unknown ask_conversation field(s): {', '.join(sorted(unknown))}."
        )

    thread_id = _validate_single_line_text(
        raw.get("thread_id"), field="ask_conversation.thread_id", max_chars=64
    )
    if not _THREAD_ID_RE.match(thread_id):
        raise AskConversationValidationError(
            "Field 'ask_conversation.thread_id' must be a lowercase identifier."
        )

    conversation_id = ""
    if "conversation_id" in raw:
        conversation_id = _validate_single_line_text(
            raw.get("conversation_id"),
            field="ask_conversation.conversation_id",
            max_chars=ASK_CONVERSATION_MAX_ID_CHARS,
        )
        if not _CONVERSATION_ID_RE.match(conversation_id):
            raise AskConversationValidationError(
                "Field 'ask_conversation.conversation_id' contains unsupported characters."
            )

    started_at, started_dt = _parse_iso_timestamp(
        raw.get("started_at"), field="ask_conversation.started_at"
    )
    ended_at, ended_dt = _parse_iso_timestamp(
        raw.get("ended_at"), field="ask_conversation.ended_at"
    )
    if ended_dt < started_dt:
        raise AskConversationValidationError(
            "Field 'ask_conversation.ended_at' cannot be earlier than started_at."
        )

    message_count = _validate_non_negative_int(
        raw.get("message_count"), field="ask_conversation.message_count", minimum=1
    )
    thread_name = _validate_single_line_text(
        raw.get("thread_name"),
        field="ask_conversation.thread_name",
        max_chars=ASK_CONVERSATION_MAX_THREAD_NAME_CHARS,
    )
    last_page = _validate_last_page(raw["last_page"]) if "last_page" in raw else None
    pages = _validate_pages(raw["pages"]) if "pages" in raw else ()
    pages_omitted = (
        _validate_non_negative_int(
            raw.get("pages_omitted"), field="ask_conversation.pages_omitted", minimum=0
        )
        if "pages_omitted" in raw
        else 0
    )
    proposals = _validate_proposals(raw["proposals"]) if "proposals" in raw else ()
    proposals_omitted = (
        _validate_non_negative_int(
            raw.get("proposals_omitted"), field="ask_conversation.proposals_omitted", minimum=0
        )
        if "proposals_omitted" in raw
        else 0
    )
    part, part_count, previous_part, next_part = _validate_part_fields(raw)
    return AskConversationMeta(
        thread_id=thread_id,
        conversation_id=conversation_id,
        started_at=started_at,
        ended_at=ended_at,
        message_count=message_count,
        thread_name=thread_name,
        last_page=last_page,
        pages=pages,
        pages_omitted=pages_omitted,
        proposals=proposals,
        proposals_omitted=proposals_omitted,
        part=part,
        part_count=part_count,
        previous_part=previous_part,
        next_part=next_part,
    )


def validate_ask_conversation_front_matter(
    body: str,
    *,
    max_bytes: int = ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
) -> AskConversationMeta:
    """Strictly validate a saved Ask conversation page's leading front matter."""
    parsed = parse_front_matter(body)
    if not parsed.has_front_matter:
        raise AskConversationValidationError(
            "A saved Ask conversation page must begin with an ask_conversation front-matter block."
        )
    if parsed.unreadable_reason is not None:
        raise AskConversationValidationError(
            f"Invalid saved Ask conversation front matter: {parsed.unreadable_reason}"
        )
    if utf8_byte_length(parsed.raw_front_matter) > max_bytes:
        raise AskConversationValidationError(
            f"Saved Ask conversation front matter exceeds the budget of {max_bytes} bytes."
        )
    extra_top_keys = [k for k in parsed.data.keys() if k != ASK_CONVERSATION_KEY]
    if extra_top_keys:
        raise AskConversationValidationError(
            f"Saved Ask conversation front matter may only contain '{ASK_CONVERSATION_KEY}'."
        )
    if ASK_CONVERSATION_KEY not in parsed.data:
        raise AskConversationValidationError(
            "Saved Ask conversation front matter is missing the 'ask_conversation' block."
        )
    return validate_ask_conversation_mapping(parsed.data[ASK_CONVERSATION_KEY])


def resolve_ask_conversation_lenient(body: str) -> AskConversationMeta | None:
    """Parse ``ask_conversation:`` metadata for reading, returning ``None`` when absent or invalid."""
    parsed = parse_front_matter(body)
    if (
        not parsed.has_front_matter
        or parsed.unreadable_reason is not None
        or ASK_CONVERSATION_KEY not in parsed.data
    ):
        return None
    try:
        return validate_ask_conversation_mapping(parsed.data[ASK_CONVERSATION_KEY])
    except AskConversationValidationError:
        return None


def _yaml_quote(value: str) -> str:
    """Serialize a validated single-line string as a YAML 1.2 double-quoted scalar."""
    return json.dumps(value, ensure_ascii=False)


def _render_proposal_line(proposal: AskConversationProposal) -> str:
    parts = [f"id: {_yaml_quote(proposal.id)}"]
    if proposal.page:
        parts.append(f"page: {_yaml_quote(proposal.page)}")
    if proposal.title:
        parts.append(f"title: {_yaml_quote(proposal.title)}")
    return f"    - {{{', '.join(parts)}}}"


def _render_part_lines(meta: AskConversationMeta) -> list[str]:
    if meta.part is None or meta.part_count is None:
        return []
    lines = [
        f"  part: {meta.part}",
        f"  part_count: {meta.part_count}",
    ]
    if meta.previous_part:
        lines.append(f"  previous_part: {_yaml_quote(meta.previous_part)}")
    if meta.next_part:
        lines.append(f"  next_part: {_yaml_quote(meta.next_part)}")
    return lines


def _render_front_matter_lines(meta: AskConversationMeta) -> list[str]:
    lines = [
        f"{ASK_CONVERSATION_KEY}:",
        f"  thread_id: {_yaml_quote(meta.thread_id)}",
    ]
    if meta.conversation_id:
        lines.append(f"  conversation_id: {_yaml_quote(meta.conversation_id)}")
    lines.extend(
        [
            f"  started_at: {_yaml_quote(meta.started_at)}",
            f"  ended_at: {_yaml_quote(meta.ended_at)}",
            f"  message_count: {meta.message_count}",
            f"  thread_name: {_yaml_quote(meta.thread_name)}",
        ]
    )
    if meta.last_page is not None:
        lines.extend(
            [
                "  last_page:",
                f"    link: {_yaml_quote(meta.last_page.link)}",
                f"    revision: {meta.last_page.revision}",
                f"    title: {_yaml_quote(meta.last_page.title)}",
            ]
        )
    if meta.pages:
        encoded_pages = ", ".join(_yaml_quote(link) for link in meta.pages)
        lines.append(f"  pages: [{encoded_pages}]")
    if meta.pages_omitted:
        lines.append(f"  pages_omitted: {meta.pages_omitted}")
    if meta.proposals:
        lines.append("  proposals:")
        lines.extend(_render_proposal_line(proposal) for proposal in meta.proposals)
    if meta.proposals_omitted:
        lines.append(f"  proposals_omitted: {meta.proposals_omitted}")
    lines.extend(_render_part_lines(meta))
    return lines


def _shorten_text(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    if max_chars <= 1:
        return value[:max_chars]
    return value[: max_chars - 1].rstrip() + "…"


def _sanitize_meta_text(value: str, *, max_chars: int, fallback: str = "") -> str:
    """Replace disallowed control/format characters, collapse whitespace, and cap length (C19)."""
    replaced = _DISALLOWED_TEXT_CHAR_RE.sub(" ", str(value or ""))
    collapsed = " ".join(replaced.split())
    if not collapsed:
        return _shorten_text(fallback, max_chars) if fallback else ""
    return _shorten_text(collapsed, max_chars)


def _fallback_title_from_wikilink(link: str) -> str:
    match = _WIKILINK_RE.match(str(link or ""))
    if match is None:
        return _DEFAULT_LAST_PAGE_TITLE
    return match.group(2).replace("-", " ").strip().capitalize() or _DEFAULT_LAST_PAGE_TITLE


def _normalize_meta_for_fit(meta: AskConversationMeta) -> AskConversationMeta:
    """Normalize every text field so ``fit_ask_conversation_meta`` produces validator-safe metadata (C19)."""
    thread_name = _sanitize_meta_text(
        meta.thread_name,
        max_chars=ASK_CONVERSATION_MAX_THREAD_NAME_CHARS,
        fallback=_DEFAULT_THREAD_NAME,
    )
    raw_conv_id = _sanitize_meta_text(
        meta.conversation_id, max_chars=ASK_CONVERSATION_MAX_ID_CHARS
    )
    conversation_id = raw_conv_id if (raw_conv_id and _CONVERSATION_ID_RE.match(raw_conv_id)) else ""

    last_page = meta.last_page
    if last_page is not None:
        last_page = replace(
            last_page,
            title=_sanitize_meta_text(
                last_page.title,
                max_chars=ASK_CONVERSATION_MAX_TITLE_CHARS,
                fallback=_fallback_title_from_wikilink(last_page.link),
            ),
        )

    deduped_pages = tuple(dict.fromkeys(meta.pages))
    cleaned_proposals: list[AskConversationProposal] = []
    dropped_proposals = 0
    for proposal in meta.proposals:
        pid = _sanitize_meta_text(proposal.id, max_chars=ASK_CONVERSATION_MAX_ID_CHARS)
        if not pid:
            dropped_proposals += 1
            continue
        title = _sanitize_meta_text(
            proposal.title, max_chars=ASK_CONVERSATION_MAX_TITLE_CHARS
        )
        cleaned_proposals.append(replace(proposal, id=pid, title=title))

    return replace(
        meta,
        thread_name=thread_name,
        conversation_id=conversation_id,
        last_page=last_page,
        pages=deduped_pages,
        proposals=tuple(cleaned_proposals),
        proposals_omitted=meta.proposals_omitted + dropped_proposals,
    )


def _trim_meta_one_step(meta: AskConversationMeta) -> AskConversationMeta | None:
    if meta.proposals:
        return replace(meta, proposals=meta.proposals[:-1], proposals_omitted=meta.proposals_omitted + 1)
    if meta.pages:
        return replace(meta, pages=meta.pages[:-1], pages_omitted=meta.pages_omitted + 1)
    if meta.last_page is not None and len(meta.last_page.title) > 24:
        shorter = _shorten_text(meta.last_page.title, max(24, len(meta.last_page.title) // 2))
        return replace(meta, last_page=replace(meta.last_page, title=shorter))
    if len(meta.thread_name) > 24:
        shorter = _shorten_text(meta.thread_name, max(24, len(meta.thread_name) // 2))
        return replace(meta, thread_name=shorter)
    if meta.conversation_id:
        return replace(meta, conversation_id="")
    return None


def fit_ask_conversation_meta(
    meta: AskConversationMeta,
    *,
    max_bytes: int = ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
) -> AskConversationMeta:
    """Normalize text fields and trim optional ``pages``/``proposals`` to fit ``max_bytes``.

    Guarantees that metadata built from stored page/thread data (including long
    or unclean titles and hundreds of pages or proposals) passes strict validation
    and never exceeds the front-matter byte budget (C06, C19).
    """
    current = _normalize_meta_for_fit(meta)
    if len(current.pages) > ASK_CONVERSATION_MAX_PAGES:
        dropped = len(current.pages) - ASK_CONVERSATION_MAX_PAGES
        current = replace(
            current,
            pages=current.pages[:ASK_CONVERSATION_MAX_PAGES],
            pages_omitted=current.pages_omitted + dropped,
        )
    if len(current.proposals) > ASK_CONVERSATION_MAX_PROPOSALS:
        dropped = len(current.proposals) - ASK_CONVERSATION_MAX_PROPOSALS
        current = replace(
            current,
            proposals=current.proposals[:ASK_CONVERSATION_MAX_PROPOSALS],
            proposals_omitted=current.proposals_omitted + dropped,
        )

    while utf8_byte_length("\n".join(_render_front_matter_lines(current)) + "\n") > max_bytes:
        trimmed = _trim_meta_one_step(current)
        if trimmed is None:
            return current
        current = trimmed
    return current


def render_ask_conversation_front_matter(
    meta: AskConversationMeta,
    *,
    max_bytes: int = ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
) -> str:
    """Validate and serialize ``meta`` into a leading ``--- ... ---`` front-matter block."""
    normalized = validate_ask_conversation_mapping(meta.to_dict())
    raw_block = "\n".join(_render_front_matter_lines(normalized)) + "\n"
    if utf8_byte_length(raw_block) > max_bytes:
        raise AskConversationValidationError(
            f"Saved Ask conversation front matter exceeds the budget of {max_bytes} bytes."
        )
    rendered = f"---\n{raw_block}---\n\n"
    # Round-trip verify through the strict failsafe parser so we never emit unreadable YAML.
    validate_ask_conversation_front_matter(rendered, max_bytes=max_bytes)
    return rendered


__all__ = [
    "ASK_CONVERSATION_KEY",
    "ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES",
    "ASK_CONVERSATION_MAX_ID_CHARS",
    "ASK_CONVERSATION_MAX_PAGES",
    "ASK_CONVERSATION_MAX_PROPOSALS",
    "ASK_CONVERSATION_MAX_THREAD_NAME_CHARS",
    "ASK_CONVERSATION_MAX_TITLE_CHARS",
    "ASK_CONVERSATION_PART_TAG",
    "ASK_CONVERSATION_TAG",
    "AskConversationLastPage",
    "AskConversationMeta",
    "AskConversationProposal",
    "AskConversationValidationError",
    "SAVED_ASK_CONVERSATION_TAGS",
    "ask_conversation_part_slug",
    "extract_leading_front_matter_raw",
    "fit_ask_conversation_meta",
    "is_saved_ask_conversation_body",
    "is_saved_ask_conversation_page",
    "render_ask_conversation_front_matter",
    "resolve_ask_conversation_lenient",
    "validate_ask_conversation_front_matter",
    "validate_ask_conversation_mapping",
    "validate_ask_conversation_slug",
]

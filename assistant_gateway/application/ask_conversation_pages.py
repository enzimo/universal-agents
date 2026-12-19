"""Build read-only personal knowledge pages from stored Web Chat Ask transcripts.

Pure gateway-side builder (no browser-supplied text, no live RPCs):
- Filters ordinary messages using the same rule as ``_ordinary_message_sql`` and
  ``chat_thread_list.mjs:isOrdinaryMessage``.
- Derives deterministic, immutable thread identifiers and slugs solely from
  ``session_key`` and ``session.created_at`` so retries after partial failure or
  early-message edits never drift or create duplicate pages (C02).
- Redacts messages matching ``SensitiveContentRules`` (or explicitly flagged by a
  ``KnowledgeService`` ``sensitive_content`` refusal's line numbers for C06 retry)
  without leaking secrets into body, title, summary, or front matter.
- Rewrites relative ``#fragment`` citations in assistant replies to full
  ``/knowledge?space=<space>&page=<slug>#<fragment>`` links using the answered
  question's stored ``knowledge_view_summary`` (C08).
- Extracts proposal references deterministically from non-redacted assistant
  replies (C10).
- Neutralizes headings, unclosed fences, and invalid ``ua-*`` component fences
  inside message text so transcript content cannot spoof speaker sections, flood
  the page outline, or fail visual-language validation (C14).
- Splits long conversations into linked parts strictly within
  ``KnowledgeWriteLimits.max_body_chars`` (even at the 1,000-character minimum)
  with ``ask-conversation`` on Part 1 only and ``ask-conversation-part`` on
  Parts 2..N so History lists conversations rather than parts (C06, C09).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import re
from typing import Any
from urllib.parse import quote

from knowledge_base.component_fences import validate_ua_component_fences
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_ROLE_ASSISTANT,
    TRANSCRIPT_ROLE_SYSTEM,
    TRANSCRIPT_ROLE_USER,
    GatewayTranscriptMessage,
    TranscriptAttachmentReference,
    TranscriptKnowledgeViewSummary,
)
from ua_kernel.knowledge.limits import KnowledgeWriteLimits
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from visual_language import (
    ComponentValidationError,
    YamlSubsetError,
    parse_component_yaml,
    render_component_html,
)
from visual_language.ask_conversation import (
    ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
    ASK_CONVERSATION_PART_TAG,
    ASK_CONVERSATION_TAG,
    AskConversationLastPage,
    AskConversationMeta,
    AskConversationProposal,
    AskConversationValidationError,
    ask_conversation_part_slug,
    fit_ask_conversation_meta,
    render_ask_conversation_front_matter,
    validate_ask_conversation_front_matter,
    validate_ask_conversation_slug,
)

REDACTED_MESSAGE_NOTE = (
    "_[Message omitted because it contained sensitive information that the "
    "knowledge base does not store.]_"
)
_DEFAULT_TITLE = "Saved Ask conversation"
_DEFAULT_THREAD_NAME = "Ask conversation"
_DEFAULT_PAGE_TITLE = "Knowledge page"
_MESSAGE_WHITESPACE = " \t\n\r"
_TRANSCRIPT_PAGE_LIMIT = 200
_MIN_PART_CONTENT_CHARS = 80
_MIN_FRONT_MATTER_BUDGET_BYTES = 320

_VALID_PAGE_REF_RE = re.compile(r"^(team|personal)/([a-z0-9]+(?:-[a-z0-9]+)*)$")
_FENCE_OPEN_RE = re.compile(r"^([ \t]{0,3})(`{3,}|~{3,})([^\n]*)$")
_ATX_HEADING_RE = re.compile(r"^([ \t]{0,3})(#{1,6}(?:[ \t].*|[ \t]*))$")
_SETEXT_UNDERLINE_RE = re.compile(r"^([ \t]{0,3})(=+|-+)[ \t]*$")
_INLINE_CODE_SPAN_RE = re.compile(r"(`+)(.+?)\1")
_RELATIVE_FRAGMENT_LINK_RE = re.compile(r"(?<!!)\[([^\]\n]{1,160})\]\((#[^)\s]+)\)")
_CONTRIBUTION_ID_RE = re.compile(r"\b(kb_contrib_[A-Za-z0-9_-]{4,64})\b")
_CONTRIBUTION_LINK_RE = re.compile(
    r"(?<!!)\[([^\]\n]{1,160})\]\(([^)\s]*kb_contrib_[A-Za-z0-9_-]{4,64}[^)\s]*)\)"
)
_WIKILINK_REF_RE = re.compile(r"\[\[((?:team|personal)/[a-z0-9]+(?:-[a-z0-9]+)*)(?:\|[^\]\n]*)?\]\]")
_KNOWLEDGE_URL_PAGE_RE = re.compile(
    r"/knowledge\?[^\s)]*?\bspace=(team|personal)\b[^\s)]*?\bpage=([a-z0-9]+(?:-[a-z0-9]+)*)\b"
)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f\u0085\u2028\u2029\ufeff\ud800-\udfff]")


class AskConversationBuildError(ValueError):
    """Raised when a conversation cannot be formatted into valid saved knowledge page(s)."""

    def __init__(self, reason_code: str, message: str) -> None:
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True)
class MessageLineSpan:
    """1-based inclusive line span in a rendered part body belonging to one transcript message."""

    message_id: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class BuiltAskConversationPart:
    """One rendered personal knowledge page part ready for ``knowledge.save_ask_conversation``."""

    slug: str
    title: str
    summary: str
    tags: tuple[str, ...]
    body: str
    meta: AskConversationMeta
    part: int | None
    part_count: int | None
    message_line_spans: tuple[MessageLineSpan, ...] = ()

    @property
    def page_ref(self) -> str:
        return f"personal/{self.slug}"


@dataclass(frozen=True)
class BuiltAskConversation:
    """Complete rendered save plan for one Ask thread."""

    thread_id: str
    base_slug: str
    primary_page_ref: str
    last_session_sequence: int
    ordinary_message_count: int
    redacted_message_ids: tuple[str, ...]
    parts: tuple[BuiltAskConversationPart, ...]

    def parts_in_save_order(self) -> tuple[BuiltAskConversationPart, ...]:
        """Return parts last-to-first so Part 1 appears in History only after Parts 2..N exist (C09)."""

        return tuple(reversed(self.parts))


@dataclass(frozen=True)
class _RenderedSection:
    message_id: str
    heading: str
    body: str

    def render(self) -> str:
        return f"{self.heading}\n\n{self.body}" if self.body else self.heading


def is_ordinary_ask_message(message: GatewayTranscriptMessage) -> bool:
    """Match ``_ordinary_message_sql`` and ``chat_thread_list.mjs:isOrdinaryMessage``."""

    if message.role == TRANSCRIPT_ROLE_SYSTEM:
        return False
    stripped = (message.content or "").lstrip(_MESSAGE_WHITESPACE)
    if message.role == TRANSCRIPT_ROLE_USER and stripped.startswith("/"):
        return False
    return bool(stripped) or bool(message.attachment_references)


def load_full_ask_transcript(
    list_page: Callable[..., Sequence[GatewayTranscriptMessage]],
    *,
    owner_canonical_user_id: str,
    session_key: str,
    page_size: int = _TRANSCRIPT_PAGE_LIMIT,
) -> tuple[GatewayTranscriptMessage, ...]:
    """Read every transcript row for one Ask thread in ascending ``session_sequence`` order (C14)."""

    bounded = max(1, min(int(page_size), _TRANSCRIPT_PAGE_LIMIT))
    chunks: list[list[GatewayTranscriptMessage]] = []
    before_seq: int | None = None
    while True:
        page = list(
            list_page(
                owner_canonical_user_id=owner_canonical_user_id,
                session_key=session_key,
                before_session_sequence=before_seq,
                limit=bounded,
            )
        )
        if not page:
            break
        chunks.append(page)
        if len(page) < bounded:
            break
        earliest = page[0].session_sequence
        if before_seq is not None and earliest >= before_seq:
            break
        before_seq = earliest
    chunks.reverse()
    seen: set[int] = set()
    ordered: list[GatewayTranscriptMessage] = []
    for chunk in chunks:
        for msg in chunk:
            if msg.session_sequence in seen:
                continue
            seen.add(msg.session_sequence)
            ordered.append(msg)
    ordered.sort(key=lambda msg: msg.session_sequence)
    return tuple(ordered)


def ask_thread_id(session_key: str) -> str:
    """Return the immutable lowercase thread identifier stored in ``ask_conversation.thread_id``."""

    digest = hashlib.sha256(str(session_key).encode("utf-8")).hexdigest()[:16]
    return f"ask_{digest}"


def _parse_utc_datetime(raw: str | None) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _format_iso_utc(raw: str | None, *, fallback: datetime | None = None) -> tuple[str, datetime]:
    dt = _parse_utc_datetime(raw) or fallback or datetime(1970, 1, 1, tzinfo=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt


def _format_section_time(raw: str | None) -> str:
    dt = _parse_utc_datetime(raw)
    if dt is None:
        return "UTC"
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def ask_conversation_base_slug(session_key: str, created_at_utc: str) -> str:
    """Build a deterministic, immutable base slug from thread creation time and session hash (C02)."""

    dt = _parse_utc_datetime(created_at_utc)
    stamp = dt.strftime("%Y%m%d-%H%M") if dt is not None else "00000000-0000"
    short_hash = hashlib.sha256(str(session_key).encode("utf-8")).hexdigest()[:10]
    return f"ask-{stamp}-{short_hash}"


def saved_knowledge_page_url(page_ref: str | None) -> str | None:
    """Return the ``/knowledge`` reader URL for a stored ``saved_knowledge_page`` reference."""

    parsed = _is_valid_page_ref(page_ref)
    if parsed is None:
        return None
    space, slug = parsed
    return f"/knowledge?space={quote(space, safe='')}&page={quote(slug, safe='')}"


def _finding_body_line(item: Any) -> int | None:
    if isinstance(item, Mapping):
        field = str(item.get("field") or "").strip().lower()
        raw_line = item.get("line")
    else:
        field = str(getattr(item, "field", "") or "").strip().lower()
        raw_line = getattr(item, "line", 0)
    # Non-body fields (title, summary, tags) never map to message body line spans (C32).
    if field and field != "body":
        return None
    if isinstance(raw_line, int) and not isinstance(raw_line, bool) and raw_line > 0:
        return raw_line
    return None


def _structured_body_lines(findings: Sequence[Any] | Mapping[str, Any]) -> set[int]:
    if isinstance(findings, Mapping):
        raw_found = findings.get("found")
        items: Sequence[Any] = (
            raw_found
            if isinstance(raw_found, Sequence) and not isinstance(raw_found, (str, bytes))
            else ()
        )
    else:
        items = findings
    lines: set[int] = set()
    for item in items:
        line = _finding_body_line(item)
        if line is not None:
            lines.add(line)
    return lines


def find_message_ids_for_blocked_lines(
    part: BuiltAskConversationPart,
    findings: Sequence[Any] | Mapping[str, Any],
) -> set[str]:
    """Map structured ``sensitive_content`` findings (``review_flags`` or ``details['found']``) to message ids (C06, C32)."""

    lines = _structured_body_lines(findings)
    if not lines:
        return set()
    matched: set[str] = set()
    for span in part.message_line_spans:
        if any(span.start_line <= line <= span.end_line for line in lines):
            matched.add(span.message_id)
    return matched


def _clean_single_line(text: str) -> str:
    return " ".join(_CONTROL_CHAR_RE.sub(" ", str(text or "")).split())


def _shorten(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return text[:max_chars]
    return text[: max_chars - 1].rstrip() + "…"


def _is_valid_page_ref(page: str | None) -> tuple[str, str] | None:
    match = _VALID_PAGE_REF_RE.match(str(page or "").strip().lower())
    if match is None:
        return None
    return match.group(1), match.group(2)


def _safe_text_or_fallback(
    text: str,
    *,
    sensitive_rules: SensitiveContentRules,
    fallback: str,
) -> str:
    cleaned = _clean_single_line(text)
    if not cleaned:
        return fallback
    if sensitive_rules.scan(cleaned).is_blocked:
        return fallback
    return cleaned


def _resolve_answered_view_summary(
    message: GatewayTranscriptMessage,
    *,
    user_by_id: Mapping[str, GatewayTranscriptMessage],
    users_by_correlation: Mapping[str, list[GatewayTranscriptMessage]],
    prior_user_messages: Sequence[GatewayTranscriptMessage],
) -> TranscriptKnowledgeViewSummary | None:
    """Resolve the ``knowledge_view_summary`` of the question a lead reply answers (C08)."""

    if message.reply_to_message_id and message.reply_to_message_id in user_by_id:
        return user_by_id[message.reply_to_message_id].knowledge_view_summary
    if message.correlation_id and message.correlation_id in users_by_correlation:
        candidates = [
            user_msg
            for user_msg in users_by_correlation[message.correlation_id]
            if user_msg.session_sequence <= message.session_sequence
        ]
        if candidates:
            return candidates[-1].knowledge_view_summary
    if prior_user_messages:
        return prior_user_messages[-1].knowledge_view_summary
    return None


def _rewrite_fragment_links_in_segment(
    segment: str,
    *,
    target_page: tuple[str, str] | None,
) -> str:
    def _replace(match: re.Match[str]) -> str:
        label = match.group(1)
        fragment = match.group(2)
        if target_page is None:
            return label
        space, slug = target_page
        encoded_space = quote(space, safe="")
        encoded_slug = quote(slug, safe="")
        return f"[{label}](/knowledge?space={encoded_space}&page={encoded_slug}{fragment})"

    return _RELATIVE_FRAGMENT_LINK_RE.sub(_replace, segment)


def _rewrite_fragment_links_outside_inline_code(
    line: str,
    *,
    target_page: tuple[str, str] | None,
) -> str:
    """Rewrite relative ``#fragment`` links while leaving inline `` `...` `` code spans untouched (C08)."""

    if "#" not in line or "[" not in line:
        return line
    parts: list[str] = []
    cursor = 0
    for match in _INLINE_CODE_SPAN_RE.finditer(line):
        if match.start() > cursor:
            parts.append(
                _rewrite_fragment_links_in_segment(
                    line[cursor : match.start()],
                    target_page=target_page,
                )
            )
        parts.append(match.group(0))
        cursor = match.end()
    if cursor < len(line):
        parts.append(
            _rewrite_fragment_links_in_segment(
                line[cursor:],
                target_page=target_page,
            )
        )
    return "".join(parts)


def _is_valid_ua_component_block(lang: str, content: str) -> bool:
    kind = lang[3:]
    try:
        validated = parse_component_yaml(kind, content)
        render_component_html(kind, validated)
    except (ComponentValidationError, YamlSubsetError):
        return False
    return True


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip(" \t")
    if len(line) - len(stripped) > 3:
        return False
    without_right = stripped.rstrip(" \t")
    return (
        len(without_right) >= fence_len
        and all(ch == fence_char for ch in without_right)
    )


def _parse_fence_opening(line: str) -> tuple[str, str, str] | None:
    match = _FENCE_OPEN_RE.match(line)
    if match is None:
        return None
    indent, marker, info = match.group(1), match.group(2), match.group(3)
    if marker[0] == "`" and "`" in info:
        return None
    return indent, marker, info


def _consume_fenced_block(lines: Sequence[str], start_idx: int) -> tuple[list[str], int] | None:
    opening = _parse_fence_opening(lines[start_idx])
    if opening is None:
        return None
    indent, marker, info = opening
    fence_char, fence_len = marker[0], len(marker)
    lang_parts = info.strip().split(None, 1)
    lang_lower = lang_parts[0].lower() if lang_parts else ""
    block_lines: list[str] = []
    idx = start_idx + 1
    while idx < len(lines):
        if _is_closing_fence(lines[idx], fence_char, fence_len):
            idx += 1
            break
        block_lines.append(lines[idx])
        idx += 1
    is_bad_ua = lang_lower.startswith("ua-") and not _is_valid_ua_component_block(
        lang_lower, "\n".join(block_lines)
    )
    header = f"{indent}{marker}text" if is_bad_ua else lines[start_idx]
    emitted = [header, *block_lines, f"{indent}{fence_char * fence_len}"]
    return emitted, idx


def _sanitize_non_fence_line(
    line: str,
    *,
    prev_was_paragraph_text: bool,
    rewrite_fragments: bool,
    target_page: tuple[str, str] | None,
) -> tuple[str, bool]:
    atx_match = _ATX_HEADING_RE.match(line)
    if atx_match is not None:
        escaped = f"{atx_match.group(1)}\\{atx_match.group(2)}"
        if rewrite_fragments:
            escaped = _rewrite_fragment_links_outside_inline_code(escaped, target_page=target_page)
        return escaped, True
    setext_match = _SETEXT_UNDERLINE_RE.match(line)
    if setext_match is not None and prev_was_paragraph_text:
        return f"{setext_match.group(1)}\\{setext_match.group(2)}", False
    emitted = (
        _rewrite_fragment_links_outside_inline_code(line, target_page=target_page)
        if rewrite_fragments
        else line
    )
    return emitted, bool(line.strip())


def _sanitize_markdown_message(
    raw_text: str,
    *,
    rewrite_fragments: bool,
    target_page: tuple[str, str] | None,
) -> str:
    """Keep ordinary Markdown intact while neutralizing headings, unclosed fences, and bad ``ua-*`` blocks."""

    normalized = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return ""
    lines = normalized.split("\n")
    out: list[str] = []
    idx = 0
    prev_was_paragraph_text = False
    while idx < len(lines):
        fenced = _consume_fenced_block(lines, idx)
        if fenced is not None:
            out.extend(fenced[0])
            idx = fenced[1]
            prev_was_paragraph_text = False
            continue
        emitted, prev_was_paragraph_text = _sanitize_non_fence_line(
            lines[idx],
            prev_was_paragraph_text=prev_was_paragraph_text,
            rewrite_fragments=rewrite_fragments,
            target_page=target_page,
        )
        out.append(emitted)
        idx += 1
    return "\n".join(out).strip()


def _format_attachment_note(
    attachments: Sequence[TranscriptAttachmentReference],
    *,
    sensitive_rules: SensitiveContentRules,
) -> str:
    if not attachments:
        return ""
    names: list[str] = []
    for attachment in attachments:
        raw_name = _clean_single_line(attachment.filename or "")
        safe_name = _safe_text_or_fallback(
            raw_name,
            sensitive_rules=sensitive_rules,
            fallback="[attachment]",
        )
        # Escape brackets and emphasis markers so filenames remain plain text, never links (C14).
        plain = (
            safe_name.replace("\\", "\\\\")
            .replace("[", "\\[")
            .replace("]", "\\]")
            .replace("_", "\\_")
            .replace("*", "\\*")
            .replace("`", "\\`")
        )
        names.append(plain)
    label = "Attachment" if len(names) == 1 else "Attachments"
    return f"_{label}: {', '.join(names)}_"


def _extract_page_link_from_text(text: str) -> str:
    wiki_match = _WIKILINK_REF_RE.search(text)
    if wiki_match is not None:
        return f"[[{wiki_match.group(1)}]]"
    url_match = _KNOWLEDGE_URL_PAGE_RE.search(text)
    if url_match is not None:
        return f"[[{url_match.group(1)}/{url_match.group(2)}]]"
    return ""


def _upsert_proposal(
    proposals_by_id: dict[str, AskConversationProposal],
    *,
    proposal_id: str,
    page: str,
    title: str,
) -> None:
    existing = proposals_by_id.get(proposal_id)
    if existing is None:
        proposals_by_id[proposal_id] = AskConversationProposal(
            id=proposal_id, page=page, title=title
        )
        return
    proposals_by_id[proposal_id] = AskConversationProposal(
        id=proposal_id,
        page=existing.page or page,
        title=existing.title or title,
    )


def _extract_proposals_from_assistant_message(
    text: str,
    *,
    fallback_page: str,
    sensitive_rules: SensitiveContentRules,
    proposals_by_id: dict[str, AskConversationProposal],
) -> None:
    """Deterministically collect proposal references named by one assistant reply (C10)."""

    if "kb_contrib_" not in text:
        return
    message_page = _extract_page_link_from_text(text) or fallback_page

    for match in _CONTRIBUTION_LINK_RE.finditer(text):
        id_match = _CONTRIBUTION_ID_RE.search(match.group(2))
        if id_match is None:
            continue
        proposal_id = id_match.group(1)
        label = _clean_single_line(match.group(1))
        safe_title = (
            label
            if label and label != proposal_id and not sensitive_rules.scan(label).is_blocked
            else ""
        )
        _upsert_proposal(
            proposals_by_id,
            proposal_id=proposal_id,
            page=_extract_page_link_from_text(match.group(2)) or message_page,
            title=safe_title,
        )

    for id_match in _CONTRIBUTION_ID_RE.finditer(text):
        _upsert_proposal(
            proposals_by_id,
            proposal_id=id_match.group(1),
            page=message_page,
            title="",
        )


def _derive_base_title(
    ordinary: Sequence[GatewayTranscriptMessage],
    *,
    redacted_ids: AbstractSet[str],
    sensitive_rules: SensitiveContentRules,
    max_chars: int,
) -> str:
    for msg in ordinary:
        if msg.role != TRANSCRIPT_ROLE_USER:
            continue
        if msg.message_id in redacted_ids:
            return _shorten(_DEFAULT_TITLE, max_chars)
        candidate = _clean_single_line(msg.content)
        if candidate:
            safe = _safe_text_or_fallback(
                candidate,
                sensitive_rules=sensitive_rules,
                fallback=_DEFAULT_TITLE,
            )
            return _shorten(safe, max_chars)
        if msg.attachment_references:
            att_name = _safe_text_or_fallback(
                msg.attachment_references[0].filename,
                sensitive_rules=sensitive_rules,
                fallback=_DEFAULT_TITLE,
            )
            return _shorten(att_name, max_chars)
    return _shorten(_DEFAULT_TITLE, max_chars)


def _build_part_title(base_title: str, *, part: int | None, part_count: int | None, max_chars: int) -> str:
    if part is None or part_count is None:
        return _shorten(base_title, max_chars)
    suffix = f" (Part {part} of {part_count})"
    room = max(1, max_chars - len(suffix))
    return f"{_shorten(base_title, room)}{suffix}"


def _build_part_summary(
    *,
    message_count: int,
    last_page: AskConversationLastPage | None,
    part: int | None,
    part_count: int | None,
    max_chars: int,
) -> str:
    msg_label = "1 message" if message_count == 1 else f"{message_count} messages"
    if part is not None and part_count is not None:
        base = f"Saved Ask conversation — Part {part} of {part_count} ({msg_label} total)."
    else:
        base = f"Saved Ask conversation ({msg_label})."
    if last_page is not None:
        candidate = f"{base} Last viewed: {last_page.title}."
        if len(candidate) <= max_chars:
            return candidate
    return _shorten(base, max_chars)


def _build_part_nav_footer(base_slug: str, *, part: int, part_count: int) -> str:
    segments = [f"Part {part} of {part_count}"]
    if part > 1:
        prev_slug = ask_conversation_part_slug(base_slug, part - 1)
        segments.append(f"Previous: [[personal/{prev_slug}|Part {part - 1}]]")
    if part < part_count:
        next_slug = ask_conversation_part_slug(base_slug, part + 1)
        segments.append(f"Next: [[personal/{next_slug}|Part {part + 1}]]")
    return f"\n\n---\n\n_{' · '.join(segments)}_"


def _neutralize_ua_fence_opening(opening_line: str) -> str:
    opening = _parse_fence_opening(opening_line)
    if opening is None:
        return opening_line
    indent, marker, info = opening
    lang_parts = info.strip().split(None, 1)
    if lang_parts and lang_parts[0].lower().startswith("ua-"):
        return f"{indent}{marker}text"
    return opening_line


class _ChunkSplitter:
    """Line-by-line text splitter that keeps fenced code blocks balanced across parts."""

    def __init__(self, max_chars: int) -> None:
        self._max_chars = max_chars
        self._chunks: list[str] = []
        self._buf: list[str] = []
        self._buf_len = 0
        self._open_fence: tuple[str, str, int] | None = None

    def _closing_len(self) -> int:
        return (1 + self._open_fence[2]) if self._open_fence is not None else 0

    def _has_body_lines(self) -> bool:
        if not self._buf:
            return False
        return not (
            self._open_fence is not None
            and len(self._buf) == 1
            and self._buf[0] == self._open_fence[0]
        )

    def _flush(self) -> None:
        if not self._buf:
            return
        if self._open_fence is not None:
            safe_opening = _neutralize_ua_fence_opening(self._open_fence[0])
            if safe_opening != self._open_fence[0]:
                self._buf = [
                    safe_opening if line == self._open_fence[0] else line for line in self._buf
                ]
                self._open_fence = (safe_opening, self._open_fence[1], self._open_fence[2])
            self._buf.append(self._open_fence[1] * self._open_fence[2])
        self._chunks.append("\n".join(self._buf).strip("\n"))
        self._buf = []
        self._buf_len = 0
        if self._open_fence is not None:
            self._buf.append(self._open_fence[0])
            self._buf_len = len(self._open_fence[0])

    def _update_fence(self, line: str) -> None:
        if self._open_fence is None:
            opening = _parse_fence_opening(line)
            if opening is not None:
                self._open_fence = (line, opening[1][0], len(opening[1]))
        elif _is_closing_fence(line, self._open_fence[1], self._open_fence[2]):
            self._open_fence = None

    def _append_line(self, line: str) -> None:
        pending = line
        while True:
            sep = 1 if self._buf else 0
            available = self._max_chars - self._buf_len - sep - self._closing_len()
            if len(pending) <= available:
                self._buf.append(pending)
                self._buf_len += sep + len(pending)
                self._update_fence(pending)
                return
            if self._has_body_lines():
                self._flush()
                continue
            pending = self._emit_line_slice(pending)
            if not pending:
                return

    def _emit_line_slice(self, pending: str) -> str:
        sep = 1 if self._buf else 0
        avail = max(1, self._max_chars - self._buf_len - sep - self._closing_len())
        cut = pending.rfind(" ", 0, avail + 1)
        piece = (pending[:cut].rstrip() if cut > 0 else "") or pending[:avail]
        self._buf.append(piece)
        self._buf_len += sep + len(piece)
        remainder = pending[len(piece) :].lstrip(" ")
        self._flush()
        return remainder

    def split(self, text: str) -> list[str]:
        if len(text) <= self._max_chars:
            return [text]
        for raw_line in text.split("\n"):
            self._append_line(raw_line)
        if self._has_body_lines():
            if self._open_fence is not None:
                self._buf.append(self._open_fence[1] * self._open_fence[2])
            self._chunks.append("\n".join(self._buf).strip("\n"))
        return [chunk for chunk in self._chunks if chunk]


def _split_oversized_text(text: str, max_chars: int) -> list[str]:
    """Split a long message body into chunks <= ``max_chars``, keeping code fences balanced."""

    return _ChunkSplitter(max_chars).split(text)


def _expand_section_for_budget(
    section: _RenderedSection,
    *,
    content_budget: int,
) -> list[_RenderedSection]:
    if len(section.render()) <= content_budget:
        return [section]
    continued_heading = f"{section.heading} (continued)"
    body_budget = content_budget - len(continued_heading) - 2
    if body_budget < 24:
        raise AskConversationBuildError(
            "body_limit_too_small",
            "The page size limit is too small to store this Ask conversation.",
        )
    pieces = _split_oversized_text(section.body, body_budget)
    return [
        _RenderedSection(
            message_id=section.message_id,
            heading=section.heading if idx == 0 else continued_heading,
            body=piece,
        )
        for idx, piece in enumerate(pieces)
    ]


def _pack_sections_into_parts(
    sections: Sequence[_RenderedSection],
    *,
    content_budget: int,
) -> list[list[_RenderedSection]]:
    """Pack rendered sections sequentially into parts whose joined text stays <= ``content_budget``."""

    parts: list[list[_RenderedSection]] = []
    current: list[_RenderedSection] = []
    current_len = 0

    for section in sections:
        expanded = _expand_section_for_budget(section, content_budget=content_budget)
        if len(expanded) > 1 and current:
            parts.append(current)
            current = []
            current_len = 0
        for piece in expanded:
            rendered = piece.render()
            sep = 2 if current else 0
            if current and current_len + sep + len(rendered) > content_budget:
                parts.append(current)
                current = []
                current_len = 0
                sep = 0
            current.append(piece)
            current_len += sep + len(rendered)

    if current:
        parts.append(current)
    return parts


def _render_part_with_spans(
    *,
    front_matter: str,
    sections: Sequence[_RenderedSection],
    footer: str,
) -> tuple[str, tuple[MessageLineSpan, ...]]:
    """Assemble a part body and compute 1-based inclusive line spans for every message."""

    # Front matter ends with "\n\n", so the first section starts at count("\n") + 1.
    line_cursor = front_matter.count("\n") + 1
    spans: list[MessageLineSpan] = []
    rendered_sections: list[str] = []
    for idx, section in enumerate(sections):
        if idx > 0:
            line_cursor += 1  # blank separator line from "\n\n"
        text = section.render()
        line_count = text.count("\n") + 1
        spans.append(
            MessageLineSpan(
                message_id=section.message_id,
                start_line=line_cursor,
                end_line=line_cursor + line_count - 1,
            )
        )
        rendered_sections.append(text)
        line_cursor += line_count
    body = f"{front_matter}{'\n\n'.join(rendered_sections)}{footer}".strip()
    return body, tuple(spans)


def _worst_case_split_overhead(
    *,
    raw_meta: AskConversationMeta,
    base_slug: str,
    estimated_parts: int,
    max_body_chars: int,
) -> tuple[AskConversationMeta, int, int, int]:
    """Return ``(shared_trimmed_meta, fm_budget, worst_fm_len, worst_nav_len)`` for an N-part layout."""

    sample_part = estimated_parts - 1 if estimated_parts >= 3 else 1
    prev_link = (
        f"[[personal/{ask_conversation_part_slug(base_slug, sample_part - 1)}]]"
        if sample_part > 1
        else ""
    )
    next_link = (
        f"[[personal/{ask_conversation_part_slug(base_slug, sample_part + 1)}]]"
        if sample_part < estimated_parts
        else ""
    )
    worst_nav = _build_part_nav_footer(
        base_slug,
        part=sample_part,
        part_count=estimated_parts,
    )
    worst_nav_len = max(
        len(worst_nav),
        len(_build_part_nav_footer(base_slug, part=1, part_count=estimated_parts)),
        len(_build_part_nav_footer(base_slug, part=estimated_parts, part_count=estimated_parts)),
    )
    fm_budget = min(
        ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
        max(_MIN_FRONT_MATTER_BUDGET_BYTES, max_body_chars - worst_nav_len - 200),
    )
    probe_meta = replace(
        raw_meta,
        part=sample_part,
        part_count=estimated_parts,
        previous_part=prev_link,
        next_part=next_link,
    )
    fitted_probe = fit_ask_conversation_meta(probe_meta, max_bytes=fm_budget)
    fm_text = render_ask_conversation_front_matter(
        fitted_probe, max_bytes=ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES
    )
    # Strip part-specific fields back out so every part shares the same trimmed pages/proposals.
    shared_meta = replace(
        fitted_probe,
        part=None,
        part_count=None,
        previous_part="",
        next_part="",
    )
    return shared_meta, fm_budget, len(fm_text), worst_nav_len


def _record_user_view_metadata(
    summary: TranscriptKnowledgeViewSummary | None,
    *,
    pages_in_order: list[str],
    sensitive_rules: SensitiveContentRules,
) -> AskConversationLastPage | None:
    if summary is None:
        return None
    parsed_ref = _is_valid_page_ref(summary.page)
    if parsed_ref is None:
        return None
    wikilink = f"[[{parsed_ref[0]}/{parsed_ref[1]}]]"
    if wikilink not in pages_in_order:
        pages_in_order.append(wikilink)
    safe_page_title = _safe_text_or_fallback(
        summary.title,
        sensitive_rules=sensitive_rules,
        fallback=_DEFAULT_PAGE_TITLE,
    )
    return AskConversationLastPage(
        link=wikilink,
        revision=max(1, int(summary.revision)),
        title=safe_page_title,
    )


def _format_message_body_parts(
    msg: GatewayTranscriptMessage,
    *,
    is_user: bool,
    answered_view: TranscriptKnowledgeViewSummary | None,
    sensitive_rules: SensitiveContentRules,
    extra_redacted_message_ids: AbstractSet[str],
    redacted_ids: list[str],
    proposals_by_id: dict[str, AskConversationProposal],
) -> list[str]:
    raw_text = msg.content or ""
    if msg.message_id in extra_redacted_message_ids or sensitive_rules.scan(raw_text).is_blocked:
        redacted_ids.append(msg.message_id)
        return [REDACTED_MESSAGE_NOTE]
    target_page = _is_valid_page_ref(answered_view.page) if answered_view is not None else None
    if not is_user and msg.role == TRANSCRIPT_ROLE_ASSISTANT:
        fallback_page = f"[[{target_page[0]}/{target_page[1]}]]" if target_page is not None else ""
        _extract_proposals_from_assistant_message(
            raw_text,
            fallback_page=fallback_page,
            sensitive_rules=sensitive_rules,
            proposals_by_id=proposals_by_id,
        )
    sanitized = _sanitize_markdown_message(
        raw_text,
        rewrite_fragments=(msg.role == TRANSCRIPT_ROLE_ASSISTANT),
        target_page=target_page,
    )
    return [sanitized] if sanitized else []


def _prepare_sections_and_metadata(
    *,
    ordinary: Sequence[GatewayTranscriptMessage],
    sensitive_rules: SensitiveContentRules,
    extra_redacted_message_ids: AbstractSet[str],
) -> tuple[
    list[_RenderedSection],
    list[str],
    AskConversationLastPage | None,
    list[str],
    dict[str, AskConversationProposal],
]:
    user_by_id: dict[str, GatewayTranscriptMessage] = {}
    users_by_correlation: dict[str, list[GatewayTranscriptMessage]] = {}
    prior_users: list[GatewayTranscriptMessage] = []
    sections: list[_RenderedSection] = []
    redacted_ids: list[str] = []
    pages_in_order: list[str] = []
    last_page: AskConversationLastPage | None = None
    proposals_by_id: dict[str, AskConversationProposal] = {}

    for msg in ordinary:
        is_user = msg.role == TRANSCRIPT_ROLE_USER
        speaker = "You" if is_user else "Team lead"
        heading = f"## {speaker} · {_format_section_time(msg.created_at_utc)}"
        if is_user:
            user_by_id[msg.message_id] = msg
            if msg.correlation_id:
                users_by_correlation.setdefault(msg.correlation_id, []).append(msg)
            prior_users.append(msg)
            updated_last = _record_user_view_metadata(
                msg.knowledge_view_summary,
                pages_in_order=pages_in_order,
                sensitive_rules=sensitive_rules,
            )
            if updated_last is not None:
                last_page = updated_last
        answered_view = (
            None
            if is_user
            else _resolve_answered_view_summary(
                msg,
                user_by_id=user_by_id,
                users_by_correlation=users_by_correlation,
                prior_user_messages=prior_users,
            )
        )
        body_parts = _format_message_body_parts(
            msg,
            is_user=is_user,
            answered_view=answered_view,
            sensitive_rules=sensitive_rules,
            extra_redacted_message_ids=extra_redacted_message_ids,
            redacted_ids=redacted_ids,
            proposals_by_id=proposals_by_id,
        )
        att_note = _format_attachment_note(
            msg.attachment_references,
            sensitive_rules=sensitive_rules,
        )
        if att_note:
            body_parts.append(att_note)
        sections.append(
            _RenderedSection(
                message_id=msg.message_id,
                heading=heading,
                body="\n\n".join(body_parts),
            )
        )

    return sections, redacted_ids, last_page, pages_in_order, proposals_by_id


def _assemble_single_part(
    *,
    base_slug: str,
    base_title: str,
    ordinary_count: int,
    raw_meta: AskConversationMeta,
    sections: Sequence[_RenderedSection],
    limits: KnowledgeWriteLimits,
) -> BuiltAskConversationPart | None:
    single_fm_budget = min(
        ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES,
        max(_MIN_FRONT_MATTER_BUDGET_BYTES, limits.max_body_chars - 200),
    )
    single_meta = fit_ask_conversation_meta(raw_meta, max_bytes=single_fm_budget)
    try:
        single_fm = render_ask_conversation_front_matter(
            single_meta, max_bytes=ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES
        )
    except AskConversationValidationError as exc:
        raise AskConversationBuildError(
            "front_matter_invalid",
            f"Could not format saved Ask conversation metadata: {exc}",
        ) from exc
    single_body, single_spans = _render_part_with_spans(
        front_matter=single_fm, sections=sections, footer=""
    )
    if len(single_body) > limits.max_body_chars:
        return None
    _verify_built_part(base_slug, single_body, single_meta, limits)
    return BuiltAskConversationPart(
        slug=base_slug,
        title=_build_part_title(
            base_title, part=None, part_count=None, max_chars=limits.max_title_chars
        ),
        summary=_build_part_summary(
            message_count=ordinary_count,
            last_page=single_meta.last_page,
            part=None,
            part_count=None,
            max_chars=limits.max_summary_chars,
        ),
        tags=(ASK_CONVERSATION_TAG,),
        body=single_body,
        meta=single_meta,
        part=None,
        part_count=None,
        message_line_spans=single_spans,
    )


def _converge_multi_part_packing(
    *,
    raw_meta: AskConversationMeta,
    base_slug: str,
    sections: Sequence[_RenderedSection],
    max_body_chars: int,
) -> tuple[list[list[_RenderedSection]], AskConversationMeta, int]:
    estimated_parts = 2
    packed_parts: list[list[_RenderedSection]] = []
    shared_meta = raw_meta
    split_fm_budget = ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES
    for _ in range(8):
        shared_meta, split_fm_budget, worst_fm_len, worst_nav_len = _worst_case_split_overhead(
            raw_meta=raw_meta,
            base_slug=base_slug,
            estimated_parts=estimated_parts,
            max_body_chars=max_body_chars,
        )
        content_budget = max_body_chars - worst_fm_len - worst_nav_len
        if content_budget < _MIN_PART_CONTENT_CHARS:
            raise AskConversationBuildError(
                "body_limit_too_small",
                "The page size limit is too small to split this Ask conversation into linked parts.",
            )
        packed_parts = _pack_sections_into_parts(sections, content_budget=content_budget)
        actual_parts = max(2, len(packed_parts))
        if actual_parts == estimated_parts:
            break
        estimated_parts = actual_parts
    if len(packed_parts) < 2:
        raise AskConversationBuildError(
            "split_failed",
            "Could not split this Ask conversation into valid linked parts.",
        )
    return packed_parts, shared_meta, split_fm_budget


def _assemble_multi_parts(
    *,
    base_slug: str,
    base_title: str,
    ordinary_count: int,
    raw_meta: AskConversationMeta,
    sections: Sequence[_RenderedSection],
    limits: KnowledgeWriteLimits,
) -> tuple[BuiltAskConversationPart, ...]:
    packed_parts, shared_meta, split_fm_budget = _converge_multi_part_packing(
        raw_meta=raw_meta,
        base_slug=base_slug,
        sections=sections,
        max_body_chars=limits.max_body_chars,
    )
    total_parts = len(packed_parts)
    built_parts: list[BuiltAskConversationPart] = []
    for index, part_sections in enumerate(packed_parts, start=1):
        part_slug = ask_conversation_part_slug(base_slug, index)
        prev_link = (
            f"[[personal/{ask_conversation_part_slug(base_slug, index - 1)}]]" if index > 1 else ""
        )
        next_link = (
            f"[[personal/{ask_conversation_part_slug(base_slug, index + 1)}]]"
            if index < total_parts
            else ""
        )
        part_meta = fit_ask_conversation_meta(
            replace(
                shared_meta,
                part=index,
                part_count=total_parts,
                previous_part=prev_link,
                next_part=next_link,
            ),
            max_bytes=split_fm_budget,
        )
        part_fm = render_ask_conversation_front_matter(
            part_meta, max_bytes=ASK_CONVERSATION_MAX_FRONT_MATTER_BYTES
        )
        part_body, part_spans = _render_part_with_spans(
            front_matter=part_fm,
            sections=part_sections,
            footer=_build_part_nav_footer(base_slug, part=index, part_count=total_parts),
        )
        _verify_built_part(part_slug, part_body, part_meta, limits)
        built_parts.append(
            BuiltAskConversationPart(
                slug=part_slug,
                title=_build_part_title(
                    base_title,
                    part=index,
                    part_count=total_parts,
                    max_chars=limits.max_title_chars,
                ),
                summary=_build_part_summary(
                    message_count=ordinary_count,
                    last_page=part_meta.last_page,
                    part=index,
                    part_count=total_parts,
                    max_chars=limits.max_summary_chars,
                ),
                tags=(ASK_CONVERSATION_TAG if index == 1 else ASK_CONVERSATION_PART_TAG,),
                body=part_body,
                meta=part_meta,
                part=index,
                part_count=total_parts,
                message_line_spans=part_spans,
            )
        )
    return tuple(built_parts)


def build_ask_conversation_pages(
    *,
    session: SessionRecord,
    messages: Sequence[GatewayTranscriptMessage],
    limits: KnowledgeWriteLimits | None = None,
    sensitive_rules: SensitiveContentRules | None = None,
    extra_redacted_message_ids: AbstractSet[str] = frozenset(),
    scrub_free_text_metadata: bool = False,
) -> BuiltAskConversation | None:
    """Build one or more validated read-only personal knowledge pages from a stored Ask transcript.

    Returns ``None`` when the transcript contains no ordinary messages (nothing to save).
    When ``scrub_free_text_metadata`` is True, free-text metadata (page title, viewed-page
    title, proposal titles, and thread name) is replaced by fixed text while keeping all
    links intact (C32 fallback when a sensitive-content refusal maps to no message).
    """

    active_limits = limits or KnowledgeWriteLimits()
    active_rules = sensitive_rules or SensitiveContentRules()

    ordered = sorted(messages, key=lambda msg: msg.session_sequence)
    last_seq = ordered[-1].session_sequence if ordered else 0
    ordinary = [msg for msg in ordered if is_ordinary_ask_message(msg)]
    if not ordinary:
        return None

    thread_id = ask_thread_id(session.session_key)
    base_slug = ask_conversation_base_slug(session.session_key, session.created_at)
    started_at, started_dt = _format_iso_utc(ordinary[0].created_at_utc)
    ended_at, ended_dt = _format_iso_utc(ordinary[-1].created_at_utc, fallback=started_dt)
    if ended_dt < started_dt:
        ended_at = started_at

    sections, redacted_ids, last_page, pages_in_order, proposals_by_id = (
        _prepare_sections_and_metadata(
            ordinary=ordinary,
            sensitive_rules=active_rules,
            extra_redacted_message_ids=extra_redacted_message_ids,
        )
    )
    if scrub_free_text_metadata:
        base_title = _DEFAULT_TITLE
        thread_name = _DEFAULT_THREAD_NAME
        if last_page is not None:
            last_page = replace(last_page, title=_DEFAULT_PAGE_TITLE)
        proposals = tuple(replace(proposal, title="") for proposal in proposals_by_id.values())
    else:
        base_title = _derive_base_title(
            ordinary,
            redacted_ids=set(redacted_ids),
            sensitive_rules=active_rules,
            max_chars=active_limits.max_title_chars,
        )
        thread_name = _safe_text_or_fallback(
            session.session_alias or base_title,
            sensitive_rules=active_rules,
            fallback=_DEFAULT_THREAD_NAME,
        )
        proposals = tuple(proposals_by_id.values())
    raw_meta = AskConversationMeta(
        thread_id=thread_id,
        conversation_id=session.conversation_id or "",
        started_at=started_at,
        ended_at=ended_at,
        message_count=len(ordinary),
        thread_name=thread_name,
        last_page=last_page,
        pages=tuple(pages_in_order),
        proposals=proposals,
    )

    single_part = _assemble_single_part(
        base_slug=base_slug,
        base_title=base_title,
        ordinary_count=len(ordinary),
        raw_meta=raw_meta,
        sections=sections,
        limits=active_limits,
    )
    parts = (
        (single_part,)
        if single_part is not None
        else _assemble_multi_parts(
            base_slug=base_slug,
            base_title=base_title,
            ordinary_count=len(ordinary),
            raw_meta=raw_meta,
            sections=sections,
            limits=active_limits,
        )
    )
    return BuiltAskConversation(
        thread_id=thread_id,
        base_slug=base_slug,
        primary_page_ref=parts[0].page_ref,
        last_session_sequence=last_seq,
        ordinary_message_count=len(ordinary),
        redacted_message_ids=tuple(redacted_ids),
        parts=parts,
    )


def _verify_built_part(
    slug: str,
    body: str,
    meta: AskConversationMeta,
    limits: KnowledgeWriteLimits,
) -> None:
    """Self-verify every built part against the same front-matter, slug, and component rules as KnowledgeService."""

    if len(body) > limits.max_body_chars:
        raise AskConversationBuildError(
            "part_exceeds_body_limit",
            f"Saved Ask conversation body ({len(body)} chars) exceeded limit ({limits.max_body_chars}).",
        )
    try:
        validated_meta = validate_ask_conversation_front_matter(body)
        validate_ask_conversation_slug(slug, validated_meta)
    except AskConversationValidationError as exc:
        raise AskConversationBuildError("front_matter_invalid", str(exc)) from exc
    if validated_meta.thread_id != meta.thread_id:
        raise AskConversationBuildError(
            "front_matter_invalid",
            "Saved Ask conversation front-matter round-trip changed thread_id.",
        )
    try:
        validate_ua_component_fences(body)
    except ComponentValidationError as exc:
        raise AskConversationBuildError("invalid_component_fence", str(exc)) from exc


__all__ = [
    "AskConversationBuildError",
    "BuiltAskConversation",
    "BuiltAskConversationPart",
    "MessageLineSpan",
    "REDACTED_MESSAGE_NOTE",
    "ask_conversation_base_slug",
    "ask_thread_id",
    "build_ask_conversation_pages",
    "find_message_ids_for_blocked_lines",
    "is_ordinary_ask_message",
    "load_full_ask_transcript",
    "saved_knowledge_page_url",
]

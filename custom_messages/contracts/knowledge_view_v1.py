"""Knowledge view v1 contracts, independent of runtime hosts and SDKs.

When a person asks a question from ``/knowledge``, the Ask window sends a
structured ``KnowledgeView`` describing what the person is currently looking at:
the page reference (``team/<slug>`` or ``personal/<slug>``), the revision,
optional section heading and slug, visible block identifiers/labels, and any
highlighted text selection.

The gateway validates the payload strictly through ``parse_knowledge_view``,
checks that the signed-in person is allowed to read that exact page and
revision through ``KnowledgeService``, replaces the page title with the title
returned by ``KnowledgeService``, and forwards the canonical view beside the
person's words on ``task.request``, ``task.answer``, ``tasks.steer``, and
``task.steer``. The view travels only with the person's own words (their
request, their answer to whoever asked, and their steering guidance, including
guidance relayed to held workers) and is never copied into work the lead
creates. Agents render it as labelled, fenced background context (never as
instructions) and use ``knowledge_read(page, revision)`` as the source of
truth.
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ua_kernel.knowledge.vocabulary import KNOWLEDGE_SLUG_MAX_CHARS, KnowledgeSpace

KNOWLEDGE_VIEW_REVISION_MIN = 1
KNOWLEDGE_VIEW_REVISION_MAX = 1_000_000_000
KNOWLEDGE_VIEW_TITLE_MAX_CHARS = 240
KNOWLEDGE_VIEW_SECTION_HEADING_MAX_CHARS = 240
KNOWLEDGE_VIEW_SECTION_SLUG_MAX_CHARS = 128
KNOWLEDGE_VIEW_MAX_BLOCKS = 20
KNOWLEDGE_VIEW_BLOCK_ID_MAX_CHARS = 64
KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS = 80
KNOWLEDGE_VIEW_SELECTION_MAX_CHARS = 4000
KNOWLEDGE_VIEW_SELECTION_CHAR_COUNT_MAX = 100_000

KNOWLEDGE_VIEW_PAGE_PATTERN = rf"^(team|personal)/[a-z0-9][a-z0-9-]{{0,{KNOWLEDGE_SLUG_MAX_CHARS - 1}}}$"
KNOWLEDGE_VIEW_SECTION_SLUG_PATTERN = rf"^[a-z0-9][a-z0-9-]{{0,{KNOWLEDGE_VIEW_SECTION_SLUG_MAX_CHARS - 1}}}$"
KNOWLEDGE_VIEW_BLOCK_ID_PATTERN = rf"^[A-Za-z0-9][A-Za-z0-9._:-]{{0,{KNOWLEDGE_VIEW_BLOCK_ID_MAX_CHARS - 1}}}$"

_PAGE_RE = re.compile(KNOWLEDGE_VIEW_PAGE_PATTERN)
_SECTION_SLUG_RE = re.compile(KNOWLEDGE_VIEW_SECTION_SLUG_PATTERN)
_BLOCK_ID_RE = re.compile(KNOWLEDGE_VIEW_BLOCK_ID_PATTERN)


class KnowledgeViewValidationError(ValueError):
    """Raised when a caller supplies a malformed or out-of-bounds knowledge view."""


_ALLOWED_SELECTION_CONTROLS = frozenset({"\t", "\n", "\r"})


def _contains_unpaired_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def _contains_disallowed_control(text: str, *, allow_multiline: bool) -> bool:
    for ch in text:
        code = ord(ch)
        if code <= 0x1F:
            if allow_multiline and ch in _ALLOWED_SELECTION_CONTROLS:
                continue
            return True
        if 0x7F <= code <= 0x9F:
            return True
        if not allow_multiline and code in (0x2028, 0x2029):
            return True
    return False


def _check_clean_str(value: Any, *, field_label: str, allow_multiline: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_label} must be text.")
    if _contains_unpaired_surrogate(value):
        raise ValueError(f"{field_label} contains an invalid character sequence.")
    if _contains_disallowed_control(value, allow_multiline=allow_multiline):
        if allow_multiline:
            raise ValueError(f"{field_label} contains unsupported control characters.")
        raise ValueError(f"{field_label} cannot contain line breaks or control characters.")
    return value


def _check_strict_int(value: Any, *, field_label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_label} must be a whole number.")
    return value


def _check_strict_bool(value: Any, *, field_label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_label} must be true or false.")
    return value


class KnowledgeViewBlock(BaseModel):
    """One visible block in the knowledge section the person is viewing."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        pattern=KNOWLEDGE_VIEW_BLOCK_ID_PATTERN,
        description="Stable reader block identifier within the rendered page.",
    )
    label: str = Field(
        min_length=1,
        max_length=KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS,
        description="Short plain-text preview label for the visible block.",
    )

    @field_validator("id", mode="before")
    @classmethod
    def _validate_id(cls, value: Any) -> str:
        text = _check_clean_str(value, field_label="Block id")
        if not _BLOCK_ID_RE.fullmatch(text):
            raise ValueError(
                f"Block id must start with a letter or digit and use at most {KNOWLEDGE_VIEW_BLOCK_ID_MAX_CHARS} characters."
            )
        return text

    @field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: Any) -> str:
        text = _check_clean_str(value, field_label="Block label")
        if not text.strip():
            raise ValueError("Block label cannot be empty.")
        if len(text) > KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS:
            raise ValueError(
                f"Block label is too long (limit {KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS} characters)."
            )
        return text


class KnowledgeViewSelection(BaseModel):
    """Text highlighted by the person on the knowledge page they are viewing."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        max_length=KNOWLEDGE_VIEW_SELECTION_MAX_CHARS,
        description="Highlighted text, shortened to KNOWLEDGE_VIEW_SELECTION_MAX_CHARS code points when longer.",
    )
    block_id: Optional[str] = Field(
        default=None,
        pattern=KNOWLEDGE_VIEW_BLOCK_ID_PATTERN,
        description="Optional block id containing the highlighted selection.",
    )
    char_count: int = Field(
        ge=1,
        le=KNOWLEDGE_VIEW_SELECTION_CHAR_COUNT_MAX,
        description="Full character count of the person's selection before any shortening.",
    )
    shortened: bool = Field(
        default=False,
        description="True when the browser shortened the highlighted text to fit the limit.",
    )

    @field_validator("text", mode="before")
    @classmethod
    def _validate_text(cls, value: Any) -> str:
        text = _check_clean_str(value, field_label="Selected text", allow_multiline=True)
        if not text:
            raise ValueError("Selected text cannot be empty.")
        if len(text) > KNOWLEDGE_VIEW_SELECTION_MAX_CHARS:
            raise ValueError(
                f"Selected text is too long (limit {KNOWLEDGE_VIEW_SELECTION_MAX_CHARS} characters)."
            )
        return text

    @field_validator("block_id", mode="before")
    @classmethod
    def _validate_block_id(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = _check_clean_str(value, field_label="Selection block id")
        if not _BLOCK_ID_RE.fullmatch(text):
            raise ValueError(
                f"Selection block id must start with a letter or digit and use at most {KNOWLEDGE_VIEW_BLOCK_ID_MAX_CHARS} characters."
            )
        return text

    @field_validator("char_count", mode="before")
    @classmethod
    def _validate_char_count(cls, value: Any) -> int:
        count = _check_strict_int(value, field_label="Selection character count")
        if count < 1 or count > KNOWLEDGE_VIEW_SELECTION_CHAR_COUNT_MAX:
            raise ValueError(
                f"Selection character count must be between 1 and {KNOWLEDGE_VIEW_SELECTION_CHAR_COUNT_MAX}."
            )
        return count

    @field_validator("shortened", mode="before")
    @classmethod
    def _validate_shortened(cls, value: Any) -> bool:
        return _check_strict_bool(value, field_label="Selection shortened flag")

    @model_validator(mode="after")
    def _validate_char_count_matches_text(self) -> "KnowledgeViewSelection":
        if self.char_count < len(self.text):
            raise ValueError("Selection character count cannot be smaller than the selected text.")
        return self


class KnowledgeView(BaseModel):
    """Structured view of the knowledge page a person is reading when asking an agent."""

    model_config = ConfigDict(extra="forbid")

    page: str = Field(
        pattern=KNOWLEDGE_VIEW_PAGE_PATTERN,
        description="Knowledge page reference in the form 'team/<slug>' or 'personal/<slug>'.",
    )
    revision: int = Field(
        ge=KNOWLEDGE_VIEW_REVISION_MIN,
        le=KNOWLEDGE_VIEW_REVISION_MAX,
        description="Positive revision number of the knowledge page in view.",
    )
    title: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=KNOWLEDGE_VIEW_TITLE_MAX_CHARS,
        description="Page title (replaced by the gateway with the title from KnowledgeService.read).",
    )
    section_heading: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=KNOWLEDGE_VIEW_SECTION_HEADING_MAX_CHARS,
        description="Heading of the section currently in view.",
    )
    section_slug: Optional[str] = Field(
        default=None,
        pattern=KNOWLEDGE_VIEW_SECTION_SLUG_PATTERN,
        description="Slug of the section currently in view.",
    )
    section_pinned: bool = Field(
        default=False,
        description="True when the person pinned the active section in the Ask window.",
    )
    blocks_in_view: list[KnowledgeViewBlock] = Field(
        default_factory=list,
        max_length=KNOWLEDGE_VIEW_MAX_BLOCKS,
        description="Up to KNOWLEDGE_VIEW_MAX_BLOCKS visible blocks in the active section.",
    )
    selection: Optional[KnowledgeViewSelection] = Field(
        default=None,
        description="Text the person highlighted on the page, when present.",
    )

    @property
    def space(self) -> KnowledgeSpace:
        space_text, _, _ = self.page.partition("/")
        return KnowledgeSpace(space_text)

    @property
    def slug(self) -> str:
        _, _, slug = self.page.partition("/")
        return slug

    @field_validator("page", mode="before")
    @classmethod
    def _validate_page(cls, value: Any) -> str:
        text = _check_clean_str(value, field_label="Knowledge page reference")
        if not _PAGE_RE.fullmatch(text):
            raise ValueError(
                f"Knowledge page reference must be 'team/<slug>' or 'personal/<slug>' with a slug of at most {KNOWLEDGE_SLUG_MAX_CHARS} characters."
            )
        return text

    @field_validator("revision", mode="before")
    @classmethod
    def _validate_revision(cls, value: Any) -> int:
        rev = _check_strict_int(value, field_label="Knowledge page revision")
        if rev < KNOWLEDGE_VIEW_REVISION_MIN or rev > KNOWLEDGE_VIEW_REVISION_MAX:
            raise ValueError(
                f"Knowledge page revision must be between {KNOWLEDGE_VIEW_REVISION_MIN} and {KNOWLEDGE_VIEW_REVISION_MAX}."
            )
        return rev

    @field_validator("title", mode="before")
    @classmethod
    def _validate_title(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = _check_clean_str(value, field_label="Knowledge page title")
        if not text.strip():
            raise ValueError("Knowledge page title cannot be empty.")
        if len(text) > KNOWLEDGE_VIEW_TITLE_MAX_CHARS:
            raise ValueError(
                f"Knowledge page title is too long (limit {KNOWLEDGE_VIEW_TITLE_MAX_CHARS} characters)."
            )
        return text

    @field_validator("section_heading", mode="before")
    @classmethod
    def _validate_section_heading(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = _check_clean_str(value, field_label="Section heading")
        if not text.strip():
            raise ValueError("Section heading cannot be empty.")
        if len(text) > KNOWLEDGE_VIEW_SECTION_HEADING_MAX_CHARS:
            raise ValueError(
                f"Section heading is too long (limit {KNOWLEDGE_VIEW_SECTION_HEADING_MAX_CHARS} characters)."
            )
        return text

    @field_validator("section_slug", mode="before")
    @classmethod
    def _validate_section_slug(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = _check_clean_str(value, field_label="Section slug")
        if not _SECTION_SLUG_RE.fullmatch(text):
            raise ValueError(
                f"Section slug must use lowercase letters, digits, or hyphens (limit {KNOWLEDGE_VIEW_SECTION_SLUG_MAX_CHARS} characters)."
            )
        return text

    @field_validator("section_pinned", mode="before")
    @classmethod
    def _validate_section_pinned(cls, value: Any) -> bool:
        return _check_strict_bool(value, field_label="Section pinned flag")

    @field_validator("blocks_in_view", mode="before")
    @classmethod
    def _validate_blocks_in_view(cls, value: Any) -> Any:
        if not isinstance(value, list):
            raise ValueError("Visible blocks must be a list.")
        if len(value) > KNOWLEDGE_VIEW_MAX_BLOCKS:
            raise ValueError(
                f"Too many visible blocks in knowledge view (limit {KNOWLEDGE_VIEW_MAX_BLOCKS})."
            )
        for item in value:
            if not isinstance(item, (Mapping, KnowledgeViewBlock)):
                raise ValueError("Each visible block must be an object with id and label.")
        return value

    @field_validator("selection", mode="before")
    @classmethod
    def _validate_selection(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, (Mapping, KnowledgeViewSelection)):
            raise ValueError("Knowledge view selection must be an object.")
        return value


def _format_validation_error(exc: ValidationError) -> str:
    """Turn a Pydantic ValidationError into one concise plain-language sentence."""

    first = exc.errors()[0] if exc.errors() else None
    if first is None:
        return "Knowledge view is invalid."
    err_type = str(first.get("type") or "")
    loc = first.get("loc") or ()
    if err_type == "extra_forbidden":
        field_name = ".".join(str(part) for part in loc) or "field"
        return f"Knowledge view contains an unsupported field: {field_name}."
    if err_type == "missing":
        field_name = ".".join(str(part) for part in loc) or "field"
        return f"Knowledge view is missing required field: {field_name}."
    msg = str(first.get("msg") or "").strip()
    if msg.startswith("Value error, "):
        msg = msg[len("Value error, ") :].strip()
    return msg or "Knowledge view is invalid."


def parse_knowledge_view(raw: Any) -> KnowledgeView:
    """Strictly parse and validate a raw ``knowledge_view`` payload with plain-language errors.

    Accepts a mapping or any Pydantic ``BaseModel`` (including generated wire
    ``models.KnowledgeView`` instances via ``model_dump(mode="json", by_alias=True)``,
    which leaves out unset wire sentinel fields without importing the wire package).
    Shared by the gateway HTTP handler, thread guidance submission, wire decoders,
    and the aesthetic preview server so every entry point enforces identical bounds.
    """

    if isinstance(raw, BaseModel):
        # Dump with mode="json" so generated WireModel instances drop MISSING sentinels
        # and mutated KnowledgeView instances are re-validated from scratch.
        raw_mapping: Any = raw.model_dump(mode="json", by_alias=True)
    elif isinstance(raw, Mapping):
        raw_mapping = dict(raw)
    else:
        raise KnowledgeViewValidationError("Knowledge view must be a JSON object.")
    try:
        return KnowledgeView.model_validate(raw_mapping)
    except ValidationError as exc:
        raise KnowledgeViewValidationError(_format_validation_error(exc)) from exc


def encode_knowledge_view(
    view: KnowledgeView | BaseModel | Mapping[str, Any] | None,
) -> Optional[dict[str, Any]]:
    """Encode ``KnowledgeView`` into the canonical ``common.schema.json#/$defs/knowledge_view`` dict.

    Returns ``None`` only when ``view`` is ``None``. Raises
    ``KnowledgeViewValidationError`` for any unsupported type or invalid value so
    callers and request-digest computation never confuse an unreadable view with
    an absent one. Shared by inline wire frames, ``work.root_request`` blobs,
    top-level redispatch, and ``access_control.ownership.request_context_id``.
    """

    if view is None:
        return None
    parsed = parse_knowledge_view(view)

    encoded: dict[str, Any] = {
        "page": parsed.page,
        "revision": parsed.revision,
    }
    if parsed.title is not None:
        encoded["title"] = parsed.title
    if parsed.section_heading is not None:
        encoded["section_heading"] = parsed.section_heading
    if parsed.section_slug is not None:
        encoded["section_slug"] = parsed.section_slug
    if parsed.section_pinned:
        encoded["section_pinned"] = True
    if parsed.blocks_in_view:
        encoded["blocks_in_view"] = [
            {"id": block.id, "label": block.label}
            for block in parsed.blocks_in_view
        ]
    if parsed.selection is not None:
        sel: dict[str, Any] = {
            "text": parsed.selection.text,
            "char_count": parsed.selection.char_count,
            "shortened": bool(parsed.selection.shortened),
        }
        if parsed.selection.block_id is not None:
            sel["block_id"] = parsed.selection.block_id
        encoded["selection"] = sel
    return encoded


def decode_knowledge_view(raw: Any) -> Optional[KnowledgeView]:
    """Decode a wire model, mapping, or blob ``knowledge_view`` into a canonical ``KnowledgeView``.

    Returns ``None`` only for ``None``; raises ``KnowledgeViewValidationError``
    for unsupported types or invalid payloads so receivers decide explicitly
    whether to refuse the frame or log and drop the view.
    """

    if raw is None:
        return None
    return parse_knowledge_view(raw)


__all__ = [
    "KNOWLEDGE_VIEW_BLOCK_ID_MAX_CHARS",
    "KNOWLEDGE_VIEW_BLOCK_ID_PATTERN",
    "KNOWLEDGE_VIEW_BLOCK_LABEL_MAX_CHARS",
    "KNOWLEDGE_VIEW_MAX_BLOCKS",
    "KNOWLEDGE_VIEW_PAGE_PATTERN",
    "KNOWLEDGE_VIEW_REVISION_MAX",
    "KNOWLEDGE_VIEW_REVISION_MIN",
    "KNOWLEDGE_VIEW_SECTION_HEADING_MAX_CHARS",
    "KNOWLEDGE_VIEW_SECTION_SLUG_MAX_CHARS",
    "KNOWLEDGE_VIEW_SECTION_SLUG_PATTERN",
    "KNOWLEDGE_VIEW_SELECTION_CHAR_COUNT_MAX",
    "KNOWLEDGE_VIEW_SELECTION_MAX_CHARS",
    "KNOWLEDGE_VIEW_TITLE_MAX_CHARS",
    "KnowledgeView",
    "KnowledgeViewBlock",
    "KnowledgeViewSelection",
    "KnowledgeViewValidationError",
    "decode_knowledge_view",
    "encode_knowledge_view",
    "parse_knowledge_view",
]

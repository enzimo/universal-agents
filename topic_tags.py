"""Conversation topic tags shared by commands, agent tools, structural tagging, and semantic tagging.

The limits match the topics.* wire contract. Keep validation independent of the
generated models so normal agent startup does not load the transport contract.
"""

from __future__ import annotations

from logging import Logger
import re

from ua_kernel.redaction import SECRET_VALUE_RE, redact_text

TOPIC_TAG_MAX = 64
TOPIC_TAGS_MAX = 20

STRUCTURAL_TAG_PREFIXES: tuple[str, ...] = (
    "repo",
    "pr",
    "issue",
    "obj",
    "sched",
    "kb",
    "worker",
    "tool",
)
STRUCTURAL_TAG_PREFIX_SET: frozenset[str] = frozenset(STRUCTURAL_TAG_PREFIXES)
NOISY_STRUCTURAL_TAG_PREFIXES: frozenset[str] = frozenset({"tool", "worker"})

TAG_KIND_STRUCTURAL = "structural"
TAG_KIND_SEMANTIC = "semantic"
TAG_KIND_MANUAL = "manual"
VALID_TAG_KINDS: frozenset[str] = frozenset(
    {TAG_KIND_STRUCTURAL, TAG_KIND_SEMANTIC, TAG_KIND_MANUAL}
)
TAG_KIND_PRECEDENCE: dict[str, int] = {
    TAG_KIND_SEMANTIC: 1,
    TAG_KIND_STRUCTURAL: 2,
    TAG_KIND_MANUAL: 3,
}

SCOPE_KIND_PERSONAL = "personal"
SCOPE_KIND_TASK = "task"
SCOPE_KIND_TEAM = "team"
VALID_SCOPE_KINDS: frozenset[str] = frozenset(
    {SCOPE_KIND_PERSONAL, SCOPE_KIND_TASK, SCOPE_KIND_TEAM}
)

# Reserved per-turn carrier row for turn-level triage flags (status != 'active' so
# ordinary tag readers never expose it, while departure hold/restore and history
# clean-up cascade over conversation_turn_tags automatically).
TURN_SIGNAL_CARRIER_TAG = "__turn_signals__"
TURN_SIGNAL_CARRIER_STATUS = "signal_meta"

_EXTRA_SECRET_PATTERNS = re.compile(
    r"(?i)"
    r"(?:\bbearer\s+[A-Za-z0-9._~+/-]{8,})"
    r"|(?:\bbasic\s+[A-Za-z0-9+/=]{12,})"
    r"|(?:-----\s*begin\s+[a-z0-9\s]*private\s+key\s*-----)"
    r"|(?:\bAKIA[0-9A-Z]{16}\b)"
    r"|(?:\b(?:password|passwd|secret|api[_-]?key|access[_-]?token|private[_-]?key)\s*[:=]\s*\S+)"
    r"|(?:\[REDACTED\])"
)
_DIGITS_ONLY_RE = re.compile(r"^[1-9][0-9]{0,11}$")
_PATH_VALUE_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*$")
_ID_VALUE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class TopicTagInputError(ValueError):
    """A topic tag or tag list the caller must correct."""


def contains_secret_pattern(raw_value: str) -> bool:
    """Return True if ``raw_value`` matches any credential/secret pattern or redaction marker."""

    text = str(raw_value or "")
    if not text:
        return False
    if SECRET_VALUE_RE.search(text) is not None:
        return True
    if _EXTRA_SECRET_PATTERNS.search(text) is not None:
        return True
    if redact_text(text) != text:
        return True
    return False


def normalize_topic_tag(raw_value: str) -> str:
    raw = str(raw_value or "")
    if contains_secret_pattern(raw):
        raise TopicTagInputError("Topic tag rejected because it matched a secret pattern.")
    normalized = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower())
    normalized = re.sub(r"-+", "-", normalized).strip("-_")
    if not normalized:
        raise TopicTagInputError("Topic tag must contain at least one letter or number.")
    if len(normalized) > TOPIC_TAG_MAX:
        raise TopicTagInputError(f"Topic tags must be {TOPIC_TAG_MAX} characters or fewer.")
    return normalized


def normalize_structural_tag(raw_value: str) -> str:
    """Validate and normalize an exact ``<prefix>:<value>`` structural tag without silent truncation."""

    raw = str(raw_value or "").strip()
    if not raw:
        raise TopicTagInputError("Structural tag must not be empty.")
    if contains_secret_pattern(raw):
        raise TopicTagInputError("Structural tag rejected because it matched a secret pattern.")
    if ":" not in raw:
        raise TopicTagInputError("Structural tag must have the form '<prefix>:<value>'.")
    raw_prefix, raw_val = raw.split(":", 1)
    prefix = raw_prefix.strip().lower()
    if prefix not in STRUCTURAL_TAG_PREFIX_SET:
        raise TopicTagInputError(f"Unsupported structural tag prefix: {prefix!r}.")

    value = raw_val.strip().lower()
    if prefix in {"pr", "issue"}:
        value = value.lstrip("#")
        if not _DIGITS_ONLY_RE.match(value):
            raise TopicTagInputError(f"Structural tag '{prefix}' requires a positive integer.")
    elif prefix in {"repo", "kb"}:
        value = re.sub(r"/{2,}", "/", value).strip("/")
        if not value or ".." in value.split("/") or not _PATH_VALUE_RE.match(value):
            raise TopicTagInputError(f"Structural tag '{prefix}' has an invalid path/slug value.")
    else:
        value = re.sub(r"[^a-z0-9._-]+", "-", value).strip("-._")
        if not value or not _ID_VALUE_RE.match(value):
            raise TopicTagInputError(f"Structural tag '{prefix}' has an invalid identifier value.")

    candidate = f"{prefix}:{value}"
    if len(candidate) > TOPIC_TAG_MAX:
        raise TopicTagInputError(
            f"Structural tag exceeds {TOPIC_TAG_MAX} characters and must be dropped rather than truncated."
        )
    if contains_secret_pattern(candidate):
        raise TopicTagInputError("Structural tag rejected because it matched a secret pattern.")
    return candidate


def normalize_tag_for_kind(raw_value: str, *, tag_kind: str = TAG_KIND_SEMANTIC) -> str:
    """Normalize a tag according to its ``tag_kind`` ('structural', 'semantic', or 'manual')."""

    clean_kind = str(tag_kind or TAG_KIND_SEMANTIC).strip().lower()
    if clean_kind not in VALID_TAG_KINDS:
        raise TopicTagInputError(f"Unsupported tag_kind: {clean_kind!r}.")
    if clean_kind == TAG_KIND_STRUCTURAL:
        return normalize_structural_tag(raw_value)
    return normalize_topic_tag(raw_value)


def is_structural_tag(tag: str) -> bool:
    """Return True if ``tag`` uses one of the exact structural tag prefixes."""

    if ":" not in str(tag or ""):
        return False
    prefix = str(tag).split(":", 1)[0].strip().lower()
    return prefix in STRUCTURAL_TAG_PREFIX_SET


def is_noisy_structural_tag(tag: str) -> bool:
    """Return True for high-frequency structural tags (``tool:``, ``worker:``) excluded from free-text search."""

    if ":" not in str(tag or ""):
        return False
    prefix = str(tag).split(":", 1)[0].strip().lower()
    return prefix in NOISY_STRUCTURAL_TAG_PREFIXES


def normalize_search_filter_tag(raw_value: str) -> str:
    """Normalize an explicit search filter tag, preserving exact structural ``prefix:value`` tags."""

    raw = str(raw_value or "").strip()
    if ":" in raw:
        prefix = raw.split(":", 1)[0].strip().lower()
        if prefix in STRUCTURAL_TAG_PREFIX_SET:
            return normalize_structural_tag(raw)
    return normalize_topic_tag(raw)


def normalize_topic_tags(tags: list[str]) -> list[str]:
    if not 1 <= len(tags) <= TOPIC_TAGS_MAX:
        raise TopicTagInputError(f"Use between 1 and {TOPIC_TAGS_MAX} topic tags at a time.")
    return list(dict.fromkeys(normalize_topic_tag(tag) for tag in tags))


def extract_topic_tags(text: str, logger: Logger) -> list[str]:
    """Explicit hashtags from ordinary prose; invalid ones are skipped without quoting their text."""

    tags: list[str] = []
    for raw in re.findall(r"#([A-Za-z0-9_-]+)", text):
        try:
            tag = normalize_topic_tag(raw)
        except TopicTagInputError:
            logger.warning("Skipped an invalid automatic topic tag. event=topic_tag_skipped length=%s", len(raw))
            continue
        if tag not in tags:
            tags.append(tag)
    return tags

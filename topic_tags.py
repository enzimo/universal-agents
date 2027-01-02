"""Conversation topic tags shared by commands, agent tools, structural tagging, and semantic tagging.

The limits match the topics.* wire contract. Keep validation independent of the
generated models so normal agent startup does not load the transport contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from logging import Logger
import re
from typing import Any, Optional

from ua_kernel.redaction import redact_text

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

ALLOWED_TURN_SIGNAL_BOOL_KEYS: frozenset[str] = frozenset(
    {
        "is_ephemeral_chatter",
        "has_decision_or_change",
        "has_open_loop",
        "possible_retraction",
    }
)

# High-confidence provider/token secret patterns that avoid false positives on
# ordinary English topic phrases like "basic authentication", "bearer instruments",
# or "sk-learn-pipeline-tuning".
_HIGH_CONFIDENCE_SECRET_RE = re.compile(
    r"(?i)"
    r"\b(?:ghp|github_pat|glpat|xox[baprs]|stb|acu|aca)_[A-Za-z0-9_=-]{12,}\b"
    r"|\bxox[baprs]-[A-Za-z0-9-]{12,}\b"
    r"|\bsk_(?:live|test)_[A-Za-z0-9]{12,}\b"
    r"|\b[A-Za-z0-9_-]{32,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b"
    r"|\bAIza[A-Za-z0-9_-]{30,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|-----\s*begin\s+[a-z0-9\s]*private\s+key\s*-----"
    r"|\bauthorization\s*:\s*(?:bearer|basic)\s+\S+"
    r"|\bbearer\s+(?=[A-Za-z0-9._~+/=-]*[0-9._~+/=-])[A-Za-z0-9._~+/=-]{16,}"
    r"|\bbasic\s+(?:[A-Za-z0-9+/]{12,}={1,2}|(?=[A-Za-z0-9+/]*[A-Z])(?=[A-Za-z0-9+/]*[a-z])(?=[A-Za-z0-9+/]*[0-9])[A-Za-z0-9+/]{16,})"
    r"|\b(?:password|passwd|secret|api[_-]?key|access[_-]?token|private[_-]?key)\s*[:=]\s*\S+"
    r"|\[REDACTED\]"
)
# Provider API keys starting with sk- or xai-: require either a known key sub-prefix
# (sk-ant-, sk-proj-, sk-or-, sk-live-, sk-test-) or credential-like characters
# (digits) so hyphenated English terms like "sk-learn-pipeline-tuning" pass.
_SK_OR_XAI_SECRET_RE = re.compile(
    r"(?i)\b(?:sk-(?:ant|proj|or|live|test)-[A-Za-z0-9_-]{10,}|(?:sk|xai)-(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{16,})"
)
_DIGITS_ONLY_RE = re.compile(r"^[1-9][0-9]{0,11}$")
_PATH_VALUE_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*$")
_ID_VALUE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class TopicTagInputError(ValueError):
    """A topic tag or tag list the caller must correct."""


def contains_secret_pattern(raw_value: str) -> bool:
    """Return True if ``raw_value`` matches a high-confidence credential/secret pattern or redaction marker."""

    text = str(raw_value or "")
    if not text:
        return False
    if _HIGH_CONFIDENCE_SECRET_RE.search(text) is not None:
        return True
    if _SK_OR_XAI_SECRET_RE.search(text) is not None:
        return True
    return False


_TRUTHY_SIGNAL_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSY_SIGNAL_STRINGS = frozenset({"", "0", "false", "no", "off"})


def _coerce_signal_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUTHY_SIGNAL_STRINGS:
            return True
        if lowered in _FALSY_SIGNAL_STRINGS:
            return False
        return False
    return bool(value)


def sanitize_turn_signal_flags(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and sanitize turn-level triage signal flags to the closed schema."""

    sanitized: dict[str, Any] = {}
    for key in sorted(ALLOWED_TURN_SIGNAL_BOOL_KEYS):
        if key in raw:
            sanitized[key] = _coerce_signal_bool(raw[key])
    if "matched_active_topic_id" in raw:
        raw_topic = raw.get("matched_active_topic_id")
        if raw_topic is None or str(raw_topic).strip() == "":
            sanitized["matched_active_topic_id"] = None
        else:
            topic_text = str(raw_topic).strip()
            if contains_secret_pattern(topic_text) or redact_text(topic_text) != topic_text:
                sanitized["matched_active_topic_id"] = None
            else:
                try:
                    sanitized["matched_active_topic_id"] = normalize_topic_tag(topic_text)
                except TopicTagInputError:
                    sanitized["matched_active_topic_id"] = None
    return sanitized


def normalize_topic_tag(raw_value: str, *, reject_secrets: bool = False) -> str:
    raw = str(raw_value or "")
    if reject_secrets and contains_secret_pattern(raw):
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


def normalize_tag_for_kind(
    raw_value: str,
    *,
    tag_kind: str = TAG_KIND_SEMANTIC,
    reject_secrets: bool = True,
) -> str:
    """Normalize a tag according to its ``tag_kind`` ('structural', 'semantic', or 'manual')."""

    clean_kind = str(tag_kind or TAG_KIND_SEMANTIC).strip().lower()
    if clean_kind not in VALID_TAG_KINDS:
        raise TopicTagInputError(f"Unsupported tag_kind: {clean_kind!r}.")
    if clean_kind == TAG_KIND_STRUCTURAL:
        return normalize_structural_tag(raw_value)
    if clean_kind == TAG_KIND_SEMANTIC and is_structural_tag(raw_value):
        raise TopicTagInputError(
            "Semantic tags must not reuse structural 'prefix:value' tags."
        )
    return normalize_topic_tag(raw_value, reject_secrets=reject_secrets)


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


def expand_search_filter_tags(tags: Optional[Sequence[str]]) -> list[str]:
    """Expand explicit search filter tags to match both exact structural tags and ordinary normalized tags."""

    expanded: list[str] = []
    seen: set[str] = set()
    for raw_tag in tags or ():
        clean = str(raw_tag or "").strip()
        if not clean:
            continue
        candidates: list[str] = []
        if is_structural_tag(clean):
            try:
                candidates.append(normalize_structural_tag(clean))
            except TopicTagInputError:
                pass
        candidates.append(normalize_topic_tag(clean, reject_secrets=False))
        for item in candidates:
            if item not in seen:
                seen.add(item)
                expanded.append(item)
    return expanded


def normalize_search_filter_tag(raw_value: str) -> str:
    """Normalize an explicit search filter tag, preserving valid structural ``prefix:value`` tags."""

    raw = str(raw_value or "").strip()
    if is_structural_tag(raw):
        try:
            return normalize_structural_tag(raw)
        except TopicTagInputError:
            pass
    return normalize_topic_tag(raw, reject_secrets=False)


def normalize_topic_tags(tags: list[str], *, reject_secrets: bool = False) -> list[str]:
    if not 1 <= len(tags) <= TOPIC_TAGS_MAX:
        raise TopicTagInputError(f"Use between 1 and {TOPIC_TAGS_MAX} topic tags at a time.")
    return list(
        dict.fromkeys(normalize_topic_tag(tag, reject_secrets=reject_secrets) for tag in tags)
    )


def extract_topic_tags(text: str, logger: Logger) -> list[str]:
    """Explicit hashtags from ordinary prose; invalid ones are skipped without quoting their text."""

    tags: list[str] = []
    for raw in re.findall(r"#([A-Za-z0-9_-]+)", text):
        try:
            tag = normalize_topic_tag(raw, reject_secrets=True)
        except TopicTagInputError:
            logger.warning("Skipped an invalid automatic topic tag. event=topic_tag_skipped length=%s", len(raw))
            continue
        if tag not in tags:
            tags.append(tag)
    return tags

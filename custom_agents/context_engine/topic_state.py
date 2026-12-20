"""Pure topic-keyed conversation state models, deterministic topic extraction, and heuristic merging.

Shared across outer-loop active working briefs and conversation compaction so both
use the exact same topic keys, assumption resolution, cancellation clearing, and
evidence-backed claim classification.

Conservative evidence invariant:
- Heuristic prose parsing never promotes regex-parsed values into verified claims
  (``evidence_confirmed=False``; rendered as ``stated in turn N`` in unverified claims).
- Verified claims are reserved strictly for structured LLM checkpoint decisions marked
  ``evidence_confirmed=True`` and store-verified artifact references.
- Heuristic prose never overwrites an existing ``evidence_confirmed=True`` decision;
  any newer prose statement or ambiguous multi-service turn is recorded visibly in
  ``unconfirmed_changes`` on the active topic (or on every named known topic).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Optional

from pydantic import BaseModel, Field

from custom_agents.saved_output_retention import SavedOutputRetention, with_deleted_outputs_marked

MAX_TOPICS_PER_CHECKPOINT = 20
MAX_ITEMS_PER_TOPIC_LIST = 24
MAX_DECISIONS_PER_TOPIC = 32
DEFAULT_TOPIC_KEY = "general"

# Only explicit structural signals create a new topic; ordinary hyphenated words in prose never do.
_EXPLICIT_TOPIC_RE = re.compile(
    r"(?:^|\n)\s*(?:topic|workstream|service|project|component)\s*[:=]\s*([A-Za-z0-9][A-Za-z0-9_.-]{1,60})",
    re.IGNORECASE,
)
_EXPLICIT_SWITCH_RE = re.compile(
    r"\b(?:switch(?:ing)?\s+to|mov(?:e|ing)\s+(?:on\s+)?to)\s+(?:the\s+)?([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\b",
    re.IGNORECASE,
)
_LEADING_SUBJECT_RE = re.compile(
    r"(?:^|\n)\s*([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\s*:",
    re.IGNORECASE,
)
_SERVICE_NOUN_RE = re.compile(
    r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\s+"
    r"(?:service|worker|daemon|api|app|server|agent|component|pipeline|cluster)\b",
    re.IGNORECASE,
)
_DIRECT_CONFIGURE_RE = re.compile(
    r"\b(?:configure|configuring)\s+(?:the\s+)?([a-z][a-z0-9]*(?:-[a-z0-9]+)+)"
    r"(?=\s*(?:[,.:;!?]|$|with\b|like\b|and\b|or\b|turn\b|[a-z][a-z0-9_.-]*\s*=))",
    re.IGNORECASE,
)
_COMPARISON_OR_EXCLUSION_BEFORE_RE = re.compile(
    r"(?:\b(?:like|unlike|instead\s+of|rather\s+than|compared\s+to|versus|vs\.?|leave|not|except|same\s+as)"
    r"(?:\s+the)?\s+)$",
    re.IGNORECASE,
)
_SLUG_RE = re.compile(r"\b([a-z][a-z0-9]*(?:[-_][a-z0-9]+)+)\b")
_HYPHEN_SLUG_RE = re.compile(r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\b")
_STOP_SLUGS = frozenset(
    {
        "follow-up",
        "next-step",
        "next-steps",
        "read-only",
        "end-to-end",
        "real-time",
        "user-facing",
        "high-level",
        "low-level",
        "well-known",
        "long-term",
        "short-term",
        "long-running",
        "short-running",
        "month-end",
        "year-end",
        "quarter-end",
        "week-end",
        "peak-hours",
        "non-production",
        "start-up",
        "roll-out",
        "rolled-out",
        "re-run",
        "re-try",
        "re-check",
        "re-sync",
        "one-off",
        "one-time",
        "ad-hoc",
        "in-place",
        "built-in",
        "opt-in",
        "opt-out",
        "sign-off",
        "set-up",
        "clean-up",
        "back-up",
        "check-in",
        "stand-up",
        "hand-off",
        "warm-up",
        "scale-up",
        "scale-down",
        "fail-over",
        "cut-over",
        "trade-off",
        "work-around",
        "non-empty",
        "dry-run",
        "task_id",
        "turn_index",
        "user_req",
        "timer_req",
        "not_applicable",
    }
)
_KNOWN_SIMPLE_PARAM_KEYS = frozenset(
    {
        "port",
        "cluster",
        "region",
        "budget",
        "cap",
        "limit",
        "batch",
        "timeout",
        "tag",
        "version",
        "replicas",
        "concurrency",
        "schedule",
        "cron",
        "ttl",
        "memory",
        "cpu",
    }
)
_NON_PARAM_KEYS = frozenset(
    {
        "http",
        "https",
        "note",
        "turn",
        "status",
        "user",
        "assistant",
        "topic",
        "service",
        "project",
        "component",
        "workstream",
        "answer",
        "summary",
        "result",
        "error",
        "warning",
        "reason",
        "goal",
        "goals",
        "decision",
        "decisions",
        "action",
        "actions",
        "follow-up",
        "next-step",
        "next-steps",
        "it",
        "its",
        "this",
        "that",
        "them",
        "they",
        "these",
        "those",
        "one",
        "ones",
        "value",
        "values",
        "number",
        "amount",
        "thing",
        "stuff",
        "default",
        "same",
        "both",
        "all",
        "none",
        "nothing",
        "something",
        "anything",
        "everything",
        "here",
        "there",
        "we",
        "us",
        "you",
        "me",
        "him",
        "her",
        "config",
        "setting",
        "parameter",
    }
)
_NON_PARAM_VALUES = frozenset(
    {
        "the",
        "a",
        "an",
        "to",
        "for",
        "of",
        "in",
        "on",
        "at",
        "by",
        "with",
        "from",
        "and",
        "or",
        "is",
        "are",
        "be",
        "this",
        "that",
        "cancel",
        "cancelled",
        "canceled",
        "update",
        "change",
        "remove",
        "delete",
        "enable",
        "disable",
        "run",
        "check",
        "verify",
        "please",
        "do",
        "don't",
        "not",
        "no",
        "yes",
        "read-only",
    }
)

# Negative lookahead (?!=) prevents matching "Update payments-reconciler to max_batch_size = 10"
# as "payments-reconciler = max_batch_size".
_CHANGED_FROM_TO_RE = re.compile(
    r"\b(?:changed?|updat(?:ed?|ing)|set(?:ting)?|switch(?:ed|ing)?|revis(?:ed?|ing)|"
    r"overrid(?:e|den|ing)|mov(?:ed?|ing)|rais(?:ed?|ing)|lower(?:ed?|ing)|bump(?:ed|ing)?|"
    r"adjust(?:ed|ing)?|configur(?:ed?|ing))\s+"
    r"([a-z][a-z0-9_.-]{1,48})\s+(?:from\s+([^\s,;?!]+)\s+)?to\s+([A-Za-z0-9$./:@_-]+)(?!\s*=)",
    re.IGNORECASE,
)
_KEY_STATE_IS_RE = re.compile(
    r"\b([a-z][a-z0-9_.-]{1,48})\s+"
    r"(?:is\s+(?:now|currently|set\s+to)|was\s+(?:updated|changed|set)\s+to|"
    r"has\s+been\s+(?:updated|changed|set)\s+to|(?:now\s+)?(?:set|updated|changed)\s+to)\s+"
    r"([A-Za-z0-9$./:@_-]+)(?!\s*=)",
    re.IGNORECASE,
)
_EQUALS_ASSIGN_RE = re.compile(
    r"\b([a-z][a-z0-9_.-]{1,48})\s*=\s*([A-Za-z0-9$./:@_-]+)",
    re.IGNORECASE,
)
_COLON_ASSIGN_RE = re.compile(
    r"\b([a-z][a-z0-9_.-]{1,48})\s*:\s*([A-Za-z0-9$./:@_-]+)(?=\s*(?:[,;.)]|\Z))",
    re.IGNORECASE,
)
_ACTION_TARGET_RE = re.compile(
    r"\b(?:set(?:ting)?|changed?|updat(?:ed?|ing)|switch(?:ed|ing)?|revis(?:ed?|ing)|"
    r"overrid(?:e|den|ing)|rais(?:ed?|ing)|lower(?:ed?|ing)|bump(?:ed|ing)?|adjust(?:ed|ing)?|"
    r"cancel(?:led|ed|ing)?|disabl(?:e|ed|ing)|enabl(?:e|ed|ing)|remov(?:e|ed|ing)|"
    r"drop(?:ped|ping)?|abort(?:ed|ing)?|stop(?:ped|ping)?|delet(?:e|ed|ing)|"
    r"decommission(?:ed|ing)?|retir(?:e|ed|ing)|keep(?:ing)?)\s+"
    r"(?:the\s+)?([a-z][a-z0-9_.-]{1,48})\b",
    re.IGNORECASE,
)
_POLITE_REQUEST_RE = re.compile(r"^(?:can|could|would|will)\s+you\b", re.IGNORECASE)
_INTERROGATIVE_START_RE = re.compile(
    r"^(?:should|could|would|can|may|might|shall|do|does|did|is|are|was|were|will|"
    r"what|which|why|how|when|where)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|does\s+not|doesn't|did\s+not|didn't|never|not|avoid|refuse|"
    r"forbid|prohibit|without|should\s+not|shouldn't|must\s+not|mustn't|cannot|can't|"
    r"won't|will\s+not|no\s+longer|skip|reject(?:ed)?|unable\s+to|failed\s+to|could\s+not|"
    r"couldn't|isn't|aren't|wasn't|weren't|hasn't|haven't|stop\s+[a-z]+ing)\b",
    re.IGNORECASE,
)
_HISTORICAL_CLAUSE_RE = re.compile(
    r"\b(?:previously|prior|formerly|earlier|originally|old\s+value|used\s+to\s+be|"
    r"before\s+(?:the\s+)?(?:change|update|edit))\b",
    re.IGNORECASE,
)
_LOCAL_NEGATION_BOUNDARY_RE = re.compile(
    r"[,;\n]|\b(?:but|however|instead|rather\s+than)\b|"
    r"\band\s+(?=(?:set|change|update|switch|revise|override|move|raise|lower|bump|adjust|configure)\b)",
    re.IGNORECASE,
)
_ASSIGNMENT_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|\n+|;|\s*\(\s*|\s*\)\s*|\b(?:but|however)\b|"
    r"\band\b(?=\s+(?:set|change|update|switch|revise|override|configure|give|[a-z][a-z0-9_.-]*\s*=))",
    re.IGNORECASE,
)
_CANCEL_OR_KEEP_VERB_LOOKAHEAD = (
    r"(?:keep|retain|preserve|leave|continue|still\s+need|"
    r"cancel(?:led|ed|ing)?|decommission(?:ed|ing)?|disabl(?:e|ed|ing)|"
    r"do\s+not\s+run|don't\s+run|stop\s+running|drop(?:ped|ping)?|abort(?:ed|ing)?|retir(?:e|ed|ing)|remove\s+cron)"
)
_CANCEL_CLAUSE_SPLIT_RE = re.compile(
    rf"(?<=[.!?])\s+|\n+|;|\b(?:but|however|except|while|whereas|though|although)\b|"
    rf"(?:,\s*|\band\s+)(?={_CANCEL_OR_KEEP_VERB_LOOKAHEAD}\b)",
    re.IGNORECASE,
)
_KEEP_CLAUSE_RE = re.compile(
    r"\b(?:keep|retain|preserve|leave|continue|still\s+need)\b",
    re.IGNORECASE,
)

_CANCEL_MARKERS = (
    "cancel",
    "cancelled",
    "canceled",
    "decommission",
    "decommissioned",
    "disable",
    "disabled",
    "do not run",
    "don't run",
    "stop running",
    "drop ",
    "dropped",
    "abort",
    "aborted",
    "no longer needed",
    "retired",
    "remove cron",
    "removed cron",
)
_RESOLVED_MARKERS = (
    "resolved",
    "superseded",
    "replaced",
    "no longer assume",
    "changed",
    "updated",
    "set to",
    "is now",
    "correction",
    "corrected",
    "switched to",
    "migrated to",
    "upgraded to",
)
_EXPLICIT_RETIRE_ASSUMPTION_MARKERS = (
    "no longer assume",
    "superseded",
)
# Matches simple subject-copula value claims like "database is MySQL 5" or "database is Postgres 16".
_SUBJECT_VALUE_CLAIM_RE = re.compile(
    r"(?:^|[\n.,;:][ \t]*|\b(?:the|our|this)[ \t]+)"
    r"([a-z][a-z0-9_-]{2,32}(?:[ \t]+[a-z][a-z0-9_-]{2,24})?)[ \t]+"
    r"(?:is[ \t]+now|is|uses|runs)[ \t]+"
    r"([A-Za-z0-9][A-Za-z0-9._+-]*(?:[ \t]+[A-Za-z0-9][A-Za-z0-9._+-]*){0,2})"
    r"(?=$|[\n.,;!?)]|[ \t]+(?:and|or|but|for|with|on|in|not|instead)\b)",
    re.IGNORECASE,
)
_STRUCTURED_SUMMARY_HEADERS = frozenset(
    {
        "decision rationale:",
        "active assumptions:",
        "rejected approaches:",
        "open risks:",
        "next-step intent:",
    }
)
_COMPLETION_MARKERS = (
    "completed",
    "finished",
    "done with",
    "already done",
    "closed out",
)
_CONSTRAINT_MARKER_RE = re.compile(
    r"(?<![a-z0-9_-])(?:must|should|need\s+to|required|never|do\s+not|don't|limit|cap)(?![a-z0-9_-])",
    re.IGNORECASE,
)
_TURN_INDEX_CITE_RE = re.compile(r"\bturn(?:_index)?\s*[:=#]?\s*(\d+)\b", re.IGNORECASE)
_TASK_ID_CITE_RE = re.compile(r"\btask_id\s*[:=]\s*([A-Za-z0-9_.:-]+)", re.IGNORECASE)
_ATTACHMENT_ID_CITE_RE = re.compile(r"\battachment_id\s*[:=]\s*([A-Za-z0-9_.:-]+)", re.IGNORECASE)
_MEMORY_ID_CITE_RE = re.compile(r"\b(coremem|usermem)\s*[:#]\s*(\d+)\b", re.IGNORECASE)


class TopicDecision(BaseModel):
    key: str = ""
    value: str = ""
    turn_index: Optional[int] = None
    task_id: Optional[str] = None
    rationale: str = ""
    evidence_confirmed: bool = False


class TopicArtifactRef(BaseModel):
    artifact_type: str = "artifact"
    storage_path: str = ""
    summary_text: str = ""
    turn_index: Optional[int] = None


class TopicState(BaseModel):
    topic_key: str = DEFAULT_TOPIC_KEY
    title: str = DEFAULT_TOPIC_KEY
    status: str = "active"
    last_turn_index: int = 0
    goals: list[str] = Field(default_factory=list)
    decisions: list[TopicDecision] = Field(default_factory=list)
    rationales: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    active_assumptions: list[str] = Field(default_factory=list)
    resolved_assumptions: list[str] = Field(default_factory=list)
    unconfirmed_changes: list[str] = Field(default_factory=list)
    important_facts: list[str] = Field(default_factory=list)
    tool_results: list[str] = Field(default_factory=list)
    artifacts: list[TopicArtifactRef] = Field(default_factory=list)
    rejected_approaches: list[str] = Field(default_factory=list)
    open_risks: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    pending_user_asks: list[str] = Field(default_factory=list)
    cancelled_items: list[str] = Field(default_factory=list)
    current_state: str = ""
    next_step_intent: str = ""


class TopicCheckpointCitations(BaseModel):
    turn_indexes: list[int] = Field(default_factory=list)
    task_ids: list[str] = Field(default_factory=list)
    attachment_ids: list[str] = Field(default_factory=list)
    artifact_manifest_paths: list[str] = Field(default_factory=list)
    memory_ids: list[str] = Field(default_factory=list)


class StructuredTopicCheckpoint(BaseModel):
    schema_version: int = 1
    active_topic: str = DEFAULT_TOPIC_KEY
    topics: dict[str, TopicState] = Field(default_factory=dict)
    citations: TopicCheckpointCitations = Field(default_factory=TopicCheckpointCitations)
    summary_markdown: str = ""


def normalize_topic_key(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", str(raw or "").strip().lower()).strip("-._")
    return cleaned[:60] if cleaned else DEFAULT_TOPIC_KEY


def _clean_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _truncate(text: str, limit: int) -> str:
    cleaned = _clean_text(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _norm_item_key(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _dedupe_newest_cap(values: Sequence[str], *, limit: int = MAX_ITEMS_PER_TOPIC_LIST) -> tuple[list[str], bool]:
    seen: set[str] = set()
    kept_rev: list[str] = []
    for raw in reversed(values):
        item = _clean_text(raw)
        key = _norm_item_key(item)
        if not key or key in seen:
            continue
        seen.add(key)
        kept_rev.append(item)
    kept_rev.reverse()
    if limit <= 0:
        return [], bool(kept_rev)
    if len(kept_rev) > limit:
        return kept_rev[-limit:], True
    return kept_rev, False


def _extract_bullets(summary_text: str, header: str) -> list[str]:
    lines = [line.rstrip() for line in (summary_text or "").splitlines()]
    collected: list[str] = []
    in_section = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == header:
            in_section = True
            continue
        if in_section and not stripped.startswith("- "):
            break
        if in_section and stripped.startswith("- "):
            collected.append(stripped[2:].strip())
    return collected


def _strip_bullet_section(summary_text: str, header: str) -> str:
    lines = (summary_text or "").splitlines()
    kept: list[str] = []
    in_section = False
    for line in lines:
        stripped = line.strip()
        if stripped == header:
            in_section = True
            continue
        if in_section:
            if not stripped or stripped.startswith("- "):
                continue
            in_section = False
        kept.append(line)
    return "\n".join(kept).strip()


def _split_assignment_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for raw in _ASSIGNMENT_CLAUSE_SPLIT_RE.split(str(text or "")):
        cleaned = _clean_text(raw).strip("()")
        if cleaned:
            clauses.append(cleaned)
    return clauses


def _split_cancel_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for raw in _CANCEL_CLAUSE_SPLIT_RE.split(str(text or "")):
        cleaned = _clean_text(raw)
        if cleaned:
            clauses.append(cleaned)
    return clauses


def _is_question_sentence(sentence: str) -> bool:
    stripped = str(sentence or "").strip()
    if not stripped:
        return False
    if _POLITE_REQUEST_RE.match(stripped):
        return False
    if stripped.endswith("?"):
        return True
    return bool(_INTERROGATIVE_START_RE.match(stripped))


def _is_negated_before(sentence: str, match_start: int) -> bool:
    prefix = sentence[:match_start]
    parts = _LOCAL_NEGATION_BOUNDARY_RE.split(prefix)
    local_prefix = parts[-1] if parts else prefix
    return bool(_NEGATION_RE.search(local_prefix))


def _contains_identifier(text: str, identifier: str) -> bool:
    if not text or not identifier:
        return False
    return bool(re.search(rf"(?<![a-z0-9_-]){re.escape(identifier.lower())}(?![a-z0-9_-])", text.lower()))


def _slugs_in_text(text: str) -> set[str]:
    return {
        match.group(1).lower()
        for match in _SLUG_RE.finditer(str(text or "").lower())
        if match.group(1).lower() not in _STOP_SLUGS
    }


def _tokens_for_match(text: str, *, exclude: Collection[str] = ()) -> set[str]:
    excluded = {str(item).lower() for item in exclude if item}
    return {
        tok
        for tok in re.findall(r"[a-z0-9][a-z0-9_-]{2,}", str(text or "").lower())
        if tok
        not in {
            "the",
            "and",
            "for",
            "with",
            "that",
            "this",
            "from",
            "will",
            "next",
            "step",
            "steps",
            "plan",
            "cancel",
            "cancelled",
            "canceled",
            "disable",
            "disabled",
            "enable",
            "enabled",
            "remove",
            "removed",
            "drop",
            "dropped",
            "abort",
            "aborted",
            "stop",
            "stopped",
            "job",
            "cron",
        }
        and tok not in excluded
    }


def _extract_non_topic_identifiers(text: str) -> set[str]:
    """Identify parameter keys, values, and action targets that must never become topics."""

    non_topics: set[str] = set()
    for match in _EQUALS_ASSIGN_RE.finditer(text or ""):
        non_topics.add(match.group(1).strip().lower())
        non_topics.add(match.group(2).strip().rstrip(".,;!?)").lower())
    for match in _CHANGED_FROM_TO_RE.finditer(text or ""):
        non_topics.add(match.group(1).strip().lower())
        if match.group(2):
            non_topics.add(match.group(2).strip().rstrip(".,;!?)").lower())
        non_topics.add(match.group(3).strip().rstrip(".,;!?)").lower())
    for match in _KEY_STATE_IS_RE.finditer(text or ""):
        non_topics.add(match.group(1).strip().lower())
        non_topics.add(match.group(2).strip().rstrip(".,;!?)").lower())
    for match in _ACTION_TARGET_RE.finditer(text or ""):
        non_topics.add(match.group(1).strip().lower())
    return non_topics


def _is_valid_new_subject(candidate: str, *, non_topic_ids: Collection[str]) -> bool:
    norm = str(candidate or "").strip().lower()
    if len(norm) < 4 or "_" in norm:
        return False
    if norm in _STOP_SLUGS or norm in _NON_PARAM_KEYS or norm in non_topic_ids:
        return False
    if norm.startswith("task-") or norm.startswith("conv-"):
        return False
    return True


def _is_comparison_or_exclusion(text: str, match_start: int) -> bool:
    return bool(_COMPARISON_OR_EXCLUSION_BEFORE_RE.search(text[:match_start]))


def _extract_explicit_subjects(
    text: str,
    *,
    known_topics: Collection[str],
    non_topic_ids: Collection[str],
) -> list[str]:
    """Return structurally explicit topic/service subjects in ``text`` (never arbitrary hyphenated words)."""

    if not text:
        return []
    hits: list[tuple[int, str]] = []
    seen: set[str] = set()

    def _add(pos: int, name: str) -> None:
        norm = normalize_topic_key(name)
        if norm == DEFAULT_TOPIC_KEY or norm in seen:
            return
        seen.add(norm)
        hits.append((pos, norm))

    for pattern in (_EXPLICIT_TOPIC_RE, _EXPLICIT_SWITCH_RE):
        for match in pattern.finditer(text):
            cand = match.group(1).strip().lower()
            if _is_valid_new_subject(cand, non_topic_ids=non_topic_ids) or cand in known_topics:
                _add(match.start(1), cand)

    for pattern in (_LEADING_SUBJECT_RE, _SERVICE_NOUN_RE, _DIRECT_CONFIGURE_RE):
        for match in pattern.finditer(text):
            cand = match.group(1).strip().lower()
            if _is_comparison_or_exclusion(text, match.start(1)):
                continue
            if _is_valid_new_subject(cand, non_topic_ids=non_topic_ids) or cand in known_topics:
                _add(match.start(1), cand)

    for known in sorted({t for t in known_topics if t and t != DEFAULT_TOPIC_KEY}, key=len, reverse=True):
        for match in re.finditer(rf"(?<![a-z0-9_-]){re.escape(known)}(?![a-z0-9_-])", text.lower()):
            if _is_comparison_or_exclusion(text, match.start()):
                continue
            _add(match.start(), known)

    hits.sort(key=lambda item: item[0])
    return [name for _pos, name in hits]


def _unknown_hyphenated_candidates(
    text: str,
    *,
    known_topics: Collection[str],
    explicit_subjects: Collection[str],
    non_topic_ids: Collection[str],
) -> set[str]:
    """Return hyphenated words in ``text`` that might name an unrecognized service."""

    known_all = {t.lower() for t in (*known_topics, *explicit_subjects) if t}
    unknown: set[str] = set()
    for match in _HYPHEN_SLUG_RE.finditer(str(text or "").lower()):
        cand = match.group(1)
        if cand in known_all or not _is_valid_new_subject(cand, non_topic_ids=non_topic_ids):
            continue
        unknown.add(cand)
    return unknown


def _extract_single_clause_params(
    clause: str,
    *,
    exclude_keys: Collection[str] = (),
) -> list[tuple[str, Optional[str], str]]:
    """Extract parameter assignments from one non-question, non-historical clause (last wins)."""

    if not clause or _is_question_sentence(clause) or _HISTORICAL_CLAUSE_RE.search(clause):
        return []
    excluded = {str(k).strip().lower() for k in exclude_keys if k}
    candidates: list[tuple[int, int, str, Optional[str], str]] = []

    for match in _CHANGED_FROM_TO_RE.finditer(clause):
        if _is_negated_before(clause, match.start()):
            continue
        key = match.group(1).strip().lower()
        old_val = match.group(2).strip().rstrip(".,;!?)") if match.group(2) else None
        new_val = match.group(3).strip().rstrip(".,;!?)")
        if (
            key
            and new_val
            and key not in _NON_PARAM_KEYS
            and key not in excluded
            and new_val.lower() not in _NON_PARAM_VALUES
        ):
            candidates.append((match.start(), 0, key, old_val, new_val))

    for match in _KEY_STATE_IS_RE.finditer(clause):
        if _is_negated_before(clause, match.start()):
            continue
        key = match.group(1).strip().lower()
        new_val = match.group(2).strip().rstrip(".,;!?)")
        if (
            key
            and new_val
            and key not in _NON_PARAM_KEYS
            and key not in excluded
            and new_val.lower() not in _NON_PARAM_VALUES
            and ("_" in key or "-" in key or key in _KNOWN_SIMPLE_PARAM_KEYS)
        ):
            candidates.append((match.start(), 1, key, None, new_val))

    for match in _EQUALS_ASSIGN_RE.finditer(clause):
        if _is_negated_before(clause, match.start()):
            continue
        key = match.group(1).strip().lower()
        new_val = match.group(2).strip().rstrip(".,;!?)")
        if (
            key
            and new_val
            and key not in _NON_PARAM_KEYS
            and key not in excluded
            and new_val.lower() not in _NON_PARAM_VALUES
            and ("_" in key or "-" in key or key in _KNOWN_SIMPLE_PARAM_KEYS)
        ):
            candidates.append((match.start(), 2, key, None, new_val))

    for match in _COLON_ASSIGN_RE.finditer(clause):
        if _is_negated_before(clause, match.start()):
            continue
        key = match.group(1).strip().lower()
        new_val = match.group(2).strip().rstrip(".,;!?)")
        if (
            key
            and new_val
            and key not in _NON_PARAM_KEYS
            and key not in excluded
            and new_val.lower() not in _NON_PARAM_VALUES
            and ("_" in key or key in _KNOWN_SIMPLE_PARAM_KEYS)
        ):
            candidates.append((match.start(), 3, key, None, new_val))

    candidates.sort(key=lambda item: (item[0], item[1]))
    ordered_keys: list[str] = []
    by_key: dict[str, tuple[Optional[str], str]] = {}
    for _pos, _prio, key, old_val, new_val in candidates:
        if key in by_key:
            prev_old, _prev_new = by_key[key]
            by_key[key] = (prev_old or old_val, new_val)
            ordered_keys.remove(key)
        else:
            by_key[key] = (old_val, new_val)
        ordered_keys.append(key)
    return [(key, by_key[key][0], by_key[key][1]) for key in ordered_keys]


def _match_existing_topic_by_held_state(
    turn_text: str,
    *,
    existing_topics: Mapping[str, TopicState],
    active_topic: Optional[str],
) -> Optional[str]:
    if not existing_topics or not turn_text:
        return None
    turn_slugs = _slugs_in_text(turn_text)
    turn_tokens = _tokens_for_match(turn_text)
    best_key: Optional[str] = None
    best_rank: tuple[int, int, int, str] = (0, 0, -1, "")

    for topic_key, topic in existing_topics.items():
        score = 0
        for dec in topic.decisions:
            if dec.key and _contains_identifier(turn_text, dec.key):
                score += 10
        held_texts = [
            topic.next_step_intent,
            *topic.active_assumptions,
            *topic.pending_user_asks,
            *(art.storage_path for art in topic.artifacts),
        ]
        for held in held_texts:
            if not held:
                continue
            held_slugs = _slugs_in_text(held)
            if turn_slugs & held_slugs:
                score += 8
            elif len(turn_tokens & _tokens_for_match(held, exclude=(topic_key,))) >= 2:
                score += 3
        if score <= 0:
            continue
        rank = (score, 1 if topic_key == active_topic else 0, int(topic.last_turn_index), topic_key)
        if rank > best_rank:
            best_rank = rank
            best_key = topic_key
    return best_key


def _resolve_topic_with_source(
    turn: Mapping[str, Any],
    *,
    turn_tags: Sequence[str] = (),
    known_topics: Sequence[str] = (),
    existing_topics: Optional[Mapping[str, TopicState]] = None,
    active_topic: Optional[str] = None,
) -> tuple[str, bool, tuple[str, ...]]:
    """Return ``(topic_key, explicitly_named_in_request, explicit_request_subjects)``."""

    for tag in turn_tags:
        normalized = normalize_topic_key(tag)
        if normalized != DEFAULT_TOPIC_KEY:
            return normalized, True, (normalized,)

    request_text = str(turn.get("problem_text") or "")
    request_summary = str(turn.get("user_request_summary") or "")
    combined = "\n".join(
        str(turn.get(field) or "")
        for field in ("problem_text", "user_request_summary", "final_answer_text", "context_summary_text")
    )
    explicit = _EXPLICIT_TOPIC_RE.search(combined)
    if explicit:
        norm = normalize_topic_key(explicit.group(1))
        return norm, True, (norm,)

    non_topic_ids = _extract_non_topic_identifiers(combined)
    all_known = {
        t
        for t in (*known_topics, *(existing_topics.keys() if existing_topics else ()))
        if t and t != DEFAULT_TOPIC_KEY
    }

    for text_part in (request_text, request_summary):
        if not text_part:
            continue
        sw = _EXPLICIT_SWITCH_RE.search(text_part)
        if sw and (_is_valid_new_subject(sw.group(1), non_topic_ids=non_topic_ids) or sw.group(1).lower() in all_known):
            norm = normalize_topic_key(sw.group(1))
            return norm, True, (norm,)

    request_subjects = _extract_explicit_subjects(
        "\n".join(part for part in (request_text, request_summary) if part),
        known_topics=all_known,
        non_topic_ids=non_topic_ids,
    )
    if request_subjects:
        return request_subjects[-1], True, tuple(request_subjects)

    if existing_topics:
        held_match = _match_existing_topic_by_held_state(
            combined,
            existing_topics=existing_topics,
            active_topic=active_topic,
        )
        if held_match:
            return held_match, False, ()

    if active_topic and (active_topic != DEFAULT_TOPIC_KEY or (existing_topics and active_topic in existing_topics)):
        return active_topic, False, ()

    for known in sorted(all_known, key=len, reverse=True):
        if _contains_identifier(combined, known):
            return known, False, ()
    return DEFAULT_TOPIC_KEY, False, ()


def extract_topic_key(
    turn: Mapping[str, Any],
    *,
    turn_tags: Sequence[str] = (),
    known_topics: Sequence[str] = (),
    existing_topics: Optional[Mapping[str, TopicState]] = None,
    active_topic: Optional[str] = None,
) -> str:
    """Deterministically assign a topic/workstream key for a conversation turn."""

    topic_key, _named, _subjects = _resolve_topic_with_source(
        turn,
        turn_tags=turn_tags,
        known_topics=known_topics,
        existing_topics=existing_topics,
        active_topic=active_topic,
    )
    return topic_key


def _strip_redundant_answer(context_summary_text: str, final_answer_text: str) -> str:
    summary = str(context_summary_text or "").strip()
    answer = str(final_answer_text or "").strip()
    if not summary or not answer:
        return summary
    prefix = f"Answer:\n{answer}"
    if summary == prefix:
        return ""
    if summary.startswith(f"{prefix}\n\n"):
        return summary[len(prefix) :].lstrip()
    return summary


def _sanitize_checkpoint_topic_keys(checkpoint: StructuredTopicCheckpoint) -> StructuredTopicCheckpoint:
    """Normalize every topic key, title, and active_topic to the safe identifier alphabet."""

    sanitized_topics: dict[str, TopicState] = {}
    for raw_key, state in checkpoint.topics.items():
        norm_key = normalize_topic_key(raw_key or state.topic_key)
        clean_state = state.model_copy(
            update={
                "topic_key": norm_key,
                "title": normalize_topic_key(state.title or norm_key),
            }
        )
        existing = sanitized_topics.get(norm_key)
        if existing is None or clean_state.last_turn_index >= existing.last_turn_index:
            sanitized_topics[norm_key] = clean_state
    norm_active = normalize_topic_key(checkpoint.active_topic)
    if sanitized_topics and norm_active not in sanitized_topics:
        norm_active = next(iter(sanitized_topics.keys()))
    return checkpoint.model_copy(update={"active_topic": norm_active, "topics": sanitized_topics})


def coerce_topic_checkpoint(raw: Mapping[str, Any] | StructuredTopicCheckpoint | None) -> StructuredTopicCheckpoint:
    """Coerce stored topic_states_json or a model into a valid, key-sanitized StructuredTopicCheckpoint."""
    if isinstance(raw, StructuredTopicCheckpoint):
        return _sanitize_checkpoint_topic_keys(raw.model_copy(deep=True))
    if not isinstance(raw, Mapping) or not raw:
        return StructuredTopicCheckpoint()
    try:
        parsed = StructuredTopicCheckpoint.model_validate(dict(raw))
    except Exception:
        return StructuredTopicCheckpoint()
    return _sanitize_checkpoint_topic_keys(parsed)


def _upsert_topic_decision(
    decisions: list[TopicDecision],
    decision: TopicDecision,
) -> tuple[list[TopicDecision], bool]:
    """Upsert ``decision`` into ``decisions`` without ever overwriting a confirmed decision with prose."""

    updated: list[TopicDecision] = []
    norm_key = _norm_item_key(decision.key)
    norm_val = _norm_item_key(decision.value)
    for existing in decisions:
        same_key = bool(norm_key and _norm_item_key(existing.key) == norm_key)
        same_val = bool(not norm_key and _norm_item_key(existing.value) == norm_val)
        if same_key or same_val:
            if existing.evidence_confirmed and not decision.evidence_confirmed:
                return decisions, False
            continue
        updated.append(existing)
    updated.append(decision)
    if len(updated) > MAX_DECISIONS_PER_TOPIC:
        updated = updated[-MAX_DECISIONS_PER_TOPIC:]
    return updated, True


def _strip_structured_summary_sections(summary_text: str) -> str:
    """Drop structured subsections already extracted into dedicated topic fields."""
    if not summary_text:
        return ""
    kept: list[str] = []
    skipping_bullets = False
    for raw_line in summary_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            skipping_bullets = False
            continue
        if stripped.lower() in _STRUCTURED_SUMMARY_HEADERS:
            skipping_bullets = True
            continue
        if skipping_bullets and stripped.startswith("- "):
            continue
        skipping_bullets = False
        kept.append(raw_line.rstrip())
    return "\n".join(kept).strip()


def _extract_subject_value_claims(text: str) -> dict[str, str]:
    """Extract normalized ``subject -> value`` claims from simple copula clauses."""
    claims: dict[str, str] = {}
    if not text:
        return claims
    for match in _SUBJECT_VALUE_CLAIM_RE.finditer(text):
        raw_subject = re.sub(r"\s+", " ", match.group(1).strip().lower())
        raw_value = re.sub(r"\s+", " ", match.group(2).strip().lower()).rstrip(".,;!?")
        # Strip leading filler adjectives/preambles captured at clause start.
        raw_subject = re.sub(r"^(?:assume|assuming|the|our|this|that)\s+", "", raw_subject).strip()
        if not raw_subject or not raw_value:
            continue
        if raw_value in {"no", "not", "true", "false", "ok", "okay", "done", "ready", "full", "empty", "no longer"}:
            continue
        if raw_value.startswith("no longer"):
            continue
        claims[raw_subject] = raw_value
    return claims


_CORRECTION_SENTENCE_RE = re.compile(
    r"(?:^|\n|(?<=[.!?])[ \t]+)(?:correction|corrected)[ \t]*:[ \t]*([^\n!?]*?)([.!?](?=[ \t]|$)|$|\n)",
    re.IGNORECASE,
)


def _extract_correction_subject_value_claims(text: str) -> dict[str, str]:
    """Extract ``subject -> value`` claims ONLY from sentences starting with ``Correction: ...``."""
    claims: dict[str, str] = {}
    if not text:
        return claims
    for line_match in _CORRECTION_SENTENCE_RE.finditer(text):
        body = line_match.group(1).strip()
        terminator = line_match.group(2) or ""
        if not body or terminator.startswith("?") or "?" in body:
            continue
        claims.update(_extract_subject_value_claims(body))
    return claims


def _resolve_superseded_assumptions(
    active_assumptions: list[str],
    resolved_assumptions: list[str],
    *,
    param_updates: Sequence[tuple[str, Optional[str], str]],
    turn_text: str,
    turn_index: int,
    protected_confirmed_keys: Collection[str] = (),
) -> tuple[list[str], list[str]]:
    if not active_assumptions:
        return active_assumptions, resolved_assumptions
    lowered_turn = turn_text.lower()
    protected = {str(k).strip().lower() for k in protected_confirmed_keys if str(k).strip()}

    updated_keys = {key for key, _old, _new in param_updates}
    old_values = {old.lower() for _key, old, _new in param_updates if old}
    turn_slugs = _slugs_in_text(lowered_turn)
    explicit_retire = any(marker in lowered_turn for marker in _EXPLICIT_RETIRE_ASSUMPTION_MARKERS)
    turn_claims = _extract_correction_subject_value_claims(turn_text)

    if not (param_updates or explicit_retire or turn_claims):
        return active_assumptions, resolved_assumptions

    still_active: list[str] = []
    resolved = list(resolved_assumptions)
    for assumption in active_assumptions:
        lowered_assumption = assumption.lower()
        if protected and any(_contains_identifier(lowered_assumption, pkey) for pkey in protected):
            still_active.append(assumption)
            continue
        superseded = False
        for key in updated_keys:
            if _contains_identifier(lowered_assumption, key):
                superseded = True
                break
        if not superseded and old_values:
            if any(old_val in lowered_assumption for old_val in old_values):
                superseded = True
        if not superseded and explicit_retire:
            a_tokens = _tokens_for_match(lowered_assumption)
            t_tokens = _tokens_for_match(lowered_turn)
            if len(a_tokens & t_tokens) >= 2 or bool(turn_slugs & a_tokens):
                superseded = True
        if not superseded and turn_claims:
            assumption_claims = _extract_subject_value_claims(assumption)
            for subj, old_val in assumption_claims.items():
                new_val = turn_claims.get(subj)
                if new_val is not None and new_val != old_val:
                    superseded = True
                    break
        if superseded:
            resolved.append(f"{assumption} (resolved at turn {turn_index})")
        else:
            still_active.append(assumption)
    return still_active, resolved


def _active_cancel_and_completion_clauses(turn_text: str) -> tuple[list[str], list[str], set[str]]:
    """Return ``(cancel_clauses, completion_clauses, kept_slugs)`` filtered per clause."""

    cancel_clauses: list[str] = []
    completion_clauses: list[str] = []
    kept_slugs: set[str] = set()

    for clause in _split_cancel_clauses(turn_text):
        lowered = clause.lower()
        keep_match = _KEEP_CLAUSE_RE.search(clause)
        if keep_match is not None and not _is_negated_before(clause, keep_match.start()):
            kept_slugs |= _slugs_in_text(clause[keep_match.end() :])

        matched_cancel = False
        for marker in _CANCEL_MARKERS:
            pos = lowered.find(marker)
            if pos != -1:
                if marker in ("do not run", "don't run", "no longer needed"):
                    matched_cancel = True
                    break
                if not _is_negated_before(clause, pos):
                    matched_cancel = True
                    break
        if matched_cancel:
            cancel_clauses.append(clause)
            continue

        for marker in _COMPLETION_MARKERS:
            pos = lowered.find(marker)
            if pos != -1 and not _is_negated_before(clause, pos):
                completion_clauses.append(clause)
                break

    return cancel_clauses, completion_clauses, kept_slugs


def _clause_matches_item(
    item_text: str,
    clauses: Sequence[str],
    *,
    exclude_topic_key: str = "",
    kept_slugs: Collection[str] = (),
    require_exact_slug: bool = False,
) -> bool:
    if not item_text or not clauses:
        return False
    item_slugs = _slugs_in_text(item_text) - ({exclude_topic_key.lower()} if exclude_topic_key else set())
    if item_slugs and (item_slugs & set(kept_slugs)):
        return False
    item_tokens = _tokens_for_match(item_text, exclude=(exclude_topic_key,))
    for clause in clauses:
        clause_slugs = _slugs_in_text(clause) - ({exclude_topic_key.lower()} if exclude_topic_key else set())
        if item_slugs & clause_slugs:
            return True
        if not require_exact_slug:
            clause_tokens = _tokens_for_match(clause, exclude=(exclude_topic_key,))
            if len(item_tokens & clause_tokens) >= 2:
                return True
    return False


def _apply_cancellations_to_topic(
    topic: TopicState,
    *,
    turn_text: str,
    turn_index: int,
    record_cancelled_item: bool = True,
    is_other_topic: bool = False,
) -> bool:
    """Clear cancelled or completed next-step intents and pending asks on ``topic``."""

    cancel_clauses, completion_clauses, kept_slugs = _active_cancel_and_completion_clauses(turn_text)
    all_closing_clauses = [*cancel_clauses, *completion_clauses]
    if not all_closing_clauses:
        return False

    matched_any = False
    if topic.next_step_intent and _clause_matches_item(
        topic.next_step_intent,
        all_closing_clauses,
        exclude_topic_key=topic.topic_key,
        kept_slugs=kept_slugs,
        require_exact_slug=is_other_topic,
    ):
        topic.next_step_intent = ""
        matched_any = True

    if cancel_clauses and topic.pending_user_asks:
        kept_asks: list[str] = []
        for ask in topic.pending_user_asks:
            if _clause_matches_item(
                ask,
                cancel_clauses,
                exclude_topic_key=topic.topic_key,
                kept_slugs=kept_slugs,
                require_exact_slug=is_other_topic,
            ):
                matched_any = True
                continue
            kept_asks.append(ask)
        topic.pending_user_asks = kept_asks

    if cancel_clauses and (record_cancelled_item or matched_any):
        for cleaned_clause in cancel_clauses:
            topic.cancelled_items.append(f"{_truncate(cleaned_clause, 200)} (turn {turn_index})")

    return matched_any


def _ensure_topic(checkpoint: StructuredTopicCheckpoint, topic_key: str, *, turn_index: int) -> TopicState:
    topic = checkpoint.topics.get(topic_key)
    if topic is None:
        topic = TopicState(topic_key=topic_key, title=topic_key)
        checkpoint.topics[topic_key] = topic
    topic.last_turn_index = max(topic.last_turn_index, turn_index)
    return topic


def merge_topic_states_heuristic(
    existing_checkpoint: Mapping[str, Any] | StructuredTopicCheckpoint | None,
    turns: Sequence[Mapping[str, Any]],
    *,
    turn_tags_by_index: Optional[Mapping[int, Sequence[str]]] = None,
    saved_outputs: Optional[SavedOutputRetention] = None,
) -> tuple[StructuredTopicCheckpoint, set[str]]:
    """Deterministically merge completed turns into topic-keyed checkpoint state.

    Conservative fallback rules:
    - All regex-parsed prose statements are stored as unconfirmed (``evidence_confirmed=False``)
      and rendered as ``stated in turn N`` in unverified claims; verified claims are reserved
      strictly for structured LLM decisions (``evidence_confirmed=True``) and artifact records.
    - Existing ``evidence_confirmed=True`` decisions and their assumptions are never overwritten
      by heuristic prose; newer prose statements are recorded visibly in ``unconfirmed_changes``.
    - Ambiguous turns naming multiple known services or unknown hyphenated names attach the
      unconfirmed note to every named known topic (or the active topic) without inventing bogus topics.
    """

    checkpoint = coerce_topic_checkpoint(existing_checkpoint)
    trimmed_fields: set[str] = set()
    cite_turns = set(checkpoint.citations.turn_indexes)
    cite_tasks = set(checkpoint.citations.task_ids)
    cite_attachments = set(checkpoint.citations.attachment_ids)
    cite_artifacts = set(checkpoint.citations.artifact_manifest_paths)
    cite_memories = set(checkpoint.citations.memory_ids)

    for turn in turns:
        turn_index = int(turn.get("turn_index") or 0)
        task_id = str(turn.get("task_id") or "").strip()
        if turn_index > 0:
            cite_turns.add(turn_index)
        if task_id:
            cite_tasks.add(task_id)

        tags = list((turn_tags_by_index or {}).get(turn_index) or ())
        topic_key, _request_named_topic, explicit_subjects = _resolve_topic_with_source(
            turn,
            turn_tags=tags,
            known_topics=list(checkpoint.topics.keys()),
            existing_topics=checkpoint.topics,
            active_topic=checkpoint.active_topic if checkpoint.topics else None,
        )
        topic = _ensure_topic(checkpoint, topic_key, turn_index=turn_index)
        checkpoint.active_topic = topic_key

        request_text = _clean_text(turn.get("problem_text") or "")
        raw_answer_text = str(turn.get("final_answer_text") or "")
        answer_text = _clean_text(raw_answer_text)
        summary_text = _clean_text(
            _strip_redundant_answer(
                str(turn.get("context_summary_text") or turn.get("turn_summary_text") or ""),
                raw_answer_text,
            )
        )
        clarification_text = _clean_text(turn.get("clarification_summary_text") or "")
        combined_text = "\n".join(part for part in (request_text, summary_text, answer_text, clarification_text) if part)
        summary_without_next = _strip_bullet_section(summary_text, "Next-step intent:")
        cancel_scan_text = "\n".join(
            part for part in (request_text, summary_without_next, answer_text, clarification_text) if part
        )

        for match in _MEMORY_ID_CITE_RE.finditer(combined_text):
            cite_memories.add(f"{match.group(1).lower()}:{match.group(2)}")
        for attachment in turn.get("attachments") or ():
            if isinstance(attachment, Mapping) and attachment.get("attachment_id"):
                cite_attachments.add(str(attachment["attachment_id"]))

        rationale_lines = _extract_bullets(summary_text, "Decision rationale:")
        assumption_lines = _extract_bullets(summary_text, "Active assumptions:")
        rejected_lines = _extract_bullets(summary_text, "Rejected approaches:")
        risk_lines = _extract_bullets(summary_text, "Open risks:")
        next_step_lines = _extract_bullets(summary_text, "Next-step intent:")

        non_topic_ids = _extract_non_topic_identifiers(combined_text)
        known_topic_keys = set(checkpoint.topics.keys()) | set(explicit_subjects)
        unknown_hyphens = _unknown_hyphenated_candidates(
            request_text,
            known_topics=checkpoint.topics.keys(),
            explicit_subjects=explicit_subjects,
            non_topic_ids=non_topic_ids,
        )
        named_known_in_turn = [
            k for k in sorted(checkpoint.topics.keys()) if _contains_identifier(combined_text, k)
        ]

        # Extract per-clause heuristic parameter statements (always evidence_confirmed=False).
        for clause in _split_assignment_clauses(request_text):
            clause_subjects = _extract_explicit_subjects(
                clause,
                known_topics=known_topic_keys,
                non_topic_ids=non_topic_ids,
            )
            clause_unknown = _unknown_hyphenated_candidates(
                clause,
                known_topics=checkpoint.topics.keys(),
                explicit_subjects=clause_subjects,
                non_topic_ids=non_topic_ids,
            )
            clause_params = _extract_single_clause_params(
                clause,
                exclude_keys=known_topic_keys | clause_unknown,
            )
            if not clause_params:
                continue

            # Ambiguous clause (2+ subjects, multi-service turn without explicit single target,
            # or unknown hyphenated candidate): never overwrite, attach visible unconfirmed note
            # to every named known topic or the active topic.
            if (
                len(clause_subjects) >= 2
                or (clause_unknown and not clause_subjects)
                or (len(named_known_in_turn) >= 2 and not clause_subjects)
            ):
                targets = (
                    [k for k in clause_subjects if k in checkpoint.topics]
                    or named_known_in_turn
                    or [topic_key]
                )
                for target_key in dict.fromkeys(targets):
                    target_topic = _ensure_topic(checkpoint, target_key, turn_index=turn_index)
                    for param_key, _old_val, new_val in clause_params:
                        target_topic.unconfirmed_changes.append(
                            f"Stated in turn {turn_index}: {param_key} = {new_val}"
                        )
                continue

            target_key = clause_subjects[0] if len(clause_subjects) == 1 else topic_key
            target_topic = _ensure_topic(checkpoint, target_key, turn_index=turn_index)
            unconfirmed_resolved_params: list[tuple[str, Optional[str], str]] = []
            for param_key, old_val, new_val in clause_params:
                has_confirmed = any(
                    _norm_item_key(dec.key) == param_key and dec.evidence_confirmed
                    for dec in target_topic.decisions
                )
                if has_confirmed or (unknown_hyphens and len(explicit_subjects) == 0):
                    target_topic.unconfirmed_changes.append(
                        f"Stated in turn {turn_index}: {param_key} = {new_val}"
                    )
                    continue
                target_topic.decisions, applied = _upsert_topic_decision(
                    target_topic.decisions,
                    TopicDecision(
                        key=param_key,
                        value=f"{param_key} = {new_val}",
                        turn_index=turn_index or None,
                        task_id=task_id or None,
                        evidence_confirmed=False,
                    ),
                )
                if applied:
                    unconfirmed_resolved_params.append((param_key, old_val, new_val))

            # Only resolve assumptions on topics that did not hold a confirmed value for that key.
            if unconfirmed_resolved_params:
                target_topic.active_assumptions, target_topic.resolved_assumptions = _resolve_superseded_assumptions(
                    target_topic.active_assumptions,
                    target_topic.resolved_assumptions,
                    param_updates=unconfirmed_resolved_params,
                    turn_text=combined_text,
                    turn_index=turn_index,
                )

        # If a request had unknown hyphenated candidates or multiple known services without
        # triggering a parameter match (e.g. possessive phrasing), still record the note visibly.
        if (len(named_known_in_turn) >= 2 or unknown_hyphens) and request_text:
            note = f"Stated in turn {turn_index}: {_truncate(request_text, 180)}"
            targets = named_known_in_turn if len(named_known_in_turn) >= 2 else [topic_key]
            for target_key in dict.fromkeys(targets):
                target_topic = _ensure_topic(checkpoint, target_key, turn_index=turn_index)
                if not any(f"turn {turn_index}" in item for item in target_topic.unconfirmed_changes):
                    target_topic.unconfirmed_changes.append(note)

        # Resolve superseded assumptions on the active topic even for natural-language corrections
        # that do not match key=value syntax (e.g., "Correction: database is Postgres 16"),
        # while never resolving assumptions protected by an evidence_confirmed=True decision.
        if topic.active_assumptions:
            protected_keys = {
                _norm_item_key(dec.key)
                for dec in topic.decisions
                if dec.evidence_confirmed and dec.key
            }
            topic.active_assumptions, topic.resolved_assumptions = _resolve_superseded_assumptions(
                topic.active_assumptions,
                topic.resolved_assumptions,
                param_updates=(),
                turn_text=combined_text,
                turn_index=turn_index,
                protected_confirmed_keys=protected_keys,
            )
            # When ordinary non-correction text states a different value for an active
            # assumption's subject, keep the assumption active and record the differing
            # claim visibly in unconfirmed_changes.
            if topic.active_assumptions and not any(
                f"turn {turn_index}" in item for item in topic.unconfirmed_changes
            ):
                prose_claims = _extract_subject_value_claims(combined_text)
                if prose_claims:
                    for assumption in topic.active_assumptions:
                        assumption_claims = _extract_subject_value_claims(assumption)
                        diff_claims = [
                            f"{subj} is {new_val}"
                            for subj, old_val in assumption_claims.items()
                            if (new_val := prose_claims.get(subj)) is not None and new_val != old_val
                        ]
                        if diff_claims:
                            topic.unconfirmed_changes.append(
                                f"Stated in turn {turn_index}: {_truncate('; '.join(diff_claims), 180)}"
                            )
                            break

        # Apply cancellations to the active topic and (by exact item slug only) any other topic.
        _apply_cancellations_to_topic(
            topic,
            turn_text=cancel_scan_text,
            turn_index=turn_index,
            record_cancelled_item=True,
            is_other_topic=False,
        )
        for other_key, other_topic in checkpoint.topics.items():
            if other_key == topic.topic_key:
                continue
            _apply_cancellations_to_topic(
                other_topic,
                turn_text=cancel_scan_text,
                turn_index=turn_index,
                record_cancelled_item=False,
                is_other_topic=True,
            )

        if request_text:
            topic.goals.append(_truncate(request_text, 240))
            if _CONSTRAINT_MARKER_RE.search(request_text):
                topic.constraints.append(_truncate(request_text, 240))
            if "?" in request_text and not answer_text:
                topic.open_questions.append(_truncate(request_text, 240))
            if any(marker in request_text.lower() for marker in ("please ", "remember to", "pending", "todo", "later")):
                topic.pending_user_asks.append(_truncate(request_text, 240))

        prose_summary = _strip_structured_summary_sections(summary_text)
        if prose_summary:
            topic.important_facts.append(_truncate(prose_summary, 280))
        if answer_text:
            topic.important_facts.append(_truncate(answer_text, 280))
        if clarification_text and "?" in clarification_text:
            topic.open_questions.append(_truncate(clarification_text, 240))

        topic.rationales.extend(_truncate(item, 240) for item in rationale_lines)
        topic.active_assumptions.extend(_truncate(item, 240) for item in assumption_lines)
        topic.rejected_approaches.extend(_truncate(item, 240) for item in rejected_lines)
        topic.open_risks.extend(_truncate(item, 240) for item in risk_lines)

        if next_step_lines:
            candidate_next = _truncate(" ".join(next_step_lines), 280)
            cancel_clauses, _comp_clauses, kept_slugs = _active_cancel_and_completion_clauses(cancel_scan_text)
            if not any(marker in candidate_next.lower() for marker in _CANCEL_MARKERS) and not (
                _clause_matches_item(
                    candidate_next,
                    cancel_clauses,
                    exclude_topic_key=topic.topic_key,
                    kept_slugs=kept_slugs,
                    require_exact_slug=False,
                )
            ):
                topic.next_step_intent = candidate_next

        artifacts = with_deleted_outputs_marked(turn.get("tool_artifact_manifest"), saved_outputs)
        for artifact in artifacts:
            if not isinstance(artifact, Mapping):
                continue
            artifact_type = str(artifact.get("artifact_type") or artifact.get("type") or "artifact")
            storage_path = str(artifact.get("storage_path") or artifact.get("path") or "")
            art_summary = _truncate(str(artifact.get("summary_text") or artifact.get("summary") or ""), 240)
            if art_summary:
                topic.tool_results.append(art_summary)
            if storage_path:
                cite_artifacts.add(storage_path)
                topic.artifacts.append(
                    TopicArtifactRef(
                        artifact_type=artifact_type,
                        storage_path=storage_path,
                        summary_text=art_summary,
                        turn_index=turn_index or None,
                    )
                )

        latest_state = _truncate(answer_text or summary_text or request_text, 260)
        if latest_state:
            topic.current_state = latest_state

    # Bound every topic's lists deterministically.
    for topic in checkpoint.topics.values():
        for field_name in (
            "goals",
            "rationales",
            "constraints",
            "active_assumptions",
            "resolved_assumptions",
            "unconfirmed_changes",
            "important_facts",
            "tool_results",
            "rejected_approaches",
            "open_risks",
            "open_questions",
            "pending_user_asks",
            "cancelled_items",
        ):
            capped, was_trimmed = _dedupe_newest_cap(getattr(topic, field_name), limit=MAX_ITEMS_PER_TOPIC_LIST)
            setattr(topic, field_name, capped)
            if was_trimmed:
                trimmed_fields.add(field_name)
        seen_paths: set[str] = set()
        deduped_artifacts: list[TopicArtifactRef] = []
        for art in reversed(topic.artifacts):
            key = art.storage_path or art.summary_text
            if key in seen_paths:
                continue
            seen_paths.add(key)
            deduped_artifacts.append(art)
        deduped_artifacts.reverse()
        if len(deduped_artifacts) > MAX_ITEMS_PER_TOPIC_LIST:
            deduped_artifacts = deduped_artifacts[-MAX_ITEMS_PER_TOPIC_LIST:]
            trimmed_fields.add("artifacts")
        topic.artifacts = deduped_artifacts

    # Bound total topics by most recent activity while always keeping the active topic.
    if len(checkpoint.topics) > MAX_TOPICS_PER_CHECKPOINT:
        ordered_keys = sorted(
            checkpoint.topics.keys(),
            key=lambda key: (
                key == checkpoint.active_topic,
                checkpoint.topics[key].last_turn_index,
                key,
            ),
            reverse=True,
        )[:MAX_TOPICS_PER_CHECKPOINT]
        checkpoint.topics = {key: checkpoint.topics[key] for key in sorted(ordered_keys)}
        trimmed_fields.add("topics")

    checkpoint.citations = TopicCheckpointCitations(
        turn_indexes=sorted(cite_turns),
        task_ids=sorted(cite_tasks),
        attachment_ids=sorted(cite_attachments),
        artifact_manifest_paths=sorted(cite_artifacts),
        memory_ids=sorted(cite_memories),
    )
    checkpoint.summary_markdown = render_topic_checkpoint_markdown(checkpoint)
    return checkpoint, trimmed_fields


def render_topic_checkpoint_markdown(checkpoint: StructuredTopicCheckpoint | Mapping[str, Any]) -> str:
    """Render a deterministic, topic-keyed checkpoint summary in plain markdown."""
    model = coerce_topic_checkpoint(checkpoint)
    if not model.topics:
        return ""
    blocks: list[str] = []
    ordered_topics = sorted(
        model.topics.values(),
        key=lambda item: (item.topic_key != model.active_topic, -item.last_turn_index, item.topic_key),
    )
    for topic in ordered_topics:
        lines = [f"### Topic: {topic.title or topic.topic_key} (status={topic.status}, last_turn={topic.last_turn_index})"]
        if topic.goals:
            lines.append("Goals:")
            lines.extend(f"- {item}" for item in topic.goals[-8:])
        if topic.decisions:
            lines.append("Active Decisions:")
            for dec in topic.decisions[-12:]:
                suffix = f" [turn {dec.turn_index}]" if dec.turn_index else ""
                tag = "" if dec.evidence_confirmed else " (stated, unconfirmed)"
                dec_key = str(dec.key or "").strip()
                label = (
                    f"{dec_key}: {dec.value}"
                    if dec_key
                    and dec_key.lower() not in {"general", "decision", "item"}
                    and dec_key.lower() not in dec.value.lower()
                    else dec.value
                )
                lines.append(f"- {label}{tag}{suffix}")
        if topic.rationales:
            lines.append("Rationales:")
            lines.extend(f"- {item}" for item in topic.rationales[-6:])
        if topic.unconfirmed_changes:
            lines.append("Unconfirmed / Pending Notes:")
            lines.extend(f"- {item}" for item in topic.unconfirmed_changes[-6:])
        if topic.constraints:
            lines.append("Constraints:")
            lines.extend(f"- {item}" for item in topic.constraints[-8:])
        if topic.active_assumptions:
            lines.append("Active Assumptions:")
            lines.extend(f"- {item}" for item in topic.active_assumptions[-6:])
        if topic.resolved_assumptions:
            lines.append("Resolved / Superseded Assumptions:")
            lines.extend(f"- {item}" for item in topic.resolved_assumptions[-6:])
        if topic.important_facts:
            lines.append("Important Facts:")
            lines.extend(f"- {item}" for item in topic.important_facts[-12:])
        if topic.tool_results:
            lines.append("Tool Results:")
            lines.extend(f"- {item}" for item in topic.tool_results[-6:])
        if topic.artifacts:
            lines.append("Artifacts:")
            for art in topic.artifacts[-8:]:
                detail = f" ({art.summary_text})" if art.summary_text else ""
                lines.append(f"- {art.artifact_type}: {art.storage_path}{detail}")
        if topic.rejected_approaches:
            lines.append("Rejected Approaches:")
            lines.extend(f"- {item}" for item in topic.rejected_approaches[-6:])
        if topic.pending_user_asks:
            lines.append("Pending User Asks:")
            lines.extend(f"- {item}" for item in topic.pending_user_asks[-6:])
        if topic.cancelled_items:
            lines.append("Cancelled / Decommissioned:")
            lines.extend(f"- {item}" for item in topic.cancelled_items[-6:])
        if topic.open_risks:
            lines.append("Open Risks:")
            lines.extend(f"- {item}" for item in topic.open_risks[-6:])
        if topic.open_questions:
            lines.append("Open Questions:")
            lines.extend(f"- {item}" for item in topic.open_questions[-6:])
        if topic.current_state:
            lines.append(f"Current State: {topic.current_state}")
        if topic.next_step_intent:
            lines.append(f"Next Step Intent: {topic.next_step_intent}")
        blocks.append("\n".join(lines))
    if model.citations.memory_ids:
        blocks.append(
            "Referenced Memory IDs: " + ", ".join(model.citations.memory_ids[-16:])
        )
    return "\n\n".join(blocks)


def project_legacy_synopsis(checkpoint: StructuredTopicCheckpoint | Mapping[str, Any]) -> dict[str, Any]:
    """Build a flat synopsis dict view from topic-keyed checkpoint state for existing readers."""
    model = coerce_topic_checkpoint(checkpoint)
    ordered = sorted(model.topics.values(), key=lambda item: (item.last_turn_index, item.topic_key))
    goals: list[str] = []
    decisions: list[str] = []
    rationales: list[str] = []
    constraints: list[str] = []
    active_assumptions: list[str] = []
    important_facts: list[str] = []
    tool_results: list[str] = []
    artifacts: list[str] = []
    rejected_approaches: list[str] = []
    open_risks: list[str] = []
    open_questions: list[str] = []
    current_state = ""
    next_step_intent = ""
    for topic in ordered:
        prefix = f"[{topic.topic_key}] " if len(ordered) > 1 else ""
        goals.extend(f"{prefix}{item}" for item in topic.goals)
        decisions.extend(f"{prefix}{dec.value}" for dec in topic.decisions if dec.evidence_confirmed)
        rationales.extend(f"{prefix}{item}" for item in topic.rationales)
        constraints.extend(f"{prefix}{item}" for item in topic.constraints)
        active_assumptions.extend(f"{prefix}{item}" for item in topic.active_assumptions)
        important_facts.extend(f"{prefix}{item}" for item in topic.important_facts)
        tool_results.extend(f"{prefix}{item}" for item in topic.tool_results)
        artifacts.extend(f"{art.artifact_type}: {art.storage_path}" for art in topic.artifacts if art.storage_path)
        rejected_approaches.extend(f"{prefix}{item}" for item in topic.rejected_approaches)
        open_risks.extend(f"{prefix}{item}" for item in topic.open_risks)
        open_questions.extend(f"{prefix}{item}" for item in topic.open_questions)
        if topic.topic_key == model.active_topic:
            current_state = topic.current_state
            next_step_intent = topic.next_step_intent
    return {
        "goals": _dedupe_newest_cap(goals, limit=40)[0],
        "decisions": _dedupe_newest_cap(decisions, limit=40)[0],
        "rationales": _dedupe_newest_cap(rationales, limit=40)[0],
        "constraints": _dedupe_newest_cap(constraints, limit=40)[0],
        "active_assumptions": _dedupe_newest_cap(active_assumptions, limit=40)[0],
        "important_facts": _dedupe_newest_cap(important_facts, limit=40)[0],
        "tool_results": _dedupe_newest_cap(tool_results, limit=40)[0],
        "artifacts": _dedupe_newest_cap(artifacts, limit=40)[0],
        "rejected_approaches": _dedupe_newest_cap(rejected_approaches, limit=40)[0],
        "open_risks": _dedupe_newest_cap(open_risks, limit=40)[0],
        "open_questions": _dedupe_newest_cap(open_questions, limit=40)[0],
        "current_state": current_state,
        "next_step_intent": next_step_intent,
        "summary_markdown": model.summary_markdown or render_topic_checkpoint_markdown(model),
    }


def extract_evidence_claims(
    checkpoint: StructuredTopicCheckpoint,
    *,
    topic_key: Optional[str] = None,
) -> tuple[list[str], list[str]]:
    """Separate store/LLM-verified claims from heuristic prose statements and open assumptions."""

    target_key = topic_key or checkpoint.active_topic
    topic = checkpoint.topics.get(target_key)
    if topic is None:
        return [], []
    verified: list[str] = []
    stated_unconfirmed: list[str] = []
    for dec in topic.decisions[-8:]:
        if not dec.value:
            continue
        if dec.evidence_confirmed:
            cite = f" (turn {dec.turn_index})" if dec.turn_index else ""
            verified.append(f"{dec.value}{cite}")
        else:
            cite = f" (stated in turn {dec.turn_index})" if dec.turn_index else " (stated)"
            stated_unconfirmed.append(f"{dec.value}{cite}")
    for art in topic.artifacts[-4:]:
        if art.storage_path:
            label = f"{art.artifact_type}: {art.storage_path}"
            if art.summary_text:
                label = f"{label} — {art.summary_text}"
            verified.append(label)
    unverified: list[str] = [
        *topic.unconfirmed_changes[-6:],
        *stated_unconfirmed[-6:],
        *topic.active_assumptions[-6:],
        *topic.open_questions[-4:],
    ]
    return _dedupe_newest_cap(verified, limit=8)[0], _dedupe_newest_cap(unverified, limit=8)[0]


def _coerce_flat_entry(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        parts = [f"{k}={v}" for k, v in value.items() if v not in (None, "")]
        return ", ".join(parts).strip()
    return str(value).strip()


def seed_checkpoint_from_flat_synopsis(
    existing_checkpoint: Mapping[str, Any] | StructuredTopicCheckpoint | None,
    flat_synopsis: Mapping[str, Any] | None,
    *,
    fallback_summary_markdown: str = "",
) -> StructuredTopicCheckpoint:
    """One-time migration of a flat synopsis into topic state when no topics exist yet.

    Conversations compacted by an earlier release store their prior goals, decisions,
    constraints, assumptions, and next step only in ``synopsis_json`` without
    ``topic_states_json``. Once any topic exists in the checkpoint, topic state is the
    single source of truth and flat lists are never copied back into ``general``.
    """

    checkpoint = coerce_topic_checkpoint(existing_checkpoint)
    if checkpoint.topics:
        return checkpoint

    synopsis = flat_synopsis if isinstance(flat_synopsis, Mapping) else {}

    list_fields = (
        "goals",
        "rationales",
        "constraints",
        "active_assumptions",
        "important_facts",
        "tool_results",
        "rejected_approaches",
        "open_risks",
        "open_questions",
    )
    has_flat_content = any(
        bool(synopsis.get(k))
        for k in (*list_fields, "decisions", "artifacts", "current_state", "next_step_intent")
    )
    fallback_md = str(fallback_summary_markdown or synopsis.get("summary_markdown") or "").strip()
    if not has_flat_content and not fallback_md:
        return checkpoint

    general = TopicState(topic_key=DEFAULT_TOPIC_KEY, title=DEFAULT_TOPIC_KEY)
    for field in list_fields:
        raw_vals = synopsis.get(field)
        if not isinstance(raw_vals, (list, tuple)):
            continue
        items = [text for raw in raw_vals if (text := _coerce_flat_entry(raw))]
        if items:
            capped, _ = _dedupe_newest_cap(items, limit=MAX_ITEMS_PER_TOPIC_LIST)
            setattr(general, field, capped)

    raw_decisions = synopsis.get("decisions")
    if isinstance(raw_decisions, (list, tuple)):
        seen_dec: set[str] = set()
        decisions: list[TopicDecision] = []
        for raw in raw_decisions:
            text = _coerce_flat_entry(raw)
            norm = _norm_item_key(text)
            if norm and norm not in seen_dec:
                seen_dec.add(norm)
                decisions.append(TopicDecision(key="", value=text, evidence_confirmed=False))
        general.decisions = decisions[-MAX_DECISIONS_PER_TOPIC:]

    raw_artifacts = synopsis.get("artifacts")
    if isinstance(raw_artifacts, (list, tuple)):
        seen_art: set[str] = set()
        artifacts: list[TopicArtifactRef] = []
        for raw in raw_artifacts:
            text = _coerce_flat_entry(raw)
            if not text:
                continue
            if ":" in text:
                art_type, path = text.split(":", 1)
                art_type = art_type.strip() or "artifact"
                path = path.strip()
            else:
                art_type, path = "artifact", text
            if path and path not in seen_art:
                seen_art.add(path)
                artifacts.append(TopicArtifactRef(artifact_type=art_type, storage_path=path))
        general.artifacts = artifacts[-MAX_ITEMS_PER_TOPIC_LIST:]

    flat_current_state = _coerce_flat_entry(synopsis.get("current_state"))
    flat_next_step = _coerce_flat_entry(synopsis.get("next_step_intent"))
    if flat_current_state:
        general.current_state = _truncate(flat_current_state, 280)
    if flat_next_step:
        general.next_step_intent = _truncate(flat_next_step, 280)
    if not has_flat_content and fallback_md:
        md_lines = [
            line.lstrip("- ").strip()
            for line in fallback_md.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if md_lines:
            general.important_facts, _ = _dedupe_newest_cap(md_lines, limit=MAX_ITEMS_PER_TOPIC_LIST)

    checkpoint.topics[DEFAULT_TOPIC_KEY] = general
    checkpoint.active_topic = DEFAULT_TOPIC_KEY
    return checkpoint


def apply_flat_synopsis_to_active_topic(
    existing_checkpoint: Mapping[str, Any] | StructuredTopicCheckpoint | None,
    flat_synopsis: Mapping[str, Any] | None,
    *,
    preferred_active_topic: str = "",
    fallback_summary_markdown: str = "",
    last_turn_index: int = 0,
) -> StructuredTopicCheckpoint:
    """Apply filled-in fields from a flat-only model response onto the active topic.

    When a model returns flat synopsis lists without ``topics``, any fields populated by
    the model replace the corresponding fields on the active topic (or on ``general`` for
    an upgraded or flat-only conversation) so topic state stays aligned with the model's
    summary across subsequent compactions and fallbacks.
    """

    checkpoint = coerce_topic_checkpoint(existing_checkpoint)
    synopsis = flat_synopsis if isinstance(flat_synopsis, Mapping) else {}

    list_fields = (
        "goals",
        "rationales",
        "constraints",
        "active_assumptions",
        "important_facts",
        "tool_results",
        "rejected_approaches",
        "open_risks",
        "open_questions",
    )
    has_flat_content = any(
        bool(synopsis.get(k))
        for k in (*list_fields, "decisions", "artifacts", "current_state", "next_step_intent")
    )
    fallback_md = str(fallback_summary_markdown or synopsis.get("summary_markdown") or "").strip()
    if not has_flat_content and not fallback_md:
        return checkpoint

    preferred_key = normalize_topic_key(preferred_active_topic) if str(preferred_active_topic or "").strip() else ""
    if (
        preferred_key
        and preferred_key != DEFAULT_TOPIC_KEY
        and list(checkpoint.topics.keys()) == [DEFAULT_TOPIC_KEY]
    ):
        migrated_topic = checkpoint.topics.pop(DEFAULT_TOPIC_KEY)
        migrated_topic.topic_key = preferred_key
        migrated_topic.title = preferred_key
        checkpoint.topics[preferred_key] = migrated_topic
        target_key = preferred_key
    elif preferred_key:
        target_key = preferred_key
    elif list(checkpoint.topics.keys()) == [DEFAULT_TOPIC_KEY]:
        target_key = DEFAULT_TOPIC_KEY
    elif checkpoint.active_topic and checkpoint.active_topic in checkpoint.topics:
        target_key = checkpoint.active_topic
    elif checkpoint.topics:
        target_key = next(iter(checkpoint.topics.keys()))
    else:
        target_key = DEFAULT_TOPIC_KEY

    target_topic = checkpoint.topics.get(target_key)
    if target_topic is None:
        target_topic = TopicState(topic_key=target_key, title=target_key)
        checkpoint.topics[target_key] = target_topic
    if last_turn_index > 0:
        target_topic.last_turn_index = max(target_topic.last_turn_index, last_turn_index)

    for field in list_fields:
        raw_vals = synopsis.get(field)
        if not isinstance(raw_vals, (list, tuple)) or not raw_vals:
            continue
        items = [text for raw in raw_vals if (text := _coerce_flat_entry(raw))]
        if items:
            capped, _ = _dedupe_newest_cap(items, limit=MAX_ITEMS_PER_TOPIC_LIST)
            setattr(target_topic, field, capped)

    raw_decisions = synopsis.get("decisions")
    if isinstance(raw_decisions, (list, tuple)) and raw_decisions:
        seen_dec: set[str] = set()
        decisions: list[TopicDecision] = []
        for raw in raw_decisions:
            text = _coerce_flat_entry(raw)
            norm = _norm_item_key(text)
            if norm and norm not in seen_dec:
                seen_dec.add(norm)
                decisions.append(TopicDecision(key="", value=text, evidence_confirmed=False))
        if decisions:
            target_topic.decisions = decisions[-MAX_DECISIONS_PER_TOPIC:]

    raw_artifacts = synopsis.get("artifacts")
    if isinstance(raw_artifacts, (list, tuple)) and raw_artifacts:
        seen_art: set[str] = set()
        artifacts: list[TopicArtifactRef] = []
        for raw in raw_artifacts:
            text = _coerce_flat_entry(raw)
            if not text:
                continue
            if ":" in text:
                art_type, path = text.split(":", 1)
                art_type = art_type.strip() or "artifact"
                path = path.strip()
            else:
                art_type, path = "artifact", text
            if path and path not in seen_art:
                seen_art.add(path)
                artifacts.append(TopicArtifactRef(artifact_type=art_type, storage_path=path))
        if artifacts:
            target_topic.artifacts = artifacts[-MAX_ITEMS_PER_TOPIC_LIST:]

    flat_current_state = _coerce_flat_entry(synopsis.get("current_state"))
    flat_next_step = _coerce_flat_entry(synopsis.get("next_step_intent"))
    if flat_current_state:
        target_topic.current_state = _truncate(flat_current_state, 280)
    if flat_next_step:
        target_topic.next_step_intent = _truncate(flat_next_step, 280)
    elif has_flat_content or fallback_md:
        target_topic.next_step_intent = ""
    if not has_flat_content and fallback_md:
        md_lines = [
            line.lstrip("- ").strip()
            for line in fallback_md.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if md_lines:
            target_topic.important_facts, _ = _dedupe_newest_cap(md_lines, limit=MAX_ITEMS_PER_TOPIC_LIST)

    checkpoint.active_topic = target_key
    return checkpoint


def extract_inline_citations(text: str) -> dict[str, set[Any]]:
    """Extract explicit turn, task, attachment, and memory citations from checkpoint prose."""
    return {
        "turn_indexes": {int(m.group(1)) for m in _TURN_INDEX_CITE_RE.finditer(text or "")},
        "task_ids": {m.group(1) for m in _TASK_ID_CITE_RE.finditer(text or "")},
        "attachment_ids": {m.group(1) for m in _ATTACHMENT_ID_CITE_RE.finditer(text or "")},
        "memory_ids": {f"{m.group(1).lower()}:{m.group(2)}" for m in _MEMORY_ID_CITE_RE.finditer(text or "")},
    }


__all__ = [
    "DEFAULT_TOPIC_KEY",
    "MAX_DECISIONS_PER_TOPIC",
    "MAX_ITEMS_PER_TOPIC_LIST",
    "MAX_TOPICS_PER_CHECKPOINT",
    "StructuredTopicCheckpoint",
    "TopicArtifactRef",
    "TopicCheckpointCitations",
    "TopicDecision",
    "TopicState",
    "coerce_topic_checkpoint",
    "extract_evidence_claims",
    "extract_inline_citations",
    "extract_topic_key",
    "merge_topic_states_heuristic",
    "normalize_topic_key",
    "project_legacy_synopsis",
    "render_topic_checkpoint_markdown",
    "seed_checkpoint_from_flat_synopsis",
]

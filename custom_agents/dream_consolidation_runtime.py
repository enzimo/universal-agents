"""Unified four-stage Dream consolidation pipeline for personal longitudinal topic memory.

Integrates with both ``MemReviewAgent`` scheduled sweeps and deduplicated post-compaction
triggers while enforcing strict verified-person isolation, Gate-1 citation verification,
monotonic anti-poisoning provenance, flag-gated non-rolling summary rebuilds (every
``K=5`` touches or on decision/retraction/open-loop/missing flags), ACT-R activation
decay (``active <-> dormant``), closed-loop word-only cue learning, and ``/auth model me``
isolation.

Four stages:
1. Source collection & ephemeral-chatter filtering (verified completed ``human_lead``
   turns only, stripped of recall-loop fences, with deterministic monotonic taint).
2. Non-contiguous topic segmentation, decision/supersession/retraction extraction, and
   Gate-1 citation verification against authoritative turns and stores.
3. Attach-or-create (redirect-safe), merge handling, flag-gated non-rolling synthesis
   from episode summaries (with ``/auth model me`` guard), optional re-embedding, and
   closed-loop rare word-only cue harvesting (untainted user-authored text only).
4. Single-transaction atomic commit via ``DreamTopicRepository.commit_episode_with_turn_guards``
   with optimistic version checks and clean conflict discard, followed by ACT-R decay.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
import re
import time
from typing import Any, Literal, Optional

from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
from custom_agents.context_engine.context_profile import (
    TEAM_LEAD_AGENT_TYPE,
    is_worker_conversation_id,
)
from custom_agents.context_engine.dream_context import (
    extract_distinctive_tokens,
    texts_share_distinctive_subject,
)
from custom_agents.context_engine.topic_state import (
    DEFAULT_TOPIC_KEY,
    StructuredTopicCheckpoint,
    coerce_topic_checkpoint,
    extract_topic_key,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.dream_cue_learning import (
    MAX_DREAM_REDACTION_CHARS,
    harvest_word_cues,
    is_secret_key_name,
    quantize_embedding_int8,
    redact_dream_text,
)
from custom_agents.dream_recall_ranker import DreamRecallRanker
from custom_agents.turn_provenance import (
    ORIGIN_EXTERNAL_TAINTED,
    extract_person_authored_text,
    is_grounded_in_person_text,
    is_turn_tainted_or_post_taint,
    normalize_origin_class,
    strip_recall_loop_fences,
)
from storage.conversation_repository import (
    SYSTEM_AUTOMATION_DELIVERY_MODES,
    is_memory_review_turn,
)
from storage.dream_topic_repository import (
    DreamCueInput,
    DreamDecisionMutation,
    DreamDecisionRecord,
    DreamEpisodeRecord,
    DreamTopicRecord,
    DreamTopicRepository,
    DreamTopicStateChangedError,
    PENDING_ASSERT_DECISION_KEY,
    PENDING_DECISION_KEYS,
    PENDING_RETRACT_DECISION_KEY,
    SCOPE_KIND_PERSONAL,
    normalize_dream_slug,
    require_personal_scope,
    tokenize_dream_text,
)
from storage.row_codecs import utc_now_iso
from topic_tags import (
    TAG_KIND_MANUAL,
    TAG_KIND_STRUCTURAL,
    is_structural_tag,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_TURNS_PER_PASS = 40
DEFAULT_MAX_SECONDS_PER_PASS = 5.0
RESYNTHESIS_TOUCH_THRESHOLD = 5
ACTR_DECAY_EXPONENT = 0.5
# ACT-R base-level activation for a single touch at age_hours: B = -0.5 * ln(age_hours).
# A threshold of -3.1 corresponds to ~20.5 days idle (exp(-2 * -3.1) ~= 493h) so active topics
# remain visible across multi-week workstreams instead of turning dormant over a weekend.
DORMANT_ACTIVATION_THRESHOLD = -3.1
ACTIVE_REVIVAL_THRESHOLD = -2.8
ATTACH_BM25_THRESHOLD = 1.8
SEGMENT_JACCARD_THRESHOLD = 0.30

_GENERIC_TAGS = frozenset({"general", "chat", "misc", "other", "question", "help", "thread", "topic"})
# High-frequency runtime structural tags that describe *how* a turn ran rather than *what*
# topic the person discussed. Never use these as topic keys, titles, topic tags, or attach signals.
_EXCLUDED_STRUCTURAL_TAG_PREFIXES = frozenset({"tool", "worker", "sched"})
# Concrete entity structural tags that may remain as secondary metadata hints after explicit
# headings, but must never become a topic's displayed title or override an explicit heading.
_ENTITY_STRUCTURAL_TAG_PREFIXES = frozenset({"obj", "repo", "pr", "issue", "kb"})


def _structural_tag_prefix(tag: str) -> str:
    raw = str(tag or "").strip()
    if ":" not in raw:
        return ""
    return raw.split(":", 1)[0].strip().lower()


def _is_excluded_structural_tag(tag: str) -> bool:
    return _structural_tag_prefix(tag) in _EXCLUDED_STRUCTURAL_TAG_PREFIXES


def _is_entity_structural_tag(tag: str) -> bool:
    return _structural_tag_prefix(tag) in _ENTITY_STRUCTURAL_TAG_PREFIXES


@dataclass(frozen=True)
class _ClassifiedTurnTags:
    """Turn or thread tags partitioned by provenance so runtime tags never hijack topic formation."""

    manual: tuple[str, ...] = ()
    semantic: tuple[str, ...] = ()
    entity: tuple[str, ...] = ()

    @property
    def naming_tags(self) -> tuple[str, ...]:
        """Non-structural tags allowed to name a topic (manual first, then automatic semantic)."""

        return self.manual + self.semantic

    @property
    def topic_tags(self) -> tuple[str, ...]:
        """Tags persisted on a Dream topic (manual, semantic, and entity hints; never tool/worker/sched)."""

        return self.manual + self.semantic + self.entity


def _classify_tag_records(raw_items: Sequence[Any]) -> _ClassifiedTurnTags:
    """Partition raw tag rows or strings by ``tag_kind`` while stripping tool/worker/sched tags."""

    manual: list[str] = []
    semantic: list[str] = []
    entity: list[str] = []
    seen: set[str] = set()
    for item in raw_items or ():
        if isinstance(item, Mapping):
            raw_val = str(item.get("tag") or item.get("tag_name") or item.get("slug") or "").strip()
            tag_kind = str(item.get("tag_kind") or "").strip().lower()
            source = str(item.get("source") or "").strip().lower()
            from_tainted = bool(item.get("from_tainted_turn"))
        else:
            raw_val = str(item or "").strip()
            tag_kind = ""
            source = ""
            from_tainted = False
        clean = redact_dream_text(raw_val).strip()
        if not clean or _contains_redacted_marker(clean) or clean.casefold() in _GENERIC_TAGS:
            continue
        if _is_excluded_structural_tag(clean):
            continue
        folded = clean.casefold()
        if folded in seen:
            continue
        if tag_kind == TAG_KIND_STRUCTURAL or is_structural_tag(clean):
            if _is_entity_structural_tag(clean):
                seen.add(folded)
                entity.append(clean)
            continue
        if from_tainted:
            continue
        seen.add(folded)
        if tag_kind == TAG_KIND_MANUAL or source == "manual":
            manual.append(clean)
        else:
            semantic.append(clean)
    return _ClassifiedTurnTags(
        manual=tuple(manual),
        semantic=tuple(semantic),
        entity=tuple(entity),
    )


def _topic_shares_distinctive_subject(
    query_text: str,
    topic: DreamTopicRecord,
    *,
    min_coverage: float = 0.50,
    coverage_denominator: str = "shorter",
) -> bool:
    """Require real distinctive subject-word overlap and coverage before attaching a headingless turn."""

    title_text = str(topic.title or "").strip()
    non_structural_tags = [
        str(t).strip()
        for t in (topic.tags or ())
        if str(t).strip()
        and not _is_excluded_structural_tag(str(t))
        and not is_structural_tag(str(t))
    ]
    cand_subject = f"{title_text} {' '.join(non_structural_tags)}".strip()
    if len(extract_distinctive_tokens(cand_subject)) < 2 and topic.summary_text:
        cand_subject = f"{cand_subject} {topic.summary_text[:240]}".strip()
    return texts_share_distinctive_subject(
        query_text,
        cand_subject,
        min_units=2,
        min_coverage=min_coverage,
        coverage_denominator=coverage_denominator,
    )


@dataclass(frozen=True)
class _PartitionedTags:
    """Normalized tag buckets for entity-aware attach matching without repo-only or cross-repo collisions."""

    non_structural: frozenset[str] = frozenset()
    objs: frozenset[str] = frozenset()
    repos: frozenset[str] = frozenset()
    prs: frozenset[str] = frozenset()
    issues: frozenset[str] = frozenset()
    kbs: frozenset[str] = frozenset()


def _partition_tags_for_attach(tags: Sequence[str]) -> _PartitionedTags:
    non_structural: set[str] = set()
    objs: set[str] = set()
    repos: set[str] = set()
    prs: set[str] = set()
    issues: set[str] = set()
    kbs: set[str] = set()
    for raw in tags or ():
        clean = str(raw or "").strip()
        if not clean or _is_excluded_structural_tag(clean) or clean.casefold() in _GENERIC_TAGS:
            continue
        prefix = _structural_tag_prefix(clean)
        folded = clean.lower()
        if prefix == "obj":
            objs.add(folded)
        elif prefix == "repo":
            repos.add(folded)
        elif prefix == "pr":
            prs.add(folded)
        elif prefix == "issue":
            issues.add(folded)
        elif prefix == "kb":
            kbs.add(folded)
        elif not is_structural_tag(clean):
            slug = normalize_dream_slug(clean, fallback="")
            if slug and slug not in _GENERIC_TAGS:
                non_structural.add(slug)
    return _PartitionedTags(
        non_structural=frozenset(non_structural),
        objs=frozenset(objs),
        repos=frozenset(repos),
        prs=frozenset(prs),
        issues=frozenset(issues),
        kbs=frozenset(kbs),
    )


def _compute_effective_tag_overlap(
    seg: _PartitionedTags,
    cand: _PartitionedTags,
    *,
    subject_overlap: bool,
) -> int:
    """Compute safe tag overlap for headingless attach.

    - Manual/semantic non-structural tags and exact ``obj:`` tags match directly.
    - ``repo:`` alone NEVER attaches.
    - ``pr:`` and ``issue:`` tags attach ONLY when ``repo:`` matches too (preventing
      both same-repo issue collisions and cross-repo number collisions).
    - ``kb:`` tags attach ONLY when distinctive subject overlap also holds.
    """

    overlap = len(seg.non_structural & cand.non_structural) + len(seg.objs & cand.objs)
    shared_repos = seg.repos & cand.repos
    if shared_repos:
        overlap += len(seg.prs & cand.prs) + len(seg.issues & cand.issues)
    # Never merge disjoint same-repo or cross-repo issue/PR work via kb:.
    if subject_overlap and not _has_disjoint_repo_work(seg, cand):
        overlap += len(seg.kbs & cand.kbs)
    return overlap


_GENERIC_REPLACEMENT_DECISION_KEYS = frozenset(
    {
        "storage",
        "database",
        "cache",
        "backend",
        "frontend",
        "auth",
        "api",
        "service",
        "decision",
        "default",
        "config",
        "setting",
        "plan",
        "option",
        "choice",
    }
)


def _has_disjoint_repo_work(seg: _PartitionedTags, cand: _PartitionedTags) -> bool:
    """Return True when two sides represent different issue/PR work in the same repo OR in disjoint repos.

    - Same repo: strictly disjoint issue numbers OR strictly disjoint PR numbers. (An issue and a
      PR in the same repo are NOT split within one conversation, since a PR opened during work on
      an issue usually belongs to it.)
    - Different repos (zero shared repos): both sides carry an issue or PR number.
    """

    seg_has_item = bool(seg.issues or seg.prs)
    cand_has_item = bool(cand.issues or cand.prs)
    if not (seg_has_item and cand_has_item):
        return False
    shared_repos = seg.repos & cand.repos
    if shared_repos:
        return (
            bool(seg.issues) and bool(cand.issues) and not (seg.issues & cand.issues)
        ) or (
            bool(seg.prs) and bool(cand.prs) and not (seg.prs & cand.prs)
        )
    return bool(seg.repos) and bool(cand.repos)


def _has_cross_conv_issue_vs_pr_mismatch(seg: _PartitionedTags, cand: _PartitionedTags) -> bool:
    """Return True when two sides share a repo across conversations with one carrying only issues and the other only PRs."""

    if not (seg.repos & cand.repos):
        return False
    seg_only_pr = bool(seg.prs) and not seg.issues
    cand_only_issue = bool(cand.issues) and not cand.prs
    seg_only_issue = bool(seg.issues) and not seg.prs
    cand_only_pr = bool(cand.prs) and not cand.issues
    return (seg_only_pr and cand_only_issue) or (seg_only_issue and cand_only_pr)


def _extract_explicit_replaced_choice_tokens(user_text: str) -> set[str]:
    """Return distinctive tokens from only the ``<old>`` target of explicit replacement clauses."""

    replaced_tokens: set[str] = set()
    for raw_sentence in _SENTENCE_BREAK_RE.split(str(user_text or "")):
        sent = raw_sentence.strip()
        if not sent or sent.endswith("?") or _INTERROGATIVE_START_RE.match(sent):
            continue
        if _CONDITIONAL_START_RE.match(sent) or _CONDITIONAL_TAIL_RE.search(sent):
            continue
        for raw_clause in _CLAUSE_SPLIT_RE.split(sent):
            clause = raw_clause.strip(" .,;:")
            if not clause:
                continue
            m = _INSTEAD_OF_USE_RE.match(clause)
            if m:
                replaced_tokens.update(extract_distinctive_tokens(m.group(1)))
                continue
            m = _USE_INSTEAD_OF_RE.match(clause)
            if m:
                replaced_tokens.update(extract_distinctive_tokens(m.group(2)))
                continue
            m = _CHANGED_FROM_TO_RE.match(clause)
            if m:
                replaced_tokens.update(extract_distinctive_tokens(m.group(2)))
    return replaced_tokens


def _should_skip_entity_tags_for_decision_route(
    *,
    matched_slug: str,
    current_slug: Optional[str],
    turn_parts: _PartitionedTags,
    target_parts: _PartitionedTags,
) -> bool:
    """Skip copying a turn's entity tags only when decision routing moves to another topic or disjoint work."""

    if current_slug is not None and matched_slug != current_slug:
        return True
    if _has_disjoint_repo_work(turn_parts, target_parts):
        return True
    if turn_parts.objs and target_parts.objs and not (turn_parts.objs & target_parts.objs):
        return True
    return False


def _match_in_conversation_decision_topic(
    *,
    turn_index: int,
    user_text: str,
    topic_order: Sequence[str],
    topic_titles: Mapping[str, str],
    active_decisions_by_slug: Mapping[str, Mapping[str, str]],
    known_decisions_by_slug: Mapping[str, Mapping[str, set[str]]],
    current_topic_slug: Optional[str] = None,
    retractions_only: bool = False,
    allow_explicit_old_choice_replace: bool = False,
) -> Optional[tuple[str, str]]:
    """Route a retraction or qualifying decision replacement to the topic holding the matching decision.

    - Retractions always route to the topic holding the named active choice.
    - When ``allow_explicit_old_choice_replace=True`` (used in Priority 3c-1 alongside
      retractions), explicit ``instead of <old>`` / ``from <old> to <new>`` replacements that
      name an active choice also route directly to the topic holding that old choice.
    - Regular replacements targeting the current topic stay there; replacements targeting an
      older topic route back only when naming the old choice or older topic, or replacing a
      non-generic key after the current topic already has its own active decision.
    """

    if not topic_order or not active_decisions_by_slug:
        return None
    query_distinctive = extract_distinctive_tokens(user_text)
    current_has_active = bool(current_topic_slug and active_decisions_by_slug.get(current_topic_slug))
    replaced_old_tokens = (
        _extract_explicit_replaced_choice_tokens(user_text)
        if allow_explicit_old_choice_replace
        else set()
    )
    for slug in topic_order:
        active_map = active_decisions_by_slug.get(slug)
        if not active_map:
            continue
        known_map = known_decisions_by_slug.get(slug, {})
        probe_active = dict(active_map)
        probe_known = {k: set(v) for k, v in known_map.items()}
        extracted = _extract_turn_decisions(
            conversation_id="",
            turn_index=turn_index,
            user_text=user_text,
            valid_from_utc=None,
            active_by_key=probe_active,
            known_by_key=probe_known,
        )
        for dec in extracted:
            if dec.decision_key not in active_map:
                continue
            if dec.action == "retract":
                return slug, topic_titles.get(slug, slug)
            if dec.action in {"active", "supersede"} and dec.decision_text.casefold() != active_map[dec.decision_key].casefold():
                key_tokens = extract_distinctive_tokens(dec.decision_key)
                old_choice_tokens = extract_distinctive_tokens(active_map[dec.decision_key]) - key_tokens
                if retractions_only:
                    if replaced_old_tokens and bool(replaced_old_tokens & old_choice_tokens):
                        return slug, topic_titles.get(slug, slug)
                    continue
                names_old_choice = bool(query_distinctive & old_choice_tokens)
                if slug == current_topic_slug:
                    return slug, topic_titles.get(slug, slug)
                old_topic_tokens = extract_distinctive_tokens(topic_titles.get(slug, slug))
                names_old_topic = bool(query_distinctive & old_topic_tokens)
                distinct_key_after_decided_current = (
                    current_has_active
                    and dec.decision_key not in _GENERIC_REPLACEMENT_DECISION_KEYS
                )
                if names_old_choice or names_old_topic or distinct_key_after_decided_current:
                    return slug, topic_titles.get(slug, slug)
    return None


def _collect_entity_topic_matches(
    seg_parts: _PartitionedTags,
    topics: Sequence[DreamTopicRecord],
) -> list[tuple[int, DreamTopicRecord]]:
    """Return all stored topics matching exact ``obj:`` or same-repo ``pr:``/``issue:`` tags, ranked deterministically."""

    if not (seg_parts.objs or (seg_parts.repos and (seg_parts.prs or seg_parts.issues))):
        return []
    matches: list[tuple[int, tuple[int, ...], str, DreamTopicRecord]] = []
    for topic in topics:
        cand_parts = _partition_tags_for_attach(topic.tags)
        overlap = _compute_effective_tag_overlap(seg_parts, cand_parts, subject_overlap=False)
        if overlap >= 1:
            matches.append(
                (
                    -overlap,
                    tuple(-ord(c) for c in str(topic.last_active_at_utc or "")),
                    topic.topic_id,
                    topic,
                )
            )
    matches.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(-item[0], item[3]) for item in matches]


def _disambiguate_slug_for_disjoint_entity(
    raw_slug: str,
    raw_title: str,
    *,
    t_parts: _PartitionedTags,
    owner_by_slug: Mapping[str, DreamTopicRecord],
    in_conv_entity_tags: Mapping[str, Collection[str]],
    resolve_slug_fn: Optional[Callable[[str], Optional[DreamTopicRecord]]] = None,
) -> tuple[str, str]:
    """Disambiguate a prose-derived slug/title when it collides with different issue/PR work.

    - Same repo: disjoint issue/PR numbers (or issue-vs-PR across conversations) -> '(PR N)' / '(Issue N)'.
    - Different repos: both sides have an issue or PR -> include repo name, e.g. '(site PR 5)'.
    """

    if not (t_parts.repos and (t_parts.prs or t_parts.issues)):
        return raw_slug, raw_title

    def _collision_kind(candidate_slug: str) -> Optional[str]:
        stored = owner_by_slug.get(candidate_slug)
        if stored is None and callable(resolve_slug_fn):
            stored = resolve_slug_fn(candidate_slug)
        if stored is not None:
            stored_parts = _partition_tags_for_attach(stored.tags)
            if _has_disjoint_repo_work(t_parts, stored_parts):
                return "cross_repo" if not (t_parts.repos & stored_parts.repos) else "same_repo"
            if candidate_slug not in in_conv_entity_tags and _has_cross_conv_issue_vs_pr_mismatch(
                t_parts, stored_parts
            ):
                return "same_repo"
        if candidate_slug in in_conv_entity_tags:
            open_parts = _partition_tags_for_attach(list(in_conv_entity_tags.get(candidate_slug, ())))
            if _has_disjoint_repo_work(t_parts, open_parts):
                return "cross_repo" if not (t_parts.repos & open_parts.repos) else "same_repo"
        return None

    kind = _collision_kind(raw_slug)
    if kind is None:
        return raw_slug, raw_title

    if t_parts.prs:
        num = sorted(t_parts.prs)[0].split(":", 1)[1]
        label = f"PR {num}"
    else:
        num = sorted(t_parts.issues)[0].split(":", 1)[1]
        label = f"Issue {num}"

    full_repo = sorted(t_parts.repos)[0].split(":", 1)[1]
    repo_short = full_repo.split("/")[-1]
    if kind == "cross_repo":
        candidates = (
            f"{raw_title[:52].rstrip()} ({repo_short} {label})",
            f"{raw_title[:42].rstrip()} ({full_repo} {label})",
        )
    else:
        candidates = (
            f"{raw_title[:66].rstrip()} ({label})",
            f"{raw_title[:52].rstrip()} ({repo_short} {label})",
            f"{raw_title[:42].rstrip()} ({full_repo} {label})",
        )
    for cand_title in candidates:
        cand_slug = normalize_dream_slug(cand_title)
        if _collision_kind(cand_slug) is None:
            return cand_slug, cand_title
    last_title = candidates[-1]
    return normalize_dream_slug(last_title), last_title
_DECISION_KEY_IGNORE_VERBS = frozenset(
    {
        "use", "using", "used", "keep", "keeping", "adopt", "adopted", "pick", "picked",
        "choose", "chosen", "run", "running", "enable", "enabled", "disable", "disabled",
        "set", "add", "added", "move", "moved", "switch", "switched", "switching", "make",
        "start", "stop", "prefer", "stick", "stay", "go", "going", "revert", "reverted",
        "reverting", "retract", "retracted", "cancel", "cancelled", "canceled", "drop",
        "dropped", "withdraw", "withdrawn", "scratch", "abandon", "abandoned", "with",
        "for", "the", "our", "my", "this", "that", "to", "on", "in", "by", "of", "from",
        "decision", "choice", "option", "plan", "setting", "instead", "not", "never",
    }
)
_INTERROGATIVE_START_RE = re.compile(
    r"(?i)^(?:should|could|would|can|will|shall|do|does|did|is|are|was|were|have|has|had|"
    r"what|why|how|when|where|who|which|may|might)\b"
)
_CONDITIONAL_START_RE = re.compile(
    r"(?i)^(?:if|suppose|supposing|assuming|whether|what\s+if|in\s+case|provided\s+that|"
    r"maybe|perhaps|might|hypothetically|i\s+wonder|wonder\s+if|wondering|what\s+about|how\s+about)\b"
)
_CONDITIONAL_TAIL_RE = re.compile(
    r"(?i)\b(?:if|unless|assuming|provided\s+that|in\s+case|whether)\b"
)
_DROP_IDIOM_RE = re.compile(
    r"(?i)\bdrop\s+(?:me|us|him|her|them|you)\s+(?:a\s+)?(?:note|line|message|email|ping)\b"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?i)(?:\s*;\s*|"
    r"\s+(?:and|but)\s+(?=(?:we\s+|i\s+|let['’]s\s+|please\s+)?(?:switch|chang|updat|mov|migrat|revert|us|keep|adopt|drop|cancel|retract|withdraw|don['’]t|do\s+not|will\s+not|won['’]t|can['’]t|cannot|shouldn['’]t|never\s+use|no\s+longer|stop\s+using|decided|going\s+forward|set\s+|[A-Za-z][A-Za-z0-9_.-]{1,48}\s+from\s+|[A-Za-z][A-Za-z0-9_.-]{1,48}\s+for\s+))|"
    r",\s+(?=(?:i|we|you|he|she|they|let['’]s|please|so)\b))"
)
_REASON_TAIL_RE = re.compile(r"(?i)\s+(?:because|since|so\s+that|as\s+it|as\s+we|due\s+to)\b.*$")
_TIME_TAIL_RE = re.compile(
    r"(?i)(?:\s+(?:until\s+[A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+)?|for\s+now|going\s+forward|"
    r"anymore|any\s+more|any\s+longer|right\s+now|at\s+the\s+moment|from\s+now\s+on))\s*$"
)
_CONTRAST_NOT_TAIL_RE = re.compile(r"(?i),\s+not\s+[^\n.,;!?]{1,60}\s*$")
_NEGATION_BEFORE_VERB_RE = re.compile(
    r"(?i)\b(?:not|never|no\s+longer|don['’]t|do\s+not|won['’]t|will\s+not|can['’]t|cannot|"
    r"shouldn['’]t|should\s+not|wouldn['’]t|would\s+not|didn['’]t|did\s+not|against)\b"
)
_POSITIVE_CHOICE_VERBS = frozenset({"use", "adopt", "pick", "choose", "keep", "switch", "prefer"})
_LEAD_IN_PREFIX_RE = re.compile(r"(?i)^(?:actually|ok|okay|so|alright|well)\s*,\s*")
_EXPLICIT_TOPIC_MERGE_RE = re.compile(
    r"(?i)^(?:(?:please|we\s+should|let['’]s|we\s+decided\s+to)\s+)?"
    r"merge\s+topic\s+([^\n.,;!?]{2,60}?)\s+into\s+([^\n.,;!?]{2,60})$"
)

_EPHEMERAL_UTTERANCES = frozenset(
    {
        "ok",
        "okay",
        "k",
        "kk",
        "thanks",
        "thank you",
        "thx",
        "ty",
        "got it",
        "sounds good",
        "hi",
        "hello",
        "hey",
        "yes",
        "yep",
        "yeah",
        "no",
        "nope",
        "cool",
        "great",
        "sure",
        "nice",
        "awesome",
        "lgtm",
        "perfect",
        "cheers",
        "bye",
        "done",
        "alright",
        "all right",
        "understood",
        "noted",
        "roger",
        "ack",
    }
)

_POSITIVE_OPENING = (
    r"(?:(?:(?:we|i)\s+(?:will|shall|are\s+going\s+to|am\s+going\s+to|decided\s+to|agreed\s+to|chose\s+to|plan\s+to)|"
    r"we['’]re\s+going\s+to|i['’]m\s+going\s+to|we['’]ll|i['’]ll|let['’]s|please|"
    r"(?:going\s+forward|decision)\s*[:,]?\s*(?:(?:we\s+will|we['’]ll|we['’]re\s+going\s+to|we\s+are\s+going\s+to|let['’]s)\s+)?)\s+)?"
)
# Allow dots inside values when followed by an alphanumeric char (e.g. 'MySQL 8.4', '3.5', 'v1.2').
_VAL_ATOM = r"(?:(?!\b(?:and|but|or|if|unless|when|while|because|since|so|then|although|though)\b)(?:[^\n.,;!?]|\.(?=[A-Za-z0-9])))+"

_UNICODE_EXPLICIT_TOPIC_RE = re.compile(
    r"(?:^|\n)\s*(?:topic|workstream|project|service|component)\s*[:=]\s*([^\n,;!?]{2,80})",
    re.IGNORECASE,
)
# Double-negation keep-decision guard (e.g. "We decided not to drop Postgres", "We're not dropping Postgres").
_KEEP_NEGATED_CANCEL_RE = re.compile(
    r"(?i)^(?:(?:we|i)\s+(?:decided\s+not\s+to|agreed\s+not\s+to|will\s+not|won['’]t|can['’]t|cannot|"
    r"shouldn['’]t|should\s+not|don['’]t\s+want\s+to|do\s+not\s+want\s+to|don['’]t|do\s+not|never|"
    r"did\s+not|didn['’]t|are\s+not\s+going\s+to|aren['’]t\s+going\s+to|are\s+not|am\s+not)|"
    r"(?:we['’]re|i['’]m)\s+not|"
    r"let['’]s\s+not|please\s+(?:don['’]t|do\s+not))\s+"
    r"(?:cancel(?:led|ed|ling|ing)?|retract(?:ed|ing)?|withdraw(?:n|ing)?|drop(?:ped|ping)?|scratch(?:ed|ing)?|abandon(?:ed|ing)?)\b"
)
_CANCEL_OPENING = (
    r"(?:(?:(?:we|i)(?:\s+(?:will|shall|are\s+going\s+to|am\s+going\s+to|decided\s+to|have\s+decided\s+to|agreed\s+to|chose\s+to|plan\s+to|have))?|"
    r"we['’]re\s+going\s+to|i['’]m\s+going\s+to|we['’]ll|i['’]ll|we['’]ve|i['’]ve|let['’]s|please|"
    r"(?:going\s+forward|decision)\s*[:,]?(?:\s+(?:we\s+will|we['’]ll|we['’]re\s+going\s+to|let['’]s))?)\s+)?"
)
# Strictly anchored cancel rule: positive cancel verb with positive allow-listed opening
# (including present progressive "We're dropping" / "We are cancelling"),
# OR negated 'use' / 'stop using' / 'no longer using' with allow-listed first-person/imperative opening.
_POSITIVE_CANCEL_RE = re.compile(
    rf"(?i)^(?:{_CANCEL_OPENING}"
    r"(?:cancel(?:led|ed)?|retract(?:ed)?|withdraw(?:n)?|drop(?:ped)?|scratch(?:ed)?|abandon(?:ed)?|never\s+mind)|"
    r"(?:(?:we|i)\s+(?:are|am)|we['’]re|i['’]m)\s+"
    r"(?:dropping|cancelling|canceling|retracting|withdrawing|abandoning))\s+"
    r"([^\n,;!?]{2,140})$"
)
_NEGATED_USE_CANCEL_RE = re.compile(
    r"(?i)^(?:(?:(?:we|i)\s+(?:decided\s+not\s+to|agreed\s+not\s+to|will\s+not|won['’]t|can['’]t|cannot|"
    r"shouldn['’]t|should\s+not|don['’]t\s+want\s+to|do\s+not\s+want\s+to|are\s+not\s+going\s+to|"
    r"aren['’]t\s+going\s+to|don['’]t|do\s+not|never|no\s+longer)|"
    r"let['’]s\s+not|please\s+(?:don['’]t|do\s+not)|don['’]t|do\s+not|never|no\s+longer)\s+use|"
    r"(?:(?:(?:we|i)\s+(?:are|am)|we['’]re|i['’]m)\s+)?no\s+longer\s+using|"
    rf"{_CANCEL_OPENING}stop(?:ped|ping)?\s+using)"
    r"\s+([^\n,;!?]{2,140})$"
)
_REVERT_TO_RE = re.compile(
    rf"(?i)^(?:(?:we|i|let['’]s|please)\s+)?revert(?:ed|ing)?\s+(?:back\s+)?to\s+({_VAL_ATOM})$"
)
_CHANGED_FROM_TO_RE = re.compile(
    rf"(?i)^(?:(?:we|i)\s+)?(?:changed?|switch(?:ed|ing)?|updat(?:ed|ing)?|mov(?:ed|ing)?|migrat(?:ed|ing)?)\s+"
    rf"(?:(?:the|our|my)\s+)?([^\s,:;!?=]{{2,48}})\s+from\s+({_VAL_ATOM}?)\s+to\s+({_VAL_ATOM})$"
)
_BARE_FROM_TO_RE = re.compile(
    rf"(?i)^(?:(?:the|our|my)\s+)?([^\s,:;!?=]{{2,48}})\s+from\s+({_VAL_ATOM}?)\s+to\s+({_VAL_ATOM})$"
)
_INSTEAD_OF_USE_RE = re.compile(
    rf"(?i)^instead\s+of\s+({_VAL_ATOM}?)\s*,?\s*{_POSITIVE_OPENING}use\s+({_VAL_ATOM})$"
)
_USE_INSTEAD_OF_RE = re.compile(
    rf"(?i)^{_POSITIVE_OPENING}use\s+({_VAL_ATOM}?)\s+instead\s+of\s+(?:the\s+|our\s+|my\s+)?({_VAL_ATOM})$"
)
_EXPLICIT_USE_X_FOR_Y_RE = re.compile(
    rf"(?i)^{_POSITIVE_OPENING}use\s+({_VAL_ATOM}?)\s+for\s+(?:the\s+|our\s+|my\s+)?({_VAL_ATOM})$"
)
_BARE_X_FOR_Y_RE = re.compile(
    rf"(?i)^({_VAL_ATOM}?)\s+for\s+(?:the\s+|our\s+|my\s+)?({_VAL_ATOM})$"
)
_SWITCH_OR_LETS_USE_RE = re.compile(
    rf"(?i)^(?:(?:(?:we|i)\s+)?switch(?:ed|ing)?\s+to|let['’]s\s+use)\s+({_VAL_ATOM})$"
)
_DECISION_PREFIX_RE = re.compile(
    r"(?i)^(?:we\s+decided(?:\s+to)?|decision\s*:|going\s+forward\s*[:,]?)\s+([^\n.!?]{2,140})$"
)
_KV_DECISION_RE = re.compile(
    r"(?:^|[\s,;])([A-Za-z][A-Za-z0-9_.-]{1,36})\s*=\s*([A-Za-z0-9_./:-]{1,64})"
)
_OPEN_LOOP_RE = re.compile(
    r"(?i)(?:^|\n|[.!?]\s+)(?:todo\s*:|next\s+step\s*:|blocked\s+on\s*:?|need\s+to\s+)([^\n.!?]{4,160})"
)
_CITE_TURN_RE = re.compile(r"(?i)\bturn\s+#?(\d{1,6})\b")
_CITE_OBJ_RE = re.compile(r"\bobj:([A-Za-z0-9_-]{3,64})\b")
_CITE_KB_RE = re.compile(r"\bkb:([A-Za-z0-9_./-]{2,80})\b")
_CITE_SCHED_RE = re.compile(r"\bsched:([A-Za-z0-9_-]{3,64})\b")
_SENTENCE_BREAK_RE = re.compile(r"(?:(?<=[.!?])(?:\s+|$)|\n+)")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]+", re.UNICODE)


@dataclass(frozen=True)
class ExtractedDecision:
    decision_key: str
    decision_text: str
    action: Literal["active", "supersede", "retract"]
    retraction_reason: Optional[str] = None
    target_decision_text: Optional[str] = None
    deferred_target_fragment: Optional[str] = None
    own_decision_key: Optional[str] = None
    source_conversation_id: str = ""
    source_turn_index: int = 0
    valid_from_utc: Optional[str] = None


@dataclass(frozen=True)
class ExtractedCitations:
    conversation_ids: tuple[str, ...] = ()
    turn_indices: tuple[int, ...] = ()
    artifact_paths: tuple[str, ...] = ()
    objective_ids: tuple[str, ...] = ()
    kb_page_refs: tuple[str, ...] = ()
    schedule_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedDreamSegment:
    topic_key: str
    title: str
    turn_indices: tuple[int, ...]
    episode_summary: str
    decisions: tuple[ExtractedDecision, ...] = ()
    open_loops: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    cited_refs: ExtractedCitations = ExtractedCitations()
    merge_into_topic_id: Optional[str] = None


@dataclass(frozen=True)
class DreamConsolidationPassResult:
    owner_scope_key: str
    conversations_processed: int = 0
    turns_processed: int = 0
    turns_skipped_ephemeral: int = 0
    turns_skipped_ineligible: int = 0
    episodes_committed: int = 0
    topics_created: int = 0
    topics_updated: int = 0
    topics_resynthesized: int = 0
    topics_merged: int = 0
    cues_recorded: int = 0
    decisions_recorded: int = 0
    commit_conflicts: int = 0
    breadcrumbs: tuple[dict[str, Any], ...] = ()
    truncated_by_budget: bool = False
    used_own_model: bool = False
    skipped_team_model_for_own_model_user: bool = False


SummarySynthesizer = Callable[[Sequence[str], str, Sequence[str]], str]
OwnModelChecker = Callable[[str, str], Any]
EmbeddingFn = Callable[[str], Optional[Sequence[float]]]
CitationIdLoader = Callable[[str, str], Collection[str]]


# -- Provenance, Anti-Poisoning & Eligibility Helpers -----------------------------------


def can_promote_dream_to_pinned_memory(
    topic: DreamTopicRecord,
    episode: Optional[DreamEpisodeRecord] = None,
) -> bool:
    """Hard deterministic anti-poisoning gate: tainted topics/episodes can NEVER promote to coremem/usermem."""

    if topic.external_content_tainted:
        return False
    if episode is not None and episode.external_content_tainted:
        return False
    return True


def is_eligible_dream_turn(
    turn: Mapping[str, Any],
    *,
    thread: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True strictly for completed, unconsolidated, verified ``human_lead`` turns."""

    conv_id = str(turn.get("conversation_id") or (thread or {}).get("conversation_id") or "").strip()
    if not conv_id or is_worker_conversation_id(conv_id):
        return False
    owner = str(
        turn.get("owner_canonical_user_id") or (thread or {}).get("owner_canonical_user_id") or ""
    ).strip()
    if not owner:
        return False
    if str(turn.get("task_status") or "").strip().lower() != "completed":
        return False
    if turn.get("dream_consolidated_at_utc") is not None:
        return False
    if is_memory_review_turn(turn):
        return False
    delivery_mode = str(turn.get("delivery_mode") or "").strip()
    if delivery_mode in SYSTEM_AUTOMATION_DELIVERY_MODES:
        return False
    req_type = str(turn.get("requester_type") or "").strip().lower()
    if req_type and req_type != "user_req":
        return False
    for raw_agent_type in (
        turn.get("owner_named_agent_type"),
        (thread or {}).get("owner_named_agent_type"),
    ):
        agent_type = str(raw_agent_type or "").strip()
        if agent_type and agent_type != TEAM_LEAD_AGENT_TYPE:
            return False
    return True


def _is_turn_tainted(turn: Mapping[str, Any], *, earliest_tainted_turn: Optional[int]) -> tuple[bool, tuple[str, ...]]:
    sources: list[str] = []
    if bool(turn.get("external_content_tainted")):
        sources.append("turn_external_taint")
    origin = normalize_origin_class(turn.get("origin_class"))
    if origin == ORIGIN_EXTERNAL_TAINTED:
        sources.append("origin_external_tainted")
    if is_turn_tainted_or_post_taint(turn, earliest_tainted_turn=earliest_tainted_turn):
        if not sources:
            sources.append("post_taint_turn")
    if turn.get("taint_sources"):
        raw_src = turn.get("taint_sources")
        if isinstance(raw_src, (list, tuple)):
            for item in raw_src:
                clean = str(item or "").strip()
                if clean and clean not in sources:
                    sources.append(clean)
    return bool(sources), tuple(sources)


def _clean_user_text(turn: Mapping[str, Any]) -> str:
    raw = extract_person_authored_text(turn)
    if not raw:
        raw = strip_recall_loop_fences(str(turn.get("problem_text") or ""))
    # Cap raw length before redaction and redact credentials once while preserving line boundaries.
    bounded = str(raw or "")[:MAX_DREAM_REDACTION_CHARS]
    redacted = redact_dream_text(bounded)
    lines = [" ".join(line.split()) for line in redacted.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _is_secret_decision_key(raw_key: str) -> bool:
    raw_clean = str(raw_key or "").strip()
    slug_clean = normalize_dream_slug(raw_clean, fallback="")
    return is_secret_key_name(raw_clean) or is_secret_key_name(slug_clean)


def _contains_redacted_marker(text: str) -> bool:
    return "[redacted]" in str(text or "").casefold()


def is_ephemeral_chatter_turn(
    turn: Mapping[str, Any],
    *,
    turn_tags: Sequence[str] = (),
) -> bool:
    """Return True when a turn is trivial acknowledgement chatter with no durable topic substance."""

    user_text = _clean_user_text(turn)
    if not user_text:
        return True
    non_generic_tags = [
        str(t).strip().casefold()
        for t in turn_tags
        if str(t).strip()
        and str(t).strip().casefold() not in _GENERIC_TAGS
        and not _is_excluded_structural_tag(str(t))
        and not is_structural_tag(str(t))
    ]
    if non_generic_tags:
        return False
    if turn.get("tool_artifact_manifest") or turn.get("artifact_summary"):
        return False
    folded = " ".join(_PUNCT_STRIP_RE.sub(" ", user_text.casefold()).split()).strip()
    if not folded or folded in _EPHEMERAL_UTTERANCES:
        return True
    tokens = tokenize_dream_text(user_text)
    if not tokens and len(folded) <= 12:
        return True
    return False


# -- ACT-R Activation Decay -------------------------------------------------------------


def _parse_iso_utc(value: Optional[str]) -> Optional[datetime]:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_actr_activation(
    touch_timestamps_utc: Sequence[str],
    *,
    now_utc: Optional[str] = None,
    decay: float = ACTR_DECAY_EXPONENT,
) -> float:
    """Compute ACT-R base-level activation ``B = ln(sum(max(age_hours, 0.25)^(-d)))``."""

    now_dt = _parse_iso_utc(now_utc) or datetime.now(timezone.utc)
    total = 0.0
    for ts in touch_timestamps_utc:
        dt = _parse_iso_utc(ts)
        if dt is None:
            continue
        age_hours = max((now_dt - dt).total_seconds() / 3600.0, 0.25)
        total += age_hours ** (-float(decay))
    if total <= 0.0:
        return -10.0
    return math.log(total)


# -- Stage 2: Deterministic Extraction & Gate-1 Citation Verification -------------------


def _norm_decision_text(text: str) -> str:
    return " ".join(str(text or "").strip().casefold().split())


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize_dream_text(text) if t not in _DECISION_KEY_IGNORE_VERBS}


def _extract_turn_decisions(
    *,
    conversation_id: str,
    turn_index: int,
    user_text: str,
    valid_from_utc: Optional[str],
    active_by_key: dict[str, str],
    known_by_key: Optional[dict[str, set[str]]] = None,
    allow_deferred_unresolved: bool = False,
) -> list[ExtractedDecision]:
    """Extract active, superseded, and targeted retraction decisions conservatively from redacted person text."""

    results: list[ExtractedDecision] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    # Track historical value tokens per decision key so 'Revert to Postgres' can resolve its key.
    key_history: dict[str, set[str]] = {
        k: set(vals) for k, vals in (known_by_key or {}).items()
    }
    for k, txt in active_by_key.items():
        key_history.setdefault(k, set()).update(_content_tokens(f"{k} {txt}"))

    def _emit(
        *,
        key: str,
        text: str,
        action: Literal["active", "supersede", "retract"],
        own_key: str,
        retraction_reason: Optional[str] = None,
        target_text: Optional[str] = None,
        deferred_target_fragment: Optional[str] = None,
    ) -> None:
        if _is_secret_decision_key(key) or _contains_redacted_marker(text):
            return
        clean_key = (
            key
            if key in PENDING_DECISION_KEYS
            else normalize_dream_slug(key, fallback="decision")
        )
        if clean_key not in PENDING_DECISION_KEYS and _is_secret_decision_key(clean_key):
            return
        clean_own_key = normalize_dream_slug(own_key, fallback="decision")
        clean_text = " ".join(str(text or "").split()).strip()[:200]
        if not clean_text or _contains_redacted_marker(clean_text):
            return
        sig = (clean_key, action, _norm_decision_text(clean_text))
        if sig in seen_pairs:
            return
        seen_pairs.add(sig)
        results.append(
            ExtractedDecision(
                decision_key=clean_key,
                decision_text=clean_text,
                action=action,
                retraction_reason=retraction_reason,
                target_decision_text=target_text,
                deferred_target_fragment=deferred_target_fragment,
                own_decision_key=clean_own_key,
                source_conversation_id=conversation_id,
                source_turn_index=turn_index,
                valid_from_utc=valid_from_utc,
            )
        )
        if action == "retract":
            if clean_key not in PENDING_DECISION_KEYS and (
                target_text is None
                or _norm_decision_text(active_by_key.get(clean_key, "")) == _norm_decision_text(target_text)
            ):
                active_by_key.pop(clean_key, None)
        elif clean_key != PENDING_ASSERT_DECISION_KEY:
            active_by_key[clean_key] = clean_text
            new_hist_tokens = _content_tokens(f"{clean_key} {clean_text}")
            key_history.setdefault(clean_key, set()).update(new_hist_tokens)
            if isinstance(known_by_key, dict):
                known_by_key.setdefault(clean_key, set()).update(new_hist_tokens)

    def _match_active_decision_key(fragment: str) -> tuple[Optional[str], Optional[str]]:
        frag_slug = normalize_dream_slug(fragment, fallback="")
        if frag_slug and frag_slug in active_by_key:
            return frag_slug, active_by_key[frag_slug]
        frag_tokens = _content_tokens(fragment)
        if not frag_tokens:
            return None, None
        best_key: Optional[str] = None
        best_overlap = 0
        for dkey in sorted(active_by_key):
            cand_tokens = _content_tokens(f"{dkey} {active_by_key[dkey]}")
            overlap = len(frag_tokens & cand_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_key = dkey
        if best_key is not None and best_overlap >= 1:
            return best_key, active_by_key[best_key]
        return None, None

    def _match_retraction_target(fragment: str) -> tuple[Optional[str], Optional[str]]:
        """Match a retraction strictly when the object is the active decision's key or value with nothing else left over.

        Extra words (e.g. 'Drop the Postgres table users_old', 'Cancel the Postgres training on Friday',
        or "Don't use MySQL for the database" while Postgres is active) never match or cancel the active decision.
        """

        core_frag = _REASON_TAIL_RE.sub("", fragment).strip(" .,;:")
        if not core_frag:
            return None, None
        frag_slug = normalize_dream_slug(core_frag, fallback="")
        if frag_slug and frag_slug in active_by_key:
            return frag_slug, active_by_key[frag_slug]
        frag_tokens = _content_tokens(core_frag)
        if not frag_tokens:
            return None, None
        best_key: Optional[str] = None
        best_score = (0, 0)
        for dkey in sorted(active_by_key):
            active_text = active_by_key[dkey]
            key_tokens = _content_tokens(dkey)
            val_tokens = _content_tokens(active_text) - key_tokens
            allowed = key_tokens | val_tokens
            if not allowed or not frag_tokens.issubset(allowed):
                continue
            val_overlap = len(frag_tokens & val_tokens)
            key_overlap = len(frag_tokens & key_tokens)
            if val_overlap >= 1:
                score = (2, val_overlap + key_overlap)
            elif key_overlap >= 1 and frag_tokens.issubset(key_tokens):
                score = (1, key_overlap)
            else:
                continue
            if score > best_score:
                best_score = score
                best_key = dkey
        if best_key is not None:
            return best_key, active_by_key[best_key]
        return None, None

    def _resolve_positive_choice_key(
        choice_text: str,
        *,
        fallback_key: Optional[str] = None,
        require_exact_subset: bool = False,
    ) -> Optional[str]:
        choice_tokens = _content_tokens(choice_text)
        if not require_exact_subset:
            matched_key, _ = _match_active_decision_key(choice_text)
            if matched_key is not None:
                return matched_key
        if choice_tokens:
            best_hist_key: Optional[str] = None
            best_overlap = 0
            for dkey in sorted(key_history):
                if require_exact_subset and not choice_tokens.issubset(key_history[dkey]):
                    continue
                overlap = len(choice_tokens & key_history[dkey])
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_hist_key = dkey
            if best_hist_key is not None and best_overlap >= 1:
                return best_hist_key
        return fallback_key

    def _already_active_choice(dkey: str, choice_text: str) -> bool:
        prior = active_by_key.get(dkey)
        if not prior:
            return False
        choice_tokens = _content_tokens(choice_text)
        if not choice_tokens:
            return False
        prior_tokens = _content_tokens(prior)
        return choice_tokens.issubset(prior_tokens)

    def _normalize_clause(raw_clause: str) -> str:
        c = raw_clause.strip(" .,;:")
        if not c:
            return ""
        # Strip short conversational lead-ins ('Actually,', 'Ok,', 'So,'), trailing reasons
        # ('because ...', 'since ...', 'so that ...'), contrastive ', not X', and temporal tails
        # ('until Friday', 'for now', 'anymore') before matching.
        c = _LEAD_IN_PREFIX_RE.sub("", c).strip(" .,;:")
        c = _REASON_TAIL_RE.sub("", c).strip(" .,;:")
        c = _CONTRAST_NOT_TAIL_RE.sub("", c).strip(" .,;:")
        c = _TIME_TAIL_RE.sub("", c).strip(" .,;:")
        return c

    for raw_sentence in _SENTENCE_BREAK_RE.split(user_text):
        sent = raw_sentence.strip()
        if not sent:
            continue
        # Conservative guard: questions, conditional openings, and conditional tails never mutate active decisions.
        if (
            sent.endswith("?")
            or _INTERROGATIVE_START_RE.match(sent)
            or _CONDITIONAL_START_RE.match(sent)
            or _CONDITIONAL_TAIL_RE.search(sent)
        ):
            continue

        last_retracted_key: Optional[str] = None
        last_deferred_retract_frag: Optional[str] = None
        prev_clause_was_change = False
        prev_clause_was_use_for = False
        for raw_clause in _CLAUSE_SPLIT_RE.split(sent):
            raw_c = raw_clause.strip(" .,;:")
            if not raw_c:
                continue
            if (
                _INTERROGATIVE_START_RE.match(raw_c)
                or _CONDITIONAL_START_RE.match(raw_c)
                or _CONDITIONAL_TAIL_RE.search(raw_c)
            ):
                prev_clause_was_change = False
                prev_clause_was_use_for = False
                continue
            clause = _normalize_clause(raw_c)
            if not clause:
                continue

            # 0. Keep-decision guard: negating a cancel verb ('decided not to drop', "won't drop",
            # 'will not cancel', 'never dropped', "can't drop", "don't want to abandon") keeps the decision!
            if _KEEP_NEGATED_CANCEL_RE.match(clause):
                prev_clause_was_change = False
                prev_clause_was_use_for = False
                continue

            # 1. Explicit positive "revert to <X>" restores or keeps <X> (never retracts <X>).
            rev_match = _REVERT_TO_RE.match(clause)
            if rev_match:
                prev_clause_was_change = False
                prev_clause_was_use_for = False
                val = rev_match.group(1).strip(" .,;:")
                if val and not _contains_redacted_marker(val):
                    dkey = _resolve_positive_choice_key(
                        val, fallback_key=last_retracted_key, require_exact_subset=True
                    )
                    if dkey is not None:
                        if (not _already_active_choice(dkey, val)) or allow_deferred_unresolved:
                            dtext = f"Use {val}"
                            prior = active_by_key.get(dkey)
                            act: Literal["active", "supersede"] = (
                                "supersede"
                                if prior and _norm_decision_text(prior) != _norm_decision_text(dtext)
                                else "active"
                            )
                            frag_src = last_deferred_retract_frag or val
                            clean_frag = (
                                frag_src[:120]
                                if (
                                    frag_src
                                    and 1 <= len(_content_tokens(frag_src)) <= 4
                                    and not _is_secret_decision_key(frag_src)
                                    and not _contains_redacted_marker(frag_src)
                                )
                                else None
                            )
                            _emit(
                                key=dkey,
                                text=dtext,
                                action=act,
                                deferred_target_fragment=clean_frag,
                                own_key=normalize_dream_slug(val, fallback="choice"),
                            )
                    elif allow_deferred_unresolved:
                        frag_src = last_deferred_retract_frag or val
                        if (
                            frag_src
                            and 1 <= len(_content_tokens(frag_src)) <= 4
                            and not _is_secret_decision_key(frag_src)
                            and not _contains_redacted_marker(frag_src)
                        ):
                            _emit(
                                key=PENDING_ASSERT_DECISION_KEY,
                                text=f"Use {val}",
                                action="active",
                                own_key=normalize_dream_slug(val, fallback="choice"),
                                deferred_target_fragment=frag_src[:120],
                            )
                continue

            # 2. Strictly anchored cancel / negated-'use' rules: cancel ONLY when the object matches
            # an active key or value with nothing else left over (or persist a deferred retraction
            # strictly from this turn's own words when older unconsolidated turns exist).
            if not _DROP_IDIOM_RE.search(clause):
                cancel_match = _POSITIVE_CANCEL_RE.match(clause) or _NEGATED_USE_CANCEL_RE.match(clause)
                if cancel_match:
                    prev_clause_was_change = False
                    prev_clause_was_use_for = False
                    frag = cancel_match.group(1).strip(" .,;:")
                    core_frag = _REASON_TAIL_RE.sub("", frag).strip(" .,;:")
                    own_cancel_key = normalize_dream_slug(core_frag or raw_c, fallback="retract")
                    clean_cancel_frag = (
                        core_frag[:120]
                        if (
                            core_frag
                            and 1 <= len(_content_tokens(core_frag)) <= 4
                            and not _is_secret_decision_key(core_frag)
                            and not _contains_redacted_marker(core_frag)
                        )
                        else None
                    )
                    matched_key, matched_text = _match_retraction_target(frag)
                    if matched_key is not None and matched_text is not None:
                        last_retracted_key = matched_key
                        last_deferred_retract_frag = clean_cancel_frag
                        _emit(
                            key=matched_key,
                            text=raw_c[:180],
                            action="retract",
                            retraction_reason=raw_c[:180],
                            target_text=matched_text,
                            deferred_target_fragment=clean_cancel_frag,
                            own_key=own_cancel_key,
                        )
                    elif allow_deferred_unresolved and clean_cancel_frag is not None:
                        last_deferred_retract_frag = clean_cancel_frag
                        _emit(
                            key=PENDING_RETRACT_DECISION_KEY,
                            text=raw_c[:180],
                            action="retract",
                            retraction_reason=raw_c[:180],
                            deferred_target_fragment=clean_cancel_frag,
                            own_key=own_cancel_key,
                        )
                    continue

            # 3. "changed/switched [the|our|my] <key> from <old> to <new>" (and chained "and <key2> from <old2> to <new2>").
            cft_match = _CHANGED_FROM_TO_RE.match(clause) or (
                _BARE_FROM_TO_RE.match(clause) if prev_clause_was_change else None
            )
            if cft_match:
                prev_clause_was_change = True
                prev_clause_was_use_for = False
                raw_key = cft_match.group(1).strip()
                new_val = cft_match.group(3).strip(" .,;:")
                if not _is_secret_decision_key(raw_key) and not _contains_redacted_marker(new_val):
                    dkey = normalize_dream_slug(raw_key, fallback="decision")
                    dtext = f"Use {new_val} for {raw_key}"
                    prior = active_by_key.get(dkey)
                    act = (
                        "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(dtext) else "active"
                    )
                    _emit(key=dkey, text=dtext, action=act, own_key=dkey)
                continue

            # 4a. "instead of <old>, use <new>" and 4b. "[opening] use <new> instead of <old>"
            inst_match = _INSTEAD_OF_USE_RE.match(clause)
            use_inst_match = None if inst_match else _USE_INSTEAD_OF_RE.match(clause)
            if inst_match or use_inst_match:
                prev_clause_was_change = False
                prev_clause_was_use_for = False
                if inst_match:
                    old_frag = inst_match.group(1).strip(" .,;:")
                    new_val = inst_match.group(2).strip(" .,;:")
                else:
                    assert use_inst_match is not None
                    new_val = use_inst_match.group(1).strip(" .,;:")
                    old_frag = use_inst_match.group(2).strip(" .,;:")
                if new_val and not _contains_redacted_marker(new_val):
                    own_for_match = re.search(r"(?i)\s+for\s+(?:the\s+|our\s+|my\s+)?([A-Za-z0-9][A-Za-z0-9 _-]{1,48})$", old_frag)
                    own_for_raw = own_for_match.group(1).strip(" .,;:") if own_for_match else ""
                    if own_for_raw and _is_secret_decision_key(own_for_raw):
                        own_for_raw = ""
                    matched_key = _resolve_positive_choice_key(
                        old_frag, fallback_key=last_retracted_key, require_exact_subset=True
                    )
                    deferred_frag: Optional[str] = None
                    # Store decision_text strictly in this turn's own words; never copy an
                    # inherited key from an earlier conversation into decision_text.
                    if own_for_raw:
                        dtext = f"Use {new_val} for {own_for_raw}"
                        own_rep_key = normalize_dream_slug(own_for_raw, fallback="choice")
                    else:
                        dtext = f"Use {new_val}"
                        own_rep_key = normalize_dream_slug(new_val, fallback="choice")
                        if (
                            old_frag
                            and 1 <= len(_content_tokens(old_frag)) <= 4
                            and not _is_secret_decision_key(old_frag)
                            and not _contains_redacted_marker(old_frag)
                        ):
                            deferred_frag = old_frag[:120]
                    if matched_key is not None:
                        dkey = matched_key
                    elif own_for_raw:
                        dkey = own_rep_key
                    else:
                        dkey = own_rep_key
                        if not allow_deferred_unresolved:
                            deferred_frag = None
                    prior = active_by_key.get(dkey)
                    act = (
                        "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(dtext) else "active"
                    )
                    _emit(
                        key=dkey,
                        text=dtext,
                        action=act,
                        deferred_target_fragment=deferred_frag,
                        own_key=own_rep_key,
                    )
                continue

            # 5. Anchored allow-list "[opening] use <X> for <Y>" (and chained "and <X2> for <Y2>").
            uf_match = _EXPLICIT_USE_X_FOR_Y_RE.match(clause) or (
                _BARE_X_FOR_Y_RE.match(clause) if prev_clause_was_use_for else None
            )
            if uf_match:
                prev_clause_was_change = False
                prev_clause_was_use_for = True
                val = uf_match.group(1).strip(" .,;:")
                raw_key = uf_match.group(2).strip(" .,;:")
                if (
                    val
                    and raw_key
                    and len(raw_key.split()) <= 4
                    and not _NEGATION_BEFORE_VERB_RE.search(val)
                    and not _is_secret_decision_key(raw_key)
                    and not _contains_redacted_marker(val)
                ):
                    dkey = normalize_dream_slug(raw_key, fallback="decision")
                    dtext = f"Use {val} for {raw_key}"
                    prior = active_by_key.get(dkey)
                    act = (
                        "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(dtext) else "active"
                    )
                    _emit(key=dkey, text=dtext, action=act, own_key=dkey)
                continue

            prev_clause_was_change = False
            prev_clause_was_use_for = False

            # 6. Bare "switch to <X>" / "let's use <X>" (without "for <Y>" or "instead of <old>"):
            # Only emit when <X> has nothing left over outside a linked active/historical decision key.
            sw_match = _SWITCH_OR_LETS_USE_RE.match(clause)
            if sw_match:
                val = sw_match.group(1).strip(" .,;:")
                if val and not _contains_redacted_marker(val) and not _NEGATION_BEFORE_VERB_RE.search(val):
                    matched_key = _resolve_positive_choice_key(
                        val, fallback_key=last_retracted_key, require_exact_subset=True
                    )
                    if matched_key is not None and ((not _already_active_choice(matched_key, val)) or allow_deferred_unresolved):
                        dtext = f"Use {val}"
                        prior = active_by_key.get(matched_key)
                        act = (
                            "supersede"
                            if prior and _norm_decision_text(prior) != _norm_decision_text(dtext)
                            else "active"
                        )
                        frag_src = last_deferred_retract_frag or val
                        clean_frag = (
                            frag_src[:120]
                            if (
                                frag_src
                                and 1 <= len(_content_tokens(frag_src)) <= 4
                                and not _is_secret_decision_key(frag_src)
                                and not _contains_redacted_marker(frag_src)
                            )
                            else None
                        )
                        _emit(
                            key=matched_key,
                            text=dtext,
                            action=act,
                            deferred_target_fragment=clean_frag,
                            own_key=normalize_dream_slug(val, fallback="choice"),
                        )
                    elif matched_key is None and allow_deferred_unresolved:
                        frag_src = last_deferred_retract_frag or val
                        if (
                            frag_src
                            and 1 <= len(_content_tokens(frag_src)) <= 4
                            and not _is_secret_decision_key(frag_src)
                            and not _contains_redacted_marker(frag_src)
                        ):
                            _emit(
                                key=PENDING_ASSERT_DECISION_KEY,
                                text=f"Use {val}",
                                action="active",
                                own_key=normalize_dream_slug(val, fallback="choice"),
                                deferred_target_fragment=frag_src[:120],
                            )
                continue

            # 7. Free-form "we decided to ..." / "decision: ..." / "going forward ...":
            # Replace an existing key ONLY when nothing but the new value (and optionally the key) is left over.
            dec_match = _DECISION_PREFIX_RE.match(clause)
            if dec_match:
                stmt = dec_match.group(1).strip(" .,;:")
                if stmt and not _contains_redacted_marker(stmt) and not _NEGATION_BEFORE_VERB_RE.match(stmt):
                    raw_words = [w.casefold() for w in re.findall(r"[A-Za-z0-9_'-]+", stmt)]
                    first_word = raw_words[0] if raw_words else ""
                    matched_key: Optional[str] = None
                    inherited_from_prior = False
                    if first_word in _POSITIVE_CHOICE_VERBS:
                        matched_key = _resolve_positive_choice_key(
                            stmt, fallback_key=last_retracted_key, require_exact_subset=True
                        )
                        if matched_key is not None:
                            if _already_active_choice(matched_key, stmt):
                                continue
                            inherited_from_prior = True
                    stmt_toks = [t for t in tokenize_dream_text(stmt) if t not in _DECISION_KEY_IGNORE_VERBS]
                    own_stmt_key = normalize_dream_slug(stmt_toks[0] if stmt_toks else stmt, fallback="decision")
                    if matched_key is None:
                        if len(stmt_toks) >= 2 and (
                            first_word not in _POSITIVE_CHOICE_VERBS or stmt_toks[0] in active_by_key
                        ):
                            matched_key = normalize_dream_slug(f"{stmt_toks[0]}-{stmt_toks[1]}", fallback="decision")
                        else:
                            matched_key = own_stmt_key
                        # Never overwrite an existing active decision key with an unrelated free-form sentence.
                        if matched_key in active_by_key:
                            extra_slug = "-".join(stmt_toks[:2]) if len(stmt_toks) >= 2 else f"{first_word}-{matched_key}"
                            matched_key = normalize_dream_slug(extra_slug, fallback="decision")
                            if matched_key in active_by_key:
                                matched_key = normalize_dream_slug(f"{first_word}-{matched_key}", fallback="decision")
                    if not _is_secret_decision_key(matched_key):
                        prior = active_by_key.get(matched_key)
                        act = (
                            "supersede"
                            if prior and _norm_decision_text(prior) != _norm_decision_text(stmt)
                            else "active"
                        )
                        _emit(
                            key=matched_key,
                            text=stmt,
                            action=act,
                            own_key=own_stmt_key if inherited_from_prior else matched_key,
                        )
                continue

            # 8. Explicit key=value parameters (skipping negated clauses, URL schemes, headers, and secret keys).
            if _NEGATION_BEFORE_VERB_RE.search(clause):
                continue
            for kv_match in _KV_DECISION_RE.finditer(clause):
                raw_key = kv_match.group(1).strip()
                raw_val = kv_match.group(2).strip(" .,;:")
                if raw_key.casefold() in {"http", "https", "topic", "workstream", "project", "service"}:
                    continue
                if _is_secret_decision_key(raw_key) or _contains_redacted_marker(raw_val):
                    continue
                dkey = normalize_dream_slug(raw_key, fallback="decision")
                dtext = f"{raw_key}={raw_val}"
                prior = active_by_key.get(dkey)
                act = "supersede" if prior and _norm_decision_text(prior) != _norm_decision_text(dtext) else "active"
                _emit(key=dkey, text=dtext, action=act, own_key=dkey)

    return results


def _extract_open_loops(user_text: str) -> list[str]:
    loops: list[str] = []
    for match in _OPEN_LOOP_RE.finditer(user_text):
        item = " ".join(match.group(1).split()).strip(" .,;:")
        if item and item not in loops:
            loops.append(item[:160])
    for line in user_text.splitlines():
        stripped = line.strip()
        if stripped.endswith("?") and len(stripped) >= 8 and stripped not in loops:
            loops.append(stripped[:160])
    return loops[:8]


def _extract_raw_citations(
    conversation_id: str,
    turns: Sequence[Mapping[str, Any]],
    *,
    cleaned_texts: Optional[Mapping[int, str]] = None,
) -> ExtractedCitations:
    turn_indices: set[int] = set()
    artifact_paths: list[str] = []
    objective_ids: list[str] = []
    kb_refs: list[str] = []
    schedule_ids: list[str] = []

    for turn in turns:
        t_idx = int(turn.get("turn_index") or 0)
        if t_idx > 0:
            turn_indices.add(t_idx)
        for art in turn.get("tool_artifact_manifest") or turn.get("artifact_summary") or ():
            if isinstance(art, Mapping):
                path = str(art.get("storage_path") or art.get("path") or "").strip()
                if path and path not in artifact_paths:
                    artifact_paths.append(path)
        text = cleaned_texts[t_idx] if (cleaned_texts is not None and t_idx in cleaned_texts) else _clean_user_text(turn)
        for m in _CITE_TURN_RE.finditer(text):
            turn_indices.add(int(m.group(1)))
        for m in _CITE_OBJ_RE.finditer(text):
            oid = m.group(1).strip()
            if oid not in objective_ids:
                objective_ids.append(oid)
        for m in _CITE_KB_RE.finditer(text):
            kref = m.group(1).strip()
            if kref not in kb_refs:
                kb_refs.append(kref)
        for m in _CITE_SCHED_RE.finditer(text):
            sid = m.group(1).strip()
            if sid not in schedule_ids:
                schedule_ids.append(sid)

    return ExtractedCitations(
        conversation_ids=(conversation_id,),
        turn_indices=tuple(sorted(turn_indices)),
        artifact_paths=tuple(artifact_paths),
        objective_ids=tuple(objective_ids),
        kb_page_refs=tuple(kb_refs),
        schedule_ids=tuple(schedule_ids),
    )


def verify_segment_citations_gate1(
    citations: ExtractedCitations,
    *,
    conversation_id: str,
    authoritative_turn_indices: Collection[int],
    authoritative_artifact_paths: Collection[str],
    valid_objective_ids: Optional[Collection[str]] = None,
    valid_kb_refs: Optional[Collection[str]] = None,
    valid_schedule_ids: Optional[Collection[str]] = None,
) -> ExtractedCitations:
    """Gate-1 verification: strip every citation not backed by authoritative turns or stores."""

    auth_turns = {int(t) for t in authoritative_turn_indices if int(t) > 0}
    auth_arts = {str(p).strip() for p in authoritative_artifact_paths if str(p).strip()}
    auth_objs = {str(x).strip() for x in (valid_objective_ids or ()) if str(x).strip()}
    auth_kbs = {str(x).strip() for x in (valid_kb_refs or ()) if str(x).strip()}
    auth_scheds = {str(x).strip() for x in (valid_schedule_ids or ()) if str(x).strip()}

    return ExtractedCitations(
        conversation_ids=(conversation_id,) if conversation_id else (),
        turn_indices=tuple(sorted(t for t in citations.turn_indices if t in auth_turns)),
        artifact_paths=tuple(p for p in citations.artifact_paths if p in auth_arts),
        objective_ids=tuple(o for o in citations.objective_ids if o in auth_objs),
        kb_page_refs=tuple(k for k in citations.kb_page_refs if k in auth_kbs),
        schedule_ids=tuple(s for s in citations.schedule_ids if s in auth_scheds),
    )


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return float(len(a & b)) / float(union) if union else 0.0


def _resolve_turn_segment_key(
    *,
    turn: Mapping[str, Any],
    user_text: str,
    turn_tags: _ClassifiedTurnTags | Sequence[Any],
    checkpoint: Optional[StructuredTopicCheckpoint],
    open_segments: Mapping[str, set[str]],
    ranker: DreamRecallRanker,
    team_id: str,
    owner_scope_key: str,
    thread: Mapping[str, Any],
    thread_tags: _ClassifiedTurnTags | Sequence[Any],
    last_turn_topic: Optional[tuple[str, str]] = None,
    in_conv_topic_order: Sequence[str] = (),
    in_conv_topic_titles: Mapping[str, str] = {},
    in_conv_active_decisions: Mapping[str, Mapping[str, str]] = {},
    in_conv_known_decisions: Mapping[str, Mapping[str, set[str]]] = {},
    in_conv_entity_tags: Mapping[str, Collection[str]] = {},
    owner_topics: Sequence[DreamTopicRecord] = (),
    resolve_slug_fn: Optional[Callable[[str], Optional[DreamTopicRecord]]] = None,
    load_topic_decisions_fn: Optional[Callable[[DreamTopicRecord], tuple[dict[str, str], dict[str, set[str]]]]] = None,
    epoch_has_taint: bool = False,
) -> tuple[str, str, bool, bool]:
    """Resolve ``(topic_key, display_title, is_explicit, from_decision_route)`` for one substantive turn."""

    t_idx = int(turn.get("turn_index") or 0)
    classified_turn = (
        turn_tags if isinstance(turn_tags, _ClassifiedTurnTags) else _classify_tag_records(turn_tags)
    )
    classified_thread = (
        thread_tags if isinstance(thread_tags, _ClassifiedTurnTags) else _classify_tag_records(thread_tags)
    )
    t_parts = _partition_tags_for_attach(classified_turn.topic_tags)
    owner_by_slug_local = {t.slug: t for t in owner_topics}

    def _resolve_or_keep(
        raw_slug: str, raw_title: str, is_exp: bool, *, from_decision: bool = False
    ) -> tuple[str, str, bool, bool]:
        if callable(resolve_slug_fn):
            stored = resolve_slug_fn(raw_slug)
            if stored is not None:
                # Preserve an explicit alias heading as the episode title so partial history
                # cleanup can re-anchor surviving alias episodes onto the canonical topic.
                ep_title = raw_title if (is_exp and raw_slug != stored.slug) else stored.title
                return stored.slug, ep_title, is_exp, from_decision
        return raw_slug, raw_title, is_exp, from_decision

    def _own_turn_title() -> tuple[str, str]:
        clean_line = " ".join(str(user_text or "").splitlines()).strip()
        clean_no_marker = re.sub(r"(?i)\[redacted\]", "", clean_line).strip(" .,;:-")
        if clean_line and clean_no_marker:
            raw_s, raw_t = normalize_dream_slug(clean_no_marker), clean_line[:80]
        else:
            first_toks = [t for t in tokenize_dream_text(user_text) if t != "redacted"][:4]
            fallback_title = " ".join(first_toks) if first_toks else "general"
            raw_s, raw_t = normalize_dream_slug(fallback_title), fallback_title
        return _disambiguate_slug_for_disjoint_entity(
            raw_s,
            raw_t,
            t_parts=t_parts,
            owner_by_slug=owner_by_slug_local,
            in_conv_entity_tags=in_conv_entity_tags,
            resolve_slug_fn=resolve_slug_fn,
        )

    # Priority 1a: Person's explicit Unicode "topic:/workstream:/project:/service:" heading on the turn
    # always ranks ahead of every automatic tag.
    hdr = _UNICODE_EXPLICIT_TOPIC_RE.search(user_text)
    if hdr:
        raw_title = hdr.group(1).strip(" .,;:-")
        if raw_title and not _contains_redacted_marker(raw_title):
            return _resolve_or_keep(normalize_dream_slug(raw_title), raw_title, True)

    # Priority 1b: Explicit manual turn tag set by the person ranks beside an explicit heading.
    for clean in classified_turn.manual:
        return _resolve_or_keep(normalize_dream_slug(clean), clean, True)

    # Priority 2: Automatic semantic turn tag (non-structural, non-generic) ranks after headings.
    for clean in classified_turn.semantic:
        return _resolve_or_keep(normalize_dream_slug(clean), clean, False)

    # Priority 3a: Compacted StructuredTopicCheckpoint topic covering turn_index.
    if checkpoint is not None and checkpoint.topics:
        for tkey, tstate in checkpoint.topics.items():
            if tkey == DEFAULT_TOPIC_KEY or _is_secret_decision_key(tkey):
                continue
            covered = (
                tstate.last_turn_index == t_idx
                or any(d.turn_index is not None and int(d.turn_index) == t_idx for d in tstate.decisions)
            )
            if covered:
                raw_ck_key = redact_dream_text(str(tkey)).strip()
                raw_ck_title = redact_dream_text(str(tstate.title or tkey)).strip()
                if (
                    raw_ck_key
                    and raw_ck_title
                    and not _contains_redacted_marker(raw_ck_key)
                    and not _contains_redacted_marker(raw_ck_title)
                ):
                    if epoch_has_taint:
                        if not is_grounded_in_person_text(raw_ck_title, user_text, min_ratio=0.75):
                            continue
                        slug_source = (
                            raw_ck_key
                            if is_grounded_in_person_text(raw_ck_key, user_text, min_ratio=0.75)
                            else raw_ck_title
                        )
                    else:
                        slug_source = raw_ck_key
                    return _resolve_or_keep(normalize_dream_slug(slug_source), raw_ck_title, False)

    # Priority 3b: Deterministic explicit topic extraction from topic_state on redacted text only
    # (never pass structural tags into extract_topic_key).
    redacted_turn_view = {
        **turn,
        "problem_text": user_text,
        "turn_summary_text": "",
        "final_answer_text": "",
    }
    ts_key = extract_topic_key(
        redacted_turn_view,
        turn_tags=classified_turn.naming_tags,
        known_topics=list(open_segments.keys()),
    )
    if ts_key and ts_key != DEFAULT_TOPIC_KEY and not _is_secret_decision_key(ts_key):
        norm_ts = normalize_dream_slug(ts_key)
        return _resolve_or_keep(
            norm_ts,
            in_conv_topic_titles.get(norm_ts, ts_key.replace("-", " ").title()),
            False,
        )

    # Priority 3c-1: A retraction or explicit 'instead of <old>' / 'from <old> to <new>'
    # replacement naming an active choice routes to the topic holding that choice first:
    # 1) topics in this conversation sharing the turn's obj: or same-repo pr:/issue: tag,
    # 2) stored topics matching the turn's tag (from earlier conversations),
    # 3) remaining topics in this conversation (each newest first).
    # Entity tags are skipped ONLY when routing moves to another topic or disjoint work.
    has_entity_key = bool(t_parts.objs or (t_parts.repos and (t_parts.prs or t_parts.issues)))
    cur_slug = last_turn_topic[0] if last_turn_topic is not None else None
    stored_entity_matches = _collect_entity_topic_matches(t_parts, owner_topics) if has_entity_key else []
    retract_titles: dict[str, str] = dict(in_conv_topic_titles)
    retract_active: dict[str, Mapping[str, str]] = dict(in_conv_active_decisions)
    retract_known: dict[str, Mapping[str, set[str]]] = dict(in_conv_known_decisions)
    retract_entity_parts: dict[str, _PartitionedTags] = {
        slug: _partition_tags_for_attach(list(in_conv_entity_tags.get(slug, ())))
        for slug in in_conv_topic_order
    }
    if has_entity_key:
        tagged_in_conv = [
            slug
            for slug in in_conv_topic_order
            if _compute_effective_tag_overlap(t_parts, retract_entity_parts[slug], subject_overlap=False) >= 1
        ]
        tagged_stored: list[str] = []
        for _ov, st_topic in stored_entity_matches:
            if st_topic.slug in tagged_in_conv or st_topic.slug in tagged_stored:
                continue
            tagged_stored.append(st_topic.slug)
            retract_titles.setdefault(st_topic.slug, st_topic.title)
            retract_entity_parts[st_topic.slug] = _partition_tags_for_attach(st_topic.tags)
            if st_topic.slug not in retract_active and callable(load_topic_decisions_fn):
                act_m, kn_m = load_topic_decisions_fn(st_topic)
                retract_active[st_topic.slug] = act_m
                retract_known[st_topic.slug] = kn_m
        other_in_conv = [
            slug
            for slug in in_conv_topic_order
            if slug not in tagged_in_conv and slug not in tagged_stored
        ]
        retract_order = tagged_in_conv + tagged_stored + other_in_conv
    else:
        retract_order = list(in_conv_topic_order)

    retract_match = _match_in_conversation_decision_topic(
        turn_index=t_idx,
        user_text=user_text,
        topic_order=retract_order,
        topic_titles=retract_titles,
        active_decisions_by_slug=retract_active,
        known_decisions_by_slug=retract_known,
        current_topic_slug=cur_slug,
        retractions_only=True,
        allow_explicit_old_choice_replace=True,
    )
    if retract_match is not None:
        m_slug, m_title = retract_match
        m_parts = retract_entity_parts.get(m_slug, _PartitionedTags())
        skip_tags = _should_skip_entity_tags_for_decision_route(
            matched_slug=m_slug,
            current_slug=cur_slug,
            turn_parts=t_parts,
            target_parts=m_parts,
        )
        return _resolve_or_keep(m_slug, m_title, False, from_decision=skip_tags)

    # Priority 3c-2: Exact obj: or same-repo (pr:/issue:) entity tag match.
    # - If the current topic already carries the matching tag, treat it as no evidence of a
    #   switch and continue with decision replacement routing and continuity.
    # - If multiple other topics match, let decision routing pick among them, then prefer a
    #   topic already active in this conversation, and only then the most recently active one.
    cur_parts = (
        _partition_tags_for_attach(list(in_conv_entity_tags.get(cur_slug, ())))
        if cur_slug is not None
        else _PartitionedTags()
    )
    current_carries_entity = (
        cur_slug is not None
        and has_entity_key
        and _compute_effective_tag_overlap(t_parts, cur_parts, subject_overlap=False) >= 1
    )
    if has_entity_key and not current_carries_entity:
        stored_matches = stored_entity_matches
        matched_by_slug: dict[str, tuple[str, Optional[DreamTopicRecord]]] = {
            topic.slug: (topic.title, topic) for _ov, topic in stored_matches
        }
        for open_slug in in_conv_topic_order:
            if open_slug in matched_by_slug:
                continue
            open_parts = _partition_tags_for_attach(list(in_conv_entity_tags.get(open_slug, ())))
            if _compute_effective_tag_overlap(t_parts, open_parts, subject_overlap=False) >= 1:
                matched_by_slug[open_slug] = (in_conv_topic_titles.get(open_slug, open_slug), None)
        if len(matched_by_slug) == 1:
            only_slug, (only_title, _only_topic) = next(iter(matched_by_slug.items()))
            return only_slug, only_title, False, False
        if len(matched_by_slug) > 1:
            # Order candidates: topics already touched in this conversation first (most recent first),
            # followed by stored entity matches in their deterministic rank order.
            ordered_cands: list[str] = [s for s in in_conv_topic_order if s in matched_by_slug]
            for _ov, topic in stored_matches:
                if topic.slug not in ordered_cands:
                    ordered_cands.append(topic.slug)
            cand_titles = {s: matched_by_slug[s][0] for s in ordered_cands}
            cand_active: dict[str, Mapping[str, str]] = {}
            cand_known: dict[str, Mapping[str, set[str]]] = {}
            for s in ordered_cands:
                if s in in_conv_active_decisions:
                    cand_active[s] = in_conv_active_decisions[s]
                    cand_known[s] = in_conv_known_decisions.get(s, {})
                elif matched_by_slug[s][1] is not None and callable(load_topic_decisions_fn):
                    act_m, kn_m = load_topic_decisions_fn(matched_by_slug[s][1])
                    cand_active[s] = act_m
                    cand_known[s] = kn_m
            dec_pick = _match_in_conversation_decision_topic(
                turn_index=t_idx,
                user_text=user_text,
                topic_order=ordered_cands,
                topic_titles=cand_titles,
                active_decisions_by_slug=cand_active,
                known_decisions_by_slug=cand_known,
                current_topic_slug=None,
            )
            if dec_pick is not None:
                return _resolve_or_keep(dec_pick[0], dec_pick[1], False, from_decision=False)
            best_slug = ordered_cands[0]
            return best_slug, cand_titles[best_slug], False, False

    # Priority 3c-3: Split when this turn names a different issue/PR in the same repository OR
    # in a different repository (before replacement routing so disjoint issues/PRs stay apart).
    if cur_slug is not None and _has_disjoint_repo_work(t_parts, cur_parts):
        new_slug, new_title = _own_turn_title()
        return new_slug, new_title, False, False

    # Priority 3d: Route a qualifying decision replacement to the topic in this conversation that
    # holds the matching active decision (excluding disjoint same-repo or cross-repo issues/PRs).
    eligible_dec_order = [
        slug
        for slug in in_conv_topic_order
        if not _has_disjoint_repo_work(
            t_parts,
            _partition_tags_for_attach(list(in_conv_entity_tags.get(slug, ()))),
        )
    ]
    dec_match = _match_in_conversation_decision_topic(
        turn_index=t_idx,
        user_text=user_text,
        topic_order=eligible_dec_order,
        topic_titles=in_conv_topic_titles,
        active_decisions_by_slug=in_conv_active_decisions,
        known_decisions_by_slug=in_conv_known_decisions,
        current_topic_slug=cur_slug,
    )
    if dec_match is not None:
        d_slug, d_title = dec_match
        d_parts = _partition_tags_for_attach(list(in_conv_entity_tags.get(d_slug, ())))
        skip_tags = _should_skip_entity_tags_for_decision_route(
            matched_slug=d_slug,
            current_slug=cur_slug,
            turn_parts=t_parts,
            target_parts=d_parts,
        )
        return _resolve_or_keep(d_slug, d_title, False, from_decision=skip_tags)

    # Priority 4a: Distinctive subject-word overlap against topics already active in this conversation
    # (skipping any topic that carries disjoint same-repo or cross-repo issue/PR work).
    distinctive_turn_tokens = extract_distinctive_tokens(user_text)
    if distinctive_turn_tokens and open_segments:
        best_seg: Optional[str] = None
        best_jac = 0.0
        for skey in sorted(open_segments):
            seg_parts = _partition_tags_for_attach(list(in_conv_entity_tags.get(skey, ())))
            if _has_disjoint_repo_work(t_parts, seg_parts):
                continue
            jac = _jaccard(distinctive_turn_tokens, open_segments[skey])
            if jac >= SEGMENT_JACCARD_THRESHOLD and jac > best_jac:
                best_jac = jac
                best_seg = skey
        if best_seg is not None:
            return _resolve_or_keep(
                best_seg,
                in_conv_topic_titles.get(best_seg, best_seg.replace("-", " ").title()),
                False,
            )

    # Priority 4b: Strict match against the person's other stored topics BEFORE continuity.
    # - When a current topic already exists in this conversation, require covering >2/3 (0.70)
    #   of the stored topic's title words so 2/3 matches on 3-word titles never hijack a follow-up.
    # - On the opening message of a conversation, keep the >=50% shorter-text rule.
    if distinctive_turn_tokens:
        recall = ranker.rank(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            query=user_text[:300],
            limit=5,
        )
        req_cov = 0.70 if last_turn_topic is not None else 0.50
        cov_denom = "candidate" if last_turn_topic is not None else "shorter"
        for cand in recall.candidates:
            cand_parts = _partition_tags_for_attach(cand.topic.tags)
            if _has_disjoint_repo_work(t_parts, cand_parts):
                continue
            subject_match = _topic_shares_distinctive_subject(
                user_text,
                cand.topic,
                min_coverage=req_cov,
                coverage_denominator=cov_denom,
            )
            if not subject_match:
                continue
            kb_match = bool(t_parts.kbs & cand_parts.kbs)
            if cand.bm25_score >= ATTACH_BM25_THRESHOLD or kb_match:
                return cand.topic.slug, cand.topic.title, False, False

    # Priority 4c: Same-conversation continuity — a follow-up turn with no heading, tag, entity
    # split, or strong match to another stored topic stays in the previous substantive turn's topic.
    if last_turn_topic is not None:
        return _resolve_or_keep(last_turn_topic[0], last_turn_topic[1], False)

    # Priority 5: Non-structural thread tag, redacted subject_preview, or readable turn text
    # (disambiguating prose-derived slugs that collide with disjoint issue/PR work).
    for clean in classified_thread.naming_tags:
        return _resolve_or_keep(normalize_dream_slug(clean), clean, False)
    subj = redact_dream_text(str(thread.get("subject_preview") or "")).strip()
    subj_no_marker = re.sub(r"(?i)\[redacted\]", "", subj).strip(" .,;:-")
    if subj and subj_no_marker:
        dis_slug, dis_title = _disambiguate_slug_for_disjoint_entity(
            normalize_dream_slug(subj_no_marker),
            subj[:80],
            t_parts=t_parts,
            owner_by_slug=owner_by_slug_local,
            in_conv_entity_tags=in_conv_entity_tags,
            resolve_slug_fn=resolve_slug_fn,
        )
        return _resolve_or_keep(dis_slug, dis_title, False)
    new_slug, new_title = _own_turn_title()
    return new_slug, new_title, False, False


def _own_episode_title_from_turns(
    turns: Sequence[Mapping[str, Any]],
    cleaned_texts: Mapping[int, str],
) -> str:
    """Derive a concise episode title strictly from this episode's own redacted turns."""

    for turn in turns:
        t_idx = int(turn.get("turn_index") or 0)
        u_txt = cleaned_texts.get(t_idx, "")
        hdr = _UNICODE_EXPLICIT_TOPIC_RE.search(u_txt)
        if hdr:
            raw_title = hdr.group(1).strip(" .,;:-")
            if raw_title and not _contains_redacted_marker(raw_title):
                return raw_title[:80]
        clean_line = " ".join(str(u_txt or "").splitlines()).strip()
        clean_no_marker = re.sub(r"(?i)\[redacted\]", "", clean_line).strip(" .,;:-")
        if clean_line and clean_no_marker:
            return clean_line[:80]
    return ""


def _build_deterministic_episode_summary(
    *,
    title: str,
    turns: Sequence[Mapping[str, Any]],
    tainted: bool,
    decisions: Sequence[ExtractedDecision],
    cleaned_texts: Optional[Mapping[int, str]] = None,
) -> str:
    """Build a concise deterministic episode summary from redacted text without copying tainted assistant output."""

    snippets: list[str] = []
    for turn in turns[:6]:
        t_idx = int(turn.get("turn_index") or 0)
        u_txt = cleaned_texts[t_idx] if (cleaned_texts is not None and t_idx in cleaned_texts) else _clean_user_text(turn)
        if u_txt:
            snippets.append(u_txt[:140])
        if not tainted:
            raw_ans = strip_recall_loop_fences(str(turn.get("turn_summary_text") or ""))[:MAX_DREAM_REDACTION_CHARS]
            ans = redact_dream_text(raw_ans).strip()
            ans = " ".join(ans.split())
            if ans and ans not in snippets:
                snippets.append(ans[:120])
    body = "; ".join(snippets)[:500]
    if not body and decisions:
        body = "; ".join(d.decision_text for d in decisions[:3])[:300]
    return body or title


def _build_deterministic_nonrolling_summary(episode_summaries: Sequence[str]) -> str:
    """Build a deterministic non-rolling topic summary strictly from episode summaries."""

    clean = [str(s or "").strip() for s in episode_summaries if str(s or "").strip()]
    return " | ".join(clean[-6:])[:1200]


# -- Unified Four-Stage Pipeline Runtime ------------------------------------------------


class DreamConsolidationRuntime:
    """Unified four-stage Dream consolidation runtime shared by MemReview sweeps and compaction."""

    def __init__(
        self,
        *,
        dream_repository: DreamTopicRepository,
        ranker: DreamRecallRanker,
        conversation_store: ConversationStore,
        resynthesis_touch_threshold: int = RESYNTHESIS_TOUCH_THRESHOLD,
        max_turns_per_pass: int = DEFAULT_MAX_TURNS_PER_PASS,
        max_seconds_per_pass: float = DEFAULT_MAX_SECONDS_PER_PASS,
        team_synthesizer: Optional[SummarySynthesizer] = None,
        own_model_synthesizer: Optional[SummarySynthesizer] = None,
        own_model_checker: Optional[OwnModelChecker] = None,
        embedder: Optional[EmbeddingFn] = None,
        valid_objective_ids_loader: Optional[CitationIdLoader] = None,
        valid_kb_refs_loader: Optional[CitationIdLoader] = None,
        valid_schedule_ids_loader: Optional[CitationIdLoader] = None,
        logger_: Optional[logging.Logger] = None,
    ) -> None:
        self._repo = dream_repository
        self._ranker = ranker
        self._conv_store = conversation_store
        self._resynth_k = max(1, int(resynthesis_touch_threshold or RESYNTHESIS_TOUCH_THRESHOLD))
        self._max_turns = max(1, int(max_turns_per_pass or DEFAULT_MAX_TURNS_PER_PASS))
        self._max_seconds = max(0.1, float(max_seconds_per_pass or DEFAULT_MAX_SECONDS_PER_PASS))
        self._team_synthesizer = team_synthesizer
        self._own_model_synthesizer = own_model_synthesizer
        self._own_model_checker = own_model_checker
        self._embedder = embedder
        self._valid_obj_loader = valid_objective_ids_loader
        self._valid_kb_loader = valid_kb_refs_loader
        self._valid_sched_loader = valid_schedule_ids_loader
        self._logger = logger_ or logger

    def _safe_load_ids(self, loader: Optional[CitationIdLoader], team_id: str, owner: str) -> set[str]:
        if not callable(loader):
            return set()
        try:
            return {str(x).strip() for x in (loader(team_id, owner) or ()) if str(x).strip()}
        except Exception:
            self._logger.warning(
                "event=dream_gate1_id_loader_failed team_id=%s",
                team_id,
                exc_info=True,
            )
            return set()

    def _resolve_target_topic(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        segment: ExtractedDreamSegment,
        explicit_heading: bool = False,
    ) -> Optional[DreamTopicRecord]:
        """Attach-or-create resolver with redirect resolution and deterministic tie-breaking."""

        # 1. Explicit merge target (redirect-resolved).
        if segment.merge_into_topic_id:
            target = self._repo.get_topic(
                team_id=team_id,
                owner_scope_key=owner_scope_key,
                topic_id=segment.merge_into_topic_id,
                resolve_redirect=True,
            )
            if target is not None and target.status in {"active", "dormant"}:
                return target

        # 2. Exact slug or tag-alias match (direct indexed slug lookup first so >500 topics never miss).
        direct_slug = self._repo.get_topic_by_slug(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            slug=segment.topic_key,
            statuses=("active", "dormant"),
        )
        if direct_slug is not None:
            return direct_slug

        alias_rec = self._repo.resolve_tag_alias(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            alias_tag=segment.topic_key,
        )
        if alias_rec is not None:
            if alias_rec.topic_id:
                aliased = self._repo.get_topic(
                    team_id=team_id,
                    owner_scope_key=owner_scope_key,
                    topic_id=alias_rec.topic_id,
                    resolve_redirect=True,
                )
                if aliased is not None and aliased.status in {"active", "dormant"}:
                    return aliased
            canonical_by_slug = self._repo.get_topic_by_slug(
                team_id=team_id,
                owner_scope_key=owner_scope_key,
                slug=alias_rec.canonical_tag,
                statuses=("active", "dormant"),
            )
            if canonical_by_slug is not None:
                return canonical_by_slug

        # When the person supplied an explicit topic heading or domain turn tag, never hijack
        # it into an unrelated topic via BM25 ranking — create the named topic cleanly instead.
        if explicit_heading:
            return None

        # 3. Ranker + entity-tag match:
        existing_topics = self._repo.list_topics(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            statuses=("active", "dormant"),
            limit=500,
            order_by="recent",
        )
        #    - manual/semantic tags or exact obj: attach directly;
        #    - repo: alone NEVER attaches; pr:/issue: attach ONLY when repo: matches too;
        #    - kb: attaches ONLY when distinctive subject overlap also holds;
        #    - BM25 attaches ONLY when BM25 >= threshold AND distinctive subject overlap holds.
        if not existing_topics:
            return None
        non_excluded_seg_tags = [
            str(t).strip()
            for t in segment.tags
            if str(t).strip() and not _is_excluded_structural_tag(str(t))
        ]
        segment_subject_text = (
            f"{segment.title} "
            f"{' '.join(t for t in non_excluded_seg_tags if not is_structural_tag(t))} "
            f"{segment.episode_summary}"
        ).strip()
        query = f"{segment.title} {' '.join(non_excluded_seg_tags)} {segment.episode_summary}"[:400]
        recall = self._ranker.rank(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            query=query,
            limit=5,
        )
        seg_parts = _partition_tags_for_attach(non_excluded_seg_tags)
        rank_by_tid = {c.topic.topic_id: (c.score, c.bm25_score) for c in recall.candidates}
        candidate_topics: dict[str, DreamTopicRecord] = {c.topic.topic_id: c.topic for c in recall.candidates}
        # Also include any existing topic with an exact obj: or same-repo (pr:/issue:) match
        # so follow-ups on the same issue/PR always attach even in repositories with many issues.
        if seg_parts.objs or (seg_parts.repos and (seg_parts.prs or seg_parts.issues)) or seg_parts.non_structural:
            for existing in existing_topics:
                if existing.topic_id in candidate_topics:
                    continue
                cand_parts = _partition_tags_for_attach(existing.tags)
                if _compute_effective_tag_overlap(seg_parts, cand_parts, subject_overlap=False) >= 1:
                    candidate_topics[existing.topic_id] = existing

        qualified: list[tuple[float, int, str, str, DreamTopicRecord]] = []
        for tid, cand_topic in candidate_topics.items():
            cand_parts = _partition_tags_for_attach(cand_topic.tags)
            rank_score, bm25_score = rank_by_tid.get(tid, (0.0, 0.0))
            need_subject = bool(seg_parts.kbs & cand_parts.kbs) or bm25_score >= ATTACH_BM25_THRESHOLD
            subject_overlap = (
                _topic_shares_distinctive_subject(segment_subject_text, cand_topic)
                if need_subject
                else False
            )
            tag_overlap = _compute_effective_tag_overlap(
                seg_parts,
                cand_parts,
                subject_overlap=subject_overlap,
            )
            bm25_subject_match = bm25_score >= ATTACH_BM25_THRESHOLD and subject_overlap
            # Never merge disjoint same-repo or cross-repo issues/PRs via BM25 text overlap alone.
            if _has_disjoint_repo_work(seg_parts, cand_parts):
                bm25_subject_match = False
            if bm25_subject_match or tag_overlap >= 1:
                qualified.append(
                    (
                        -round(rank_score, 12),
                        -tag_overlap,
                        cand_topic.last_active_at_utc,
                        cand_topic.topic_id,
                        cand_topic,
                    )
                )
        if not qualified:
            return None
        # Deterministic tie-break: score DESC, tag_overlap DESC, last_active_at_utc DESC, topic_id ASC.
        qualified.sort(key=lambda item: (item[0], item[1], item[3]))
        best = min(
            qualified,
            key=lambda item: (
                item[0],
                item[1],
                # Reverse ISO string comparison via tuple invert on match ties: prefer more recent, then topic_id ASC.
                tuple(-ord(c) for c in item[2]),
                item[3],
            ),
        )
        return best[4]

    def _synthesize_nonrolling_summary(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        title: str,
        episode_summaries: Sequence[str],
        active_decisions: Sequence[str],
        allow_llm_synthesis: bool,
    ) -> tuple[str, bool, bool]:
        """Run non-rolling summary synthesis strictly from episode summaries, honoring /auth model me.

        Returns ``(summary_text, used_own_model, skipped_team_model_for_own_model_user)``.
        """

        fallback = _build_deterministic_nonrolling_summary(episode_summaries)
        if not allow_llm_synthesis:
            return fallback, False, False

        has_own_model = False
        if callable(self._own_model_checker):
            try:
                has_own_model = self._own_model_checker(team_id, owner_scope_key) is not None
            except Exception:
                # Fail closed: if we cannot verify whether the person configured /auth model me,
                # never send their personal text to the team model!
                self._logger.warning(
                    "event=dream_own_model_check_failed team_id=%s; skipping team synthesizer.",
                    team_id,
                    exc_info=True,
                )
                return fallback, False, True

        if has_own_model:
            if callable(self._own_model_synthesizer):
                try:
                    built = str(
                        self._own_model_synthesizer(episode_summaries, title, active_decisions) or ""
                    ).strip()
                    if built:
                        return built[:1200], True, False
                except Exception:
                    self._logger.warning(
                        "event=dream_own_model_synthesis_failed team_id=%s; falling back to deterministic summary.",
                        team_id,
                        exc_info=True,
                    )
            return fallback, False, True

        if callable(self._team_synthesizer):
            if not callable(self._own_model_checker):
                # Fail closed: never send personal text to the team model unless /auth model me is checked.
                self._logger.warning(
                    "event=dream_team_synthesizer_refused_without_own_model_checker team_id=%s",
                    team_id,
                )
                return fallback, False, True
            try:
                built = str(self._team_synthesizer(episode_summaries, title, active_decisions) or "").strip()
                if built:
                    return built[:1200], False, False
            except Exception:
                self._logger.warning(
                    "event=dream_team_synthesis_failed team_id=%s; falling back to deterministic summary.",
                    team_id,
                    exc_info=True,
                )
        return fallback, False, False

    def _maybe_embed_card(
        self,
        *,
        title: str,
        summary_text: str,
        tags: Sequence[str],
        active_decisions: Sequence[str],
    ) -> tuple[Any, Any, Any]:
        if not callable(self._embedder):
            return ..., ..., ...
        card_text = " ".join(
            part
            for part in (title, " ".join(tags), " ".join(active_decisions), summary_text)
            if part
        ).strip()
        if not card_text:
            return ..., ..., ...
        try:
            vec = self._embedder(card_text)
            if vec is None:
                return ..., ..., ...
            return quantize_embedding_int8(vec)
        except Exception:
            self._logger.warning("event=dream_card_embed_failed; continuing without embedding.", exc_info=True)
            return ..., ..., ...

    def apply_actr_decay(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        now_utc: Optional[str] = None,
        deadline: Optional[float] = None,
    ) -> int:
        """Recompute ACT-R activation scores and transition ``active <-> dormant`` topics cleanly."""

        clean_team, _scope, clean_owner = require_personal_scope(team_id, owner_scope_key)
        ts = now_utc or utc_now_iso()
        topics = self._repo.list_topics(
            team_id=clean_team,
            owner_scope_key=clean_owner,
            statuses=("active", "dormant"),
            limit=500,
            order_by="recent",
        )
        updated = 0
        for topic in topics:
            if deadline is not None and time.monotonic() >= deadline:
                break
            obs_ver = self._repo.get_index_version(team_id=clean_team, owner_scope_key=clean_owner)
            expected_token = obs_ver.token if obs_ver is not None else None
            episodes = self._repo.list_episodes(
                team_id=clean_team,
                owner_scope_key=clean_owner,
                topic_id=topic.topic_id,
                limit=200,
                order_by="newest",
            )
            touch_ts = [ep.ended_at_utc for ep in episodes] or [topic.last_active_at_utc]
            act = compute_actr_activation(touch_ts, now_utc=ts)
            new_status = topic.status
            if topic.status == "active" and act < DORMANT_ACTIVATION_THRESHOLD:
                new_status = "dormant"
            elif topic.status == "dormant" and act >= ACTIVE_REVIVAL_THRESHOLD:
                new_status = "active"
            if new_status != topic.status or abs(act - topic.activation_score) >= 0.05:
                try:
                    self._repo.update_topic(
                        team_id=clean_team,
                        owner_scope_key=clean_owner,
                        topic_id=topic.topic_id,
                        status=new_status,
                        activation_score=act,
                        expected_index_version=expected_token,
                        now_utc=ts,
                    )
                    updated += 1
                except DreamTopicStateChangedError:
                    self._logger.debug(
                        "event=dream_actr_decay_conflict_skipped team_id=%s topic_id=%s",
                        clean_team,
                        topic.topic_id,
                    )
        return updated

    def consolidate_conversation(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        conversation_id: str,
        allow_llm_synthesis: bool = False,
        max_turns: Optional[int] = None,
        max_seconds: Optional[float] = None,
        now_utc: Optional[str] = None,
    ) -> DreamConsolidationPassResult:
        """Run all four Dream consolidation stages on unconsolidated turns of one conversation."""

        return self.consolidate_owner(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            conversation_id=conversation_id,
            allow_llm_synthesis=allow_llm_synthesis,
            max_turns=max_turns,
            max_seconds=max_seconds,
            now_utc=now_utc,
        )

    def _collect_conversation_authority(
        self,
        *,
        conversation_id: str,
        owner_scope_key: str,
        batch_turns: Sequence[Mapping[str, Any]],
    ) -> tuple[set[int], set[str]]:
        """Collect all authoritative turn indices and artifact paths across the full stored conversation."""

        auth_turns: set[int] = set()
        auth_arts: set[str] = set()

        def _record_turn(turn: Mapping[str, Any]) -> None:
            t_idx = int(turn.get("turn_index") or 0)
            if t_idx > 0:
                auth_turns.add(t_idx)
            for art in turn.get("tool_artifact_manifest") or turn.get("artifact_summary") or ():
                if isinstance(art, Mapping):
                    p = str(art.get("storage_path") or art.get("path") or "").strip()
                    if p:
                        auth_arts.add(p)

        for turn in batch_turns:
            _record_turn(turn)

        get_turns = getattr(self._conv_store, "get_conversation_turns", None)
        if callable(get_turns):
            start_turn = 1
            for _page in range(20):
                rows = get_turns(
                    conversation_id=conversation_id,
                    start_turn=start_turn,
                    limit=200,
                    include_memory_review_turns=False,
                )
                if not rows:
                    break
                max_seen = start_turn - 1
                for row in rows:
                    r_idx = int(row.get("turn_index") or 0)
                    if r_idx > max_seen:
                        max_seen = r_idx
                    row_owner = str(row.get("owner_canonical_user_id") or "").strip()
                    if row_owner and row_owner != owner_scope_key:
                        continue
                    _record_turn(row)
                if len(rows) < 200 or max_seen < start_turn:
                    break
                start_turn = max_seen + 1
        return auth_turns, auth_arts

    def _maybe_merge_aliased_topic(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        topic_slug: str,
        now_utc: str,
    ) -> tuple[Optional[DreamTopicRecord], bool]:
        """If ``topic_slug`` has both its own topic and a tag-alias to another canonical topic, merge them."""

        alias_rec = self._repo.resolve_tag_alias(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            alias_tag=topic_slug,
        )
        if alias_rec is None:
            return None, False
        slug_topic = self._repo.get_topic_by_slug(
            team_id=team_id,
            owner_scope_key=owner_scope_key,
            slug=topic_slug,
            statuses=("active", "dormant"),
        )
        canonical_topic: Optional[DreamTopicRecord] = None
        if alias_rec.topic_id:
            cand = self._repo.get_topic(
                team_id=team_id,
                owner_scope_key=owner_scope_key,
                topic_id=alias_rec.topic_id,
                resolve_redirect=True,
            )
            if cand is not None and cand.status in {"active", "dormant"}:
                canonical_topic = cand
        if canonical_topic is None and alias_rec.canonical_tag:
            canonical_topic = self._repo.get_topic_by_slug(
                team_id=team_id,
                owner_scope_key=owner_scope_key,
                slug=alias_rec.canonical_tag,
                statuses=("active", "dormant"),
            )
        if (
            slug_topic is not None
            and canonical_topic is not None
            and slug_topic.topic_id != canonical_topic.topic_id
        ):
            merged = self._repo.merge_topics(
                team_id=team_id,
                owner_scope_key=owner_scope_key,
                source_topic_id=slug_topic.topic_id,
                target_topic_id=canonical_topic.topic_id,
                now_utc=now_utc,
            )
            return merged, True
        return None, False

    def _collect_explicit_topic_directives(
        self,
        user_text: str,
    ) -> list[tuple[str, str]]:
        """Parse explicit 'merge topic <old> into <new>' directives."""

        directives: list[tuple[str, str]] = []
        for raw_sentence in _SENTENCE_BREAK_RE.split(user_text):
            sent = raw_sentence.strip(" .,;:")
            if not sent or sent.endswith("?") or _CONDITIONAL_START_RE.match(sent) or _CONDITIONAL_TAIL_RE.search(sent):
                continue
            m = _EXPLICIT_TOPIC_MERGE_RE.match(sent)
            if not m:
                continue
            raw_src = m.group(1).strip(" .,;:'\"")
            raw_dst = m.group(2).strip(" .,;:'\"")
            src_slug = normalize_dream_slug(raw_src, fallback="")
            dst_slug = normalize_dream_slug(raw_dst, fallback="")
            if not src_slug or not dst_slug or src_slug == dst_slug:
                continue
            if _contains_redacted_marker(raw_src) or _contains_redacted_marker(raw_dst):
                continue
            directives.append((src_slug, dst_slug))
        return directives

    def consolidate_owner(
        self,
        *,
        team_id: str,
        owner_scope_key: str,
        conversation_id: Optional[str] = None,
        allow_llm_synthesis: bool = False,
        max_turns: Optional[int] = None,
        max_seconds: Optional[float] = None,
        now_utc: Optional[str] = None,
    ) -> DreamConsolidationPassResult:
        """Run bounded four-stage Dream consolidation for one verified owner."""

        clean_team, _scope, clean_owner = require_personal_scope(
            team_id, owner_scope_key, scope_kind=SCOPE_KIND_PERSONAL
        )
        turn_budget = max(1, int(max_turns if max_turns is not None else self._max_turns))
        time_budget = max(0.05, float(max_seconds if max_seconds is not None else self._max_seconds))
        deadline = time.monotonic() + time_budget
        ts = now_utc or utc_now_iso()

        valid_objs = self._safe_load_ids(self._valid_obj_loader, clean_team, clean_owner)
        valid_kbs = self._safe_load_ids(self._valid_kb_loader, clean_team, clean_owner)
        valid_scheds = self._safe_load_ids(self._valid_sched_loader, clean_team, clean_owner)

        convs_processed = 0
        turns_processed = 0
        turns_skipped_ephemeral = 0
        turns_skipped_ineligible = 0
        episodes_committed = 0
        topics_created = 0
        topics_updated = 0
        topics_resynthesized = 0
        topics_merged = 0
        cues_recorded = 0
        decisions_recorded = 0
        commit_conflicts = 0
        used_own_model = False
        skipped_team_for_own = False
        truncated = False
        commit_attempted = False
        breadcrumbs: list[dict[str, Any]] = []
        failed_cids: set[str] = set()
        attempted_healthy_turns = 0

        # Stage 1 outer loop: if one failing conversation fills a batch on an owner sweep,
        # skip it for this pass and fetch the next eligible candidates so healthy threads progress.
        max_fetch_rounds = 1 if conversation_id is not None else 6
        for _fetch_round in range(max_fetch_rounds):
            remaining_budget = turn_budget - attempted_healthy_turns
            if remaining_budget <= 0:
                break
            if commit_attempted and time.monotonic() >= deadline:
                truncated = True
                break
            raw_candidates = self._conv_store.list_dream_consolidation_candidates(
                owner_canonical_user_id=clean_owner,
                team_id=clean_team,
                conversation_id=conversation_id,
                exclude_conversation_ids=sorted(failed_cids) if failed_cids else None,
                limit=remaining_budget + 1,
            )
            round_truncated = len(raw_candidates) > remaining_budget
            candidates = raw_candidates[:remaining_budget]
            if not candidates:
                break
            truncated = truncated or round_truncated

            by_conv: dict[str, list[dict[str, Any]]] = {}
            for row in candidates:
                cid = str(row.get("conversation_id") or "").strip()
                if cid:
                    by_conv.setdefault(cid, []).append(dict(row))

            round_had_failure = False
            ordered_cids = sorted(
                by_conv,
                key=lambda c: (
                    min((str(t.get("created_at") or "") for t in by_conv[c]), default=""),
                    c,
                ),
            )
            for cid in ordered_cids:
                if commit_attempted and time.monotonic() >= deadline:
                    truncated = True
                    break
                try:
                    thread = self._conv_store.get_thread(cid)
                    if not thread:
                        turns_skipped_ineligible += len(by_conv[cid])
                        attempted_healthy_turns += len(by_conv[cid])
                        continue
                    if str(thread.get("team_id") or "").strip() != clean_team:
                        turns_skipped_ineligible += len(by_conv[cid])
                        attempted_healthy_turns += len(by_conv[cid])
                        continue
                    if str(thread.get("owner_canonical_user_id") or "").strip() != clean_owner:
                        turns_skipped_ineligible += len(by_conv[cid])
                        attempted_healthy_turns += len(by_conv[cid])
                        continue

                    earliest_tainted: Optional[int] = None
                    get_earliest = getattr(self._conv_store, "get_earliest_tainted_turn_index", None)
                    if callable(get_earliest):
                        earliest_tainted = get_earliest(cid)

                    latest_epoch: Optional[Mapping[str, Any]] = None
                    get_epoch = getattr(self._conv_store, "get_latest_context_epoch", None)
                    if callable(get_epoch):
                        latest_epoch = get_epoch(cid)
                    checkpoint = (
                        coerce_topic_checkpoint(latest_epoch.get("topic_states"))
                        if isinstance(latest_epoch, Mapping) and latest_epoch.get("topic_states")
                        else None
                    )
                    epoch_through_turn = (
                        int(latest_epoch.get("through_turn_index") or 0)
                        if isinstance(latest_epoch, Mapping)
                        else 0
                    )
                    epoch_has_taint = (earliest_tainted is not None) and (
                        epoch_through_turn == 0 or int(earliest_tainted) <= epoch_through_turn
                    )

                    thread_tags = _ClassifiedTurnTags()
                    get_thread_tags = getattr(self._conv_store, "list_thread_tags", None)
                    if callable(get_thread_tags):
                        thread_tags = _classify_tag_records(get_thread_tags(cid) or ())

                    turn_tags_map: dict[int, _ClassifiedTurnTags] = {}
                    get_turn_tags = getattr(self._conv_store, "list_turn_tags", None)
                    if callable(get_turn_tags):
                        for turn in by_conv[cid]:
                            t_idx = int(turn.get("turn_index") or 0)
                            if t_idx <= 0:
                                continue
                            classified_tt = _classify_tag_records(
                                get_turn_tags(conversation_id=cid, turn_index=t_idx) or ()
                            )
                            if classified_tt.topic_tags:
                                turn_tags_map[t_idx] = classified_tt

                    # Filter eligible substantive vs ephemeral turns, redacting each turn ONCE and caching.
                    conv_turns = sorted(by_conv[cid], key=lambda t: int(t.get("turn_index") or 0))
                    substantive_turns: list[dict[str, Any]] = []
                    eligible_turns: list[dict[str, Any]] = []
                    ephemeral_turn_indices: list[int] = []
                    cleaned_texts: dict[int, str] = {}
                    for turn in conv_turns:
                        t_idx = int(turn.get("turn_index") or 0)
                        if not is_eligible_dream_turn(turn, thread=thread):
                            turns_skipped_ineligible += 1
                            continue
                        eligible_turns.append(turn)
                        u_clean = _clean_user_text(turn)
                        cleaned_texts[t_idx] = u_clean
                        classified_for_turn = turn_tags_map.get(t_idx)
                        if is_ephemeral_chatter_turn(
                            {**turn, "problem_text": u_clean},
                            turn_tags=classified_for_turn.naming_tags if classified_for_turn else (),
                        ):
                            if t_idx > 0:
                                ephemeral_turn_indices.append(t_idx)
                            continue
                        substantive_turns.append(turn)

                    # Mark skipped ephemeral chatter turns atomically (dream_episode_id=NULL) so they
                    # never starve the 40-turn pass cap across sweeps or long conversations.
                    if ephemeral_turn_indices:
                        commit_attempted = True
                        ok_skip, skip_reason = self._repo.mark_turns_dream_skipped_with_guards(
                            team_id=clean_team,
                            owner_scope_key=clean_owner,
                            conversation_id=cid,
                            turn_indices=ephemeral_turn_indices,
                            now_utc=ts,
                        )
                        if ok_skip:
                            turns_skipped_ephemeral += len(ephemeral_turn_indices)
                        else:
                            commit_conflicts += 1
                            self._logger.info(
                                "event=dream_consolidation_ephemeral_mark_skipped conversation_id=%s reason=%s",
                                cid,
                                skip_reason,
                            )

                    attempted_healthy_turns += len(conv_turns)
                    if not substantive_turns:
                        continue
                    convs_processed += 1

                    authoritative_turn_indices, authoritative_artifacts = self._collect_conversation_authority(
                        conversation_id=cid,
                        owner_scope_key=clean_owner,
                        batch_turns=eligible_turns,
                    )

                    # Partition substantive turns in strict chronological turn order into runs that each
                    # end right after an untainted merge-directive turn. Within a run, non-directive
                    # segments commit first; the directive turn's segment commits last with
                    # post_commit_merges inside the SAME transaction (so the turn's own topic exists
                    # before the merge and any error rolls back both). If the budget expires or any
                    # earlier commit is refused, stop the conversation immediately so the directive
                    # turn and later turns stay unmarked for the next sweep.
                    turn_runs: list[tuple[list[dict[str, Any]], Optional[int], list[tuple[str, str]]]] = []
                    current_run: list[dict[str, Any]] = []
                    for turn in substantive_turns:
                        t_idx = int(turn.get("turn_index") or 0)
                        t_tainted, _t_src = _is_turn_tainted(turn, earliest_tainted_turn=earliest_tainted)
                        t_dirs = (
                            self._collect_explicit_topic_directives(cleaned_texts[t_idx])
                            if not t_tainted
                            else []
                        )
                        current_run.append(turn)
                        if t_dirs:
                            turn_runs.append((current_run, t_idx, t_dirs))
                            current_run = []
                    if current_run:
                        turn_runs.append((current_run, None, []))

                    # Load the owner's most recent stored topics and the newest prior episodes for
                    # this conversation; exact slug lookups always fall back to get_topic_by_slug
                    # so owners with >500 topics never treat an existing topic as brand new.
                    owner_topics: list[DreamTopicRecord] = list(
                        self._repo.list_topics(
                            team_id=clean_team,
                            owner_scope_key=clean_owner,
                            statuses=("active", "dormant"),
                            limit=500,
                            order_by="recent",
                        )
                    )
                    owner_by_slug: dict[str, DreamTopicRecord] = {t.slug: t for t in owner_topics}

                    def _resolve_stored_slug(raw_slug: str) -> Optional[DreamTopicRecord]:
                        if raw_slug in owner_by_slug:
                            return owner_by_slug[raw_slug]
                        direct = self._repo.get_topic_by_slug(
                            team_id=clean_team,
                            owner_scope_key=clean_owner,
                            slug=raw_slug,
                            statuses=("active", "dormant"),
                        )
                        if direct is not None:
                            owner_by_slug[direct.slug] = direct
                            return direct
                        alias_rec = self._repo.resolve_tag_alias(
                            team_id=clean_team,
                            owner_scope_key=clean_owner,
                            alias_tag=raw_slug,
                        )
                        if alias_rec is None:
                            return None
                        if alias_rec.topic_id:
                            aliased = self._repo.get_topic(
                                team_id=clean_team,
                                owner_scope_key=clean_owner,
                                topic_id=alias_rec.topic_id,
                                resolve_redirect=True,
                            )
                            if aliased is not None and aliased.status in {"active", "dormant"}:
                                owner_by_slug[aliased.slug] = aliased
                                return aliased
                        if alias_rec.canonical_tag in owner_by_slug:
                            return owner_by_slug[alias_rec.canonical_tag]
                        canonical_direct = self._repo.get_topic_by_slug(
                            team_id=clean_team,
                            owner_scope_key=clean_owner,
                            slug=alias_rec.canonical_tag,
                            statuses=("active", "dormant"),
                        )
                        if canonical_direct is not None:
                            owner_by_slug[canonical_direct.slug] = canonical_direct
                            return canonical_direct
                        return None

                    prior_ep_topics: list[tuple[int, str, str]] = []
                    in_conv_topic_order: list[str] = []
                    in_conv_titles: dict[str, str] = {}
                    in_conv_tokens: dict[str, set[str]] = {}
                    in_conv_entity_tags: dict[str, set[str]] = {}
                    in_conv_active_decs: dict[str, dict[str, str]] = {}
                    in_conv_known_decs: dict[str, dict[str, set[str]]] = {}
                    loaded_stored_decision_slugs: set[str] = set()
                    other_unconsolidated_min_ts: list[Optional[str]] = []

                    def _has_older_unconsolidated_turns(turn_ts: Optional[str], turn_idx: int) -> bool:
                        clean_ts = str(turn_ts or "").strip()
                        has_older_fn = getattr(self._conv_store, "has_older_unconsolidated_dream_turn", None)
                        if callable(has_older_fn):
                            return bool(
                                has_older_fn(
                                    owner_canonical_user_id=clean_owner,
                                    team_id=clean_team,
                                    before_created_at=clean_ts,
                                    current_conversation_id=cid,
                                    current_turn_index=turn_idx,
                                )
                            )
                        if not clean_ts:
                            return False
                        if not other_unconsolidated_min_ts:
                            other_rows = self._conv_store.list_dream_consolidation_candidates(
                                owner_canonical_user_id=clean_owner,
                                team_id=clean_team,
                                exclude_conversation_ids=[cid],
                                limit=20,
                            )
                            ts_vals = [
                                str(r.get("created_at") or "").strip()
                                for r in (other_rows or ())
                                if str(r.get("created_at") or "").strip()
                            ]
                            other_unconsolidated_min_ts.append(min(ts_vals) if ts_vals else None)
                        earliest_other = other_unconsolidated_min_ts[0]
                        return bool(earliest_other and earliest_other < clean_ts)

                    def _register_stored_topic_in_conv(topic: DreamTopicRecord) -> DreamTopicRecord:
                        resolved = self._repo.get_topic(
                            team_id=clean_team,
                            owner_scope_key=clean_owner,
                            topic_id=topic.topic_id,
                            resolve_redirect=True,
                        )
                        live = resolved if (resolved is not None and resolved.status in {"active", "dormant"}) else topic
                        owner_by_slug[live.slug] = live
                        in_conv_titles[live.slug] = live.title
                        in_conv_tokens.setdefault(live.slug, set()).update(
                            extract_distinctive_tokens(f"{live.title} {live.summary_text[:200]}")
                        )
                        in_conv_entity_tags.setdefault(live.slug, set()).update(
                            str(t).strip() for t in live.tags if _is_entity_structural_tag(str(t))
                        )
                        if live.slug not in loaded_stored_decision_slugs:
                            loaded_stored_decision_slugs.add(live.slug)
                            prior_decs = self._repo.list_decisions(
                                team_id=clean_team,
                                owner_scope_key=clean_owner,
                                topic_id=live.topic_id,
                                statement_kinds=("assert",),
                            )
                            active_map = in_conv_active_decs.setdefault(live.slug, {})
                            known_map = in_conv_known_decs.setdefault(live.slug, {})
                            for pdec in prior_decs:
                                known_map.setdefault(pdec.decision_key, set()).update(
                                    _content_tokens(f"{pdec.decision_key} {pdec.decision_text}")
                                )
                                if pdec.status == "active":
                                    active_map[pdec.decision_key] = pdec.decision_text
                        return live

                    prior_episodes = self._repo.list_episodes(
                        team_id=clean_team,
                        owner_scope_key=clean_owner,
                        conversation_id=cid,
                        limit=100,
                        order_by="newest",
                    )
                    if prior_episodes:
                        ordered_prior = sorted(
                            prior_episodes,
                            key=lambda ep: (
                                max(ep.turn_indices, default=0),
                                str(ep.ended_at_utc or ""),
                                str(ep.episode_id),
                            ),
                        )
                        prior_topics_by_id: dict[str, DreamTopicRecord] = {}
                        for ep in ordered_prior:
                            if not ep.topic_id:
                                continue
                            resolved = prior_topics_by_id.get(ep.topic_id)
                            if resolved is None:
                                resolved = self._repo.get_topic(
                                    team_id=clean_team,
                                    owner_scope_key=clean_owner,
                                    topic_id=ep.topic_id,
                                    resolve_redirect=True,
                                )
                                if resolved is not None and resolved.status in {"active", "dormant"}:
                                    prior_topics_by_id[ep.topic_id] = resolved
                                    prior_topics_by_id[resolved.topic_id] = resolved
                            if resolved is not None and resolved.status in {"active", "dormant"}:
                                live_prior = _register_stored_topic_in_conv(resolved)
                                ep_max_turn = max((int(i) for i in (ep.turn_indices or ())), default=0)
                                prior_ep_topics.append((ep_max_turn, live_prior.slug, live_prior.title))
                                if live_prior.slug in in_conv_topic_order:
                                    in_conv_topic_order.remove(live_prior.slug)
                                in_conv_topic_order.insert(0, live_prior.slug)

                    conv_aborted = False
                    processed_turn_topics: list[tuple[int, str, str]] = list(prior_ep_topics)

                    def _previous_topic_strictly_before(cur_turn_idx: int) -> Optional[tuple[str, str]]:
                        best_idx = -1
                        best_pair: Optional[tuple[str, str]] = None
                        for prev_idx, prev_slug, prev_title in processed_turn_topics:
                            if 0 < prev_idx < cur_turn_idx and prev_idx >= best_idx:
                                best_idx = prev_idx
                                best_pair = (prev_slug, prev_title)
                        return best_pair

                    for run_turns, dir_turn_idx, run_merges in turn_runs:
                        if conv_aborted:
                            break
                        if commit_attempted and time.monotonic() >= deadline:
                            truncated = True
                            break

                        # Refresh stored topics at the start of each run so commits/merges from an
                        # earlier run in the same sweep are immediately visible.
                        owner_topics = list(
                            self._repo.list_topics(
                                team_id=clean_team,
                                owner_scope_key=clean_owner,
                                statuses=("active", "dormant"),
                                limit=500,
                                order_by="recent",
                            )
                        )
                        owner_by_slug = {t.slug: t for t in owner_topics}

                        seg_turns_by_key: dict[str, list[dict[str, Any]]] = {}
                        seg_title_by_key: dict[str, str] = {}
                        seg_explicit_alias_title_by_key: dict[str, str] = {}
                        turn_has_explicit_heading: dict[int, bool] = {}
                        seg_tokens_by_key: dict[str, set[str]] = {
                            k: set(v) for k, v in in_conv_tokens.items()
                        }
                        seg_tags_by_key: dict[str, list[str]] = {}
                        dir_seg_key: Optional[str] = None

                        for turn in run_turns:
                            if seg_turns_by_key and time.monotonic() >= deadline:
                                truncated = True
                                conv_aborted = True
                                break
                            t_idx = int(turn.get("turn_index") or 0)
                            user_text = cleaned_texts[t_idx]
                            t_tags = turn_tags_map.get(t_idx, _ClassifiedTurnTags())
                            def _load_topic_decs_for_probe(
                                topic_rec: DreamTopicRecord,
                            ) -> tuple[dict[str, str], dict[str, set[str]]]:
                                act_m: dict[str, str] = {}
                                kn_m: dict[str, set[str]] = {}
                                for pdec in self._repo.list_decisions(
                                    team_id=clean_team,
                                    owner_scope_key=clean_owner,
                                    topic_id=topic_rec.topic_id,
                                    statement_kinds=("assert",),
                                ):
                                    kn_m.setdefault(pdec.decision_key, set()).update(
                                        _content_tokens(f"{pdec.decision_key} {pdec.decision_text}")
                                    )
                                    if pdec.status == "active":
                                        act_m[pdec.decision_key] = pdec.decision_text
                                return act_m, kn_m

                            turn_prev_topic = _previous_topic_strictly_before(t_idx)
                            skey, stitle, _is_explicit, from_decision_route = _resolve_turn_segment_key(
                                turn=turn,
                                user_text=user_text,
                                turn_tags=t_tags,
                                checkpoint=checkpoint,
                                open_segments=seg_tokens_by_key,
                                ranker=self._ranker,
                                team_id=clean_team,
                                owner_scope_key=clean_owner,
                                thread=thread,
                                thread_tags=thread_tags,
                                last_turn_topic=turn_prev_topic,
                                in_conv_topic_order=in_conv_topic_order,
                                in_conv_topic_titles=in_conv_titles,
                                in_conv_active_decisions=in_conv_active_decs,
                                in_conv_known_decisions=in_conv_known_decs,
                                in_conv_entity_tags=in_conv_entity_tags,
                                owner_topics=owner_topics,
                                resolve_slug_fn=_resolve_stored_slug,
                                load_topic_decisions_fn=_load_topic_decs_for_probe,
                                epoch_has_taint=epoch_has_taint,
                            )
                            stored_for_turn = _resolve_stored_slug(skey)
                            if stored_for_turn is not None:
                                live_stored = _register_stored_topic_in_conv(stored_for_turn)
                                if _is_explicit and normalize_dream_slug(stitle) != live_stored.slug:
                                    seg_explicit_alias_title_by_key.setdefault(live_stored.slug, stitle)
                                else:
                                    stitle = live_stored.title
                                skey = live_stored.slug
                            seg_turns_by_key.setdefault(skey, []).append(turn)
                            seg_title_by_key.setdefault(skey, stitle)
                            turn_has_explicit_heading[t_idx] = bool(_is_explicit)
                            tok_delta = extract_distinctive_tokens(f"{stitle} {user_text}")
                            seg_tokens_by_key.setdefault(skey, set()).update(tok_delta)
                            in_conv_tokens.setdefault(skey, set()).update(tok_delta)
                            in_conv_titles.setdefault(skey, stitle)
                            # When a turn reaches a topic solely via the decision it names, never
                            # copy that turn's obj:/repo:/pr:/issue: tags onto the target topic.
                            if not from_decision_route:
                                in_conv_entity_tags.setdefault(skey, set()).update(t_tags.entity)
                            processed_turn_topics.append((t_idx, skey, in_conv_titles[skey]))
                            if skey in in_conv_topic_order:
                                in_conv_topic_order.remove(skey)
                            in_conv_topic_order.insert(0, skey)
                            # Keep in-flight conversation decisions synchronized with stored/prior sweeps
                            # so a retraction or replacement later in the same batch matches identically.
                            seg_active_map = in_conv_active_decs.setdefault(skey, {})
                            seg_known_map = in_conv_known_decs.setdefault(skey, {})
                            _extract_turn_decisions(
                                conversation_id=cid,
                                turn_index=t_idx,
                                user_text=user_text,
                                valid_from_utc=None,
                                active_by_key=seg_active_map,
                                known_by_key=seg_known_map,
                            )
                            if dir_turn_idx is not None and t_idx == dir_turn_idx:
                                dir_seg_key = skey
                            tags_to_attach = t_tags.naming_tags if from_decision_route else t_tags.topic_tags
                            for clean_t in tags_to_attach:
                                seg_tags_by_key.setdefault(skey, [])
                                if clean_t not in seg_tags_by_key[skey]:
                                    seg_tags_by_key[skey].append(clean_t)

                        # Commit non-directive segments in chronological turn order first, then the
                        # directive turn's segment last so earlier turns never get skipped on failure.
                        ordered_keys = sorted(
                            (k for k in seg_turns_by_key if k != dir_seg_key),
                            key=lambda k: (min(int(t.get("turn_index") or 0) for t in seg_turns_by_key[k]), k),
                        )
                        if dir_seg_key is not None and dir_seg_key in seg_turns_by_key:
                            ordered_keys.append(dir_seg_key)

                        for skey in ordered_keys:
                            if commit_attempted and time.monotonic() >= deadline:
                                truncated = True
                                conv_aborted = True
                                break
                            sturns = seg_turns_by_key[skey]
                            stitle = seg_title_by_key[skey]
                            stags = tuple(seg_tags_by_key.get(skey, ()))
                            turn_indices = tuple(sorted(int(t["turn_index"]) for t in sturns))

                            seg_tainted = False
                            seg_taint_sources: list[str] = []
                            for turn in sturns:
                                t_tainted, t_sources = _is_turn_tainted(turn, earliest_tainted_turn=earliest_tainted)
                                if t_tainted:
                                    seg_tainted = True
                                    for src in t_sources:
                                        if src not in seg_taint_sources:
                                            seg_taint_sources.append(src)

                            merged_target, did_merge = self._maybe_merge_aliased_topic(
                                team_id=clean_team,
                                owner_scope_key=clean_owner,
                                topic_slug=skey,
                                now_utc=ts,
                            )
                            if did_merge:
                                topics_merged += 1

                            pre_segment = ExtractedDreamSegment(
                                topic_key=skey,
                                title=stitle,
                                turn_indices=turn_indices,
                                episode_summary=" ".join(cleaned_texts[int(t["turn_index"])][:120] for t in sturns[:3]),
                                tags=stags,
                                merge_into_topic_id=merged_target.topic_id if merged_target is not None else None,
                            )

                            commit_res = None
                            existing_topic = None
                            did_resynthesize = False
                            for attempt in range(3):
                                observed_ver_rec = self._repo.get_index_version(
                                    team_id=clean_team,
                                    owner_scope_key=clean_owner,
                                )
                                observed_token = observed_ver_rec.token if observed_ver_rec is not None else ("", 0)
                                existing_topic = self._resolve_target_topic(
                                    team_id=clean_team,
                                    owner_scope_key=clean_owner,
                                    segment=pre_segment,
                                    explicit_heading=True,
                                )

                                active_by_key: dict[str, str] = {}
                                known_by_key: dict[str, set[str]] = {}
                                same_conv_prior_keys: set[str] = set()
                                if existing_topic is not None:
                                    all_prior_decs: Sequence[DreamDecisionRecord] = self._repo.list_decisions(
                                        team_id=clean_team,
                                        owner_scope_key=clean_owner,
                                        topic_id=existing_topic.topic_id,
                                        statement_kinds=("assert",),
                                    )
                                    for pdec in all_prior_decs:
                                        known_by_key.setdefault(pdec.decision_key, set()).update(
                                            _content_tokens(f"{pdec.decision_key} {pdec.decision_text}")
                                        )
                                        if pdec.source_conversation_id == cid:
                                            same_conv_prior_keys.add(pdec.decision_key)
                                        if pdec.status == "active":
                                            active_by_key[pdec.decision_key] = pdec.decision_text

                                extracted_decisions: list[ExtractedDecision] = []
                                decision_allow_cross: list[bool] = []
                                extracted_loops: list[str] = []
                                for turn in sturns:
                                    t_idx = int(turn["turn_index"])
                                    user_text = cleaned_texts[t_idx]
                                    vf = str(turn.get("created_at") or "").strip() or None
                                    turn_decs = _extract_turn_decisions(
                                        conversation_id=cid,
                                        turn_index=t_idx,
                                        user_text=user_text,
                                        valid_from_utc=vf,
                                        active_by_key=active_by_key,
                                        known_by_key=known_by_key,
                                        allow_deferred_unresolved=_has_older_unconsolidated_turns(vf, t_idx),
                                    )
                                    turn_explicit = turn_has_explicit_heading.get(t_idx, False)
                                    for d in turn_decs:
                                        extracted_decisions.append(d)
                                        # Never allow a cross-topic move for a decision that matched
                                        # an assertion already stated in this same conversation.
                                        can_cross = bool(
                                            d.deferred_target_fragment
                                            and not turn_explicit
                                            and d.decision_key not in same_conv_prior_keys
                                        )
                                        decision_allow_cross.append(can_cross)
                                        if (
                                            d.action != "retract"
                                            and d.decision_key not in PENDING_DECISION_KEYS
                                            and not d.deferred_target_fragment
                                        ):
                                            same_conv_prior_keys.add(d.decision_key)
                                    for loop in _extract_open_loops(user_text):
                                        if loop not in extracted_loops:
                                            extracted_loops.append(loop)

                                if checkpoint is not None and (seg_tainted or not epoch_has_taint):
                                    for ck_key, ck_state in checkpoint.topics.items():
                                        if normalize_dream_slug(ck_key) != skey:
                                            continue
                                        for ck_dec in ck_state.decisions:
                                            if ck_dec.turn_index is None:
                                                continue
                                            if not bool(getattr(ck_dec, "evidence_confirmed", False)):
                                                continue
                                            ck_turn_idx = int(ck_dec.turn_index)
                                            if ck_turn_idx not in turn_indices:
                                                continue
                                            clean_ck_key = redact_dream_text(str(ck_dec.key or "")).strip()
                                            clean_ck_val = redact_dream_text(str(ck_dec.value or "")).strip()
                                            if (
                                                not clean_ck_key
                                                or _is_secret_decision_key(clean_ck_key)
                                                or _contains_redacted_marker(clean_ck_key)
                                                or _contains_redacted_marker(clean_ck_val)
                                            ):
                                                continue
                                            cited_person_text = cleaned_texts.get(ck_turn_idx, "")
                                            ck_dkey = normalize_dream_slug(clean_ck_key, fallback="decision")
                                            ck_dtext = f"{clean_ck_key}: {clean_ck_val}".strip(": ")
                                            if not is_grounded_in_person_text(
                                                clean_ck_val or ck_dtext,
                                                cited_person_text,
                                                min_ratio=0.75,
                                            ) or not is_grounded_in_person_text(
                                                ck_dtext,
                                                cited_person_text,
                                                min_ratio=0.75,
                                            ):
                                                continue
                                            if not any(
                                                d.source_turn_index == ck_turn_idx and d.decision_key == ck_dkey
                                                for d in extracted_decisions
                                            ):
                                                extracted_decisions.append(
                                                    ExtractedDecision(
                                                        decision_key=ck_dkey,
                                                        decision_text=ck_dtext,
                                                        action="active",
                                                        source_conversation_id=cid,
                                                        source_turn_index=ck_turn_idx,
                                                    )
                                                )
                                                decision_allow_cross.append(False)

                                raw_cites = _extract_raw_citations(cid, sturns, cleaned_texts=cleaned_texts)
                                verified_cites = verify_segment_citations_gate1(
                                    raw_cites,
                                    conversation_id=cid,
                                    authoritative_turn_indices=authoritative_turn_indices,
                                    authoritative_artifact_paths=authoritative_artifacts,
                                    valid_objective_ids=valid_objs,
                                    valid_kb_refs=valid_kbs,
                                    valid_schedule_ids=valid_scheds,
                                )
                                # Derive episode_title strictly from this episode's own turns when
                                # attaching to an existing topic so deleting an earlier conversation
                                # never leaves its deleted title on surviving follow-up episodes.
                                if existing_topic is not None:
                                    own_ep_title = (
                                        seg_explicit_alias_title_by_key.get(skey)
                                        or _own_episode_title_from_turns(sturns, cleaned_texts)
                                    )
                                else:
                                    own_ep_title = stitle
                                ep_summary = _build_deterministic_episode_summary(
                                    title=own_ep_title or stitle,
                                    turns=sturns,
                                    tainted=seg_tainted,
                                    decisions=extracted_decisions,
                                    cleaned_texts=cleaned_texts,
                                )

                                rebuilt_summary_text: Optional[str] = None
                                did_resynthesize = False
                                existing_loops = set(existing_topic.open_loops) if existing_topic is not None else set()
                                open_loops_changed = bool(set(extracted_loops) - existing_loops)
                                needs_rebuild = (
                                    existing_topic is None
                                    or existing_topic.needs_resynthesis
                                    or not existing_topic.summary_text.strip()
                                    or bool(extracted_decisions)
                                    or open_loops_changed
                                    or (existing_topic.touches_since_synthesis + 1) >= self._resynth_k
                                )
                                if needs_rebuild:
                                    prior_ep_summaries: list[str] = []
                                    if existing_topic is not None:
                                        prior_eps = list(
                                            reversed(
                                                self._repo.list_episodes(
                                                    team_id=clean_team,
                                                    owner_scope_key=clean_owner,
                                                    topic_id=existing_topic.topic_id,
                                                    limit=200,
                                                    order_by="newest",
                                                )
                                            )
                                        )
                                        prior_ep_summaries = [
                                            ep.episode_summary for ep in prior_eps if ep.episode_summary.strip()
                                        ]
                                    all_ep_summaries = [*prior_ep_summaries, ep_summary]
                                    active_dec_texts = list(active_by_key.values())
                                    rebuilt_summary_text, u_own, s_team = self._synthesize_nonrolling_summary(
                                        team_id=clean_team,
                                        owner_scope_key=clean_owner,
                                        title=existing_topic.title if existing_topic is not None else stitle,
                                        episode_summaries=all_ep_summaries,
                                        active_decisions=active_dec_texts,
                                        allow_llm_synthesis=allow_llm_synthesis,
                                    )
                                    used_own_model = used_own_model or u_own
                                    skipped_team_for_own = skipped_team_for_own or s_team
                                    did_resynthesize = existing_topic is not None

                                card_emb: Any = ...
                                card_scale: Any = ...
                                card_dim: Any = ...
                                needs_embed = (
                                    self._embedder is not None
                                    and (
                                        existing_topic is None
                                        or did_resynthesize
                                        or existing_topic.card_embedding is None
                                    )
                                )
                                if needs_embed:
                                    card_emb, card_scale, card_dim = self._maybe_embed_card(
                                        title=existing_topic.title if existing_topic is not None else stitle,
                                        summary_text=(
                                            rebuilt_summary_text
                                            if rebuilt_summary_text is not None
                                            else (existing_topic.summary_text if existing_topic is not None else ep_summary)
                                        ),
                                        tags=tuple(sorted(set(stags) | set(existing_topic.tags if existing_topic else ()))),
                                        active_decisions=list(active_by_key.values()),
                                    )

                                cues_to_commit: list[DreamCueInput] = []
                                if not seg_tainted:
                                    owner_df = self._ranker.get_owner_term_doc_freq(
                                        team_id=clean_team,
                                        owner_scope_key=clean_owner,
                                    )
                                    existing_tokens = (
                                        existing_topic.pretokenized_text.split()
                                        if existing_topic is not None and existing_topic.pretokenized_text
                                        else tokenize_dream_text(f"{stitle} {' '.join(stags)}")
                                    )
                                    cue_origin = "confirmed" if existing_topic is not None else "dream"
                                    for turn in sturns:
                                        t_idx = int(turn["turn_index"])
                                        harvested = harvest_word_cues(
                                            cleaned_texts[t_idx],
                                            source_conversation_id=cid,
                                            source_turn_index=t_idx,
                                            origin=cue_origin,
                                            external_content_tainted=False,
                                            existing_topic_tokens=existing_tokens,
                                            owner_term_doc_freq=owner_df,
                                            max_cues=6,
                                        )
                                        cues_to_commit.extend(harvested)

                                dec_mutations = [
                                    DreamDecisionMutation(
                                        decision_key=d.decision_key,
                                        decision_text=d.decision_text,
                                        action=d.action,
                                        retraction_reason=d.retraction_reason,
                                        target_decision_text=d.target_decision_text,
                                        deferred_target_fragment=d.deferred_target_fragment,
                                        own_decision_key=d.own_decision_key,
                                        allow_cross_topic_rebind=allow_cross,
                                        source_conversation_id=d.source_conversation_id,
                                        source_turn_index=d.source_turn_index,
                                        external_content_tainted=seg_tainted,
                                        taint_sources=tuple(seg_taint_sources) if seg_tainted else (),
                                        valid_from_utc=d.valid_from_utc,
                                    )
                                    for d, allow_cross in zip(extracted_decisions, decision_allow_cross, strict=True)
                                ]

                                linked_records: dict[str, list[str]] = {"conversation_ids": [cid]}
                                if verified_cites.artifact_paths:
                                    linked_records["artifact_ids"] = list(verified_cites.artifact_paths)
                                if verified_cites.objective_ids:
                                    linked_records["objective_ids"] = list(verified_cites.objective_ids)
                                if verified_cites.kb_page_refs:
                                    linked_records["kb_page_ids"] = list(verified_cites.kb_page_refs)
                                if verified_cites.schedule_ids:
                                    linked_records["schedule_ids"] = list(verified_cites.schedule_ids)

                                seg_merges = run_merges if (skey == dir_seg_key and run_merges) else ()
                                needs_ver_guard = (rebuilt_summary_text is not None) or (card_emb is not ...)
                                commit_attempted = True
                                commit_res = self._repo.commit_episode_with_turn_guards(
                                    team_id=clean_team,
                                    owner_scope_key=clean_owner,
                                    conversation_id=cid,
                                    turn_indices=turn_indices,
                                    topic_id=existing_topic.topic_id if existing_topic is not None else None,
                                    create_title=stitle if existing_topic is None else None,
                                    create_slug=skey if existing_topic is None else None,
                                    episode_title=own_ep_title,
                                    episode_summary=ep_summary,
                                    open_loops=extracted_loops,
                                    tags=stags,
                                    citations={
                                        "conversation_ids": list(verified_cites.conversation_ids),
                                        "turn_indices": list(verified_cites.turn_indices),
                                        "artifact_paths": list(verified_cites.artifact_paths),
                                        "objective_ids": list(verified_cites.objective_ids),
                                        "kb_page_refs": list(verified_cites.kb_page_refs),
                                        "schedule_ids": list(verified_cites.schedule_ids),
                                    },
                                    linked_records=linked_records,
                                    external_content_tainted=seg_tainted,
                                    taint_sources=tuple(seg_taint_sources),
                                    decisions=dec_mutations,
                                    cues=cues_to_commit,
                                    post_commit_merges=seg_merges,
                                    rebuilt_summary_text=rebuilt_summary_text,
                                    card_embedding=card_emb,
                                    card_embedding_scale=card_scale,
                                    card_embedding_dim=card_dim,
                                    expected_index_version=observed_token if needs_ver_guard else None,
                                    now_utc=ts,
                                )
                                if commit_res.committed:
                                    break
                                commit_conflicts += 1
                                if (
                                    commit_res.reason == "topic_state_changed"
                                    and attempt < 2
                                    and time.monotonic() < deadline
                                ):
                                    still_pending = {
                                        int(r.get("turn_index") or 0)
                                        for r in (
                                            self._conv_store.list_dream_consolidation_candidates(
                                                owner_canonical_user_id=clean_owner,
                                                team_id=clean_team,
                                                conversation_id=cid,
                                                limit=max(len(turn_indices) + 40, 100),
                                            )
                                            or ()
                                        )
                                    }
                                    if set(turn_indices).issubset(still_pending):
                                        self._logger.info(
                                            "event=dream_consolidation_commit_retrying conversation_id=%s attempt=%d",
                                            cid,
                                            attempt + 1,
                                        )
                                        continue
                                break

                            if commit_res is None or not commit_res.committed:
                                self._logger.info(
                                    "event=dream_consolidation_commit_skipped conversation_id=%s reason=%s",
                                    cid,
                                    commit_res.reason if commit_res is not None else "unknown",
                                )
                                # Stop this conversation on any refused commit so later turns/directives
                                # remain strictly ordered and unmarked for the next sweep.
                                conv_aborted = True
                                break

                            turns_processed += len(turn_indices)
                            episodes_committed += 1
                            topics_merged += commit_res.merged_count
                            if existing_topic is None:
                                topics_created += 1
                            else:
                                topics_updated += 1
                            if did_resynthesize:
                                topics_resynthesized += 1
                            cues_recorded += commit_res.cue_count
                            decisions_recorded += len(commit_res.decision_ids)
                            # Synchronize in-sweep conversation maps with the committed canonical
                            # topic slug so subsequent runs in this sweep continue it identically.
                            if commit_res.topic_id:
                                committed_topic = self._repo.get_topic(
                                    team_id=clean_team,
                                    owner_scope_key=clean_owner,
                                    topic_id=commit_res.topic_id,
                                    resolve_redirect=True,
                                )
                                if committed_topic is not None and committed_topic.status in {"active", "dormant"}:
                                    c_slug = committed_topic.slug
                                    owner_by_slug[c_slug] = committed_topic
                                    if c_slug != skey:
                                        in_conv_titles[c_slug] = committed_topic.title
                                        in_conv_tokens.setdefault(c_slug, set()).update(
                                            in_conv_tokens.pop(skey, set())
                                        )
                                        in_conv_entity_tags.setdefault(c_slug, set()).update(
                                            in_conv_entity_tags.pop(skey, set())
                                        )
                                        in_conv_active_decs.setdefault(c_slug, {}).update(
                                            in_conv_active_decs.pop(skey, {})
                                        )
                                        for dk, dvals in in_conv_known_decs.pop(skey, {}).items():
                                            in_conv_known_decs.setdefault(c_slug, {}).setdefault(dk, set()).update(dvals)
                                        if skey in in_conv_topic_order:
                                            in_conv_topic_order = [
                                                c_slug if x == skey else x for x in in_conv_topic_order
                                            ]
                                        processed_turn_topics = [
                                            (pi, c_slug if ps == skey else ps, committed_topic.title if ps == skey else pt)
                                            for pi, ps, pt in processed_turn_topics
                                        ]
                                    loaded_stored_decision_slugs.discard(c_slug)
                                    in_conv_active_decs[c_slug] = {}
                                    _register_stored_topic_in_conv(committed_topic)
                            breadcrumbs.append(
                                {
                                    "topic_id": commit_res.topic_id,
                                    "episode_id": commit_res.episode_id,
                                    "turn_indices": list(turn_indices),
                                }
                            )
                    commit_attempted = True
                except Exception:
                    # One malformed conversation must never stop other conversations or starve the queue.
                    commit_attempted = True
                    failed_cids.add(cid)
                    round_had_failure = True
                    self._logger.warning(
                        "event=dream_consolidation_conversation_failed team_id=%s conversation_id=%s",
                        clean_team,
                        cid,
                        exc_info=True,
                    )

            if not round_had_failure:
                break

        if truncated and episodes_committed == 0 and turns_processed == 0 and turns_skipped_ephemeral == 0:
            self._logger.warning(
                "event=dream_consolidation_budget_exhausted_zero_commits team_id=%s",
                clean_team,
            )

        # Update ACT-R activation decay on owner sweeps or after commits (only if still within budget).
        if (episodes_committed > 0 or conversation_id is None) and time.monotonic() < deadline:
            try:
                self.apply_actr_decay(
                    team_id=clean_team,
                    owner_scope_key=clean_owner,
                    now_utc=ts,
                    deadline=deadline,
                )
            except Exception as exc:
                self._logger.warning(
                    "Dream ACT-R decay failed after consolidation; preserving committed episodes. "
                    "event=dream_actr_decay_failed team_id=%s error=%s",
                    clean_team,
                    exc,
                )

        return DreamConsolidationPassResult(
            owner_scope_key=clean_owner,
            conversations_processed=convs_processed,
            turns_processed=turns_processed,
            turns_skipped_ephemeral=turns_skipped_ephemeral,
            turns_skipped_ineligible=turns_skipped_ineligible,
            episodes_committed=episodes_committed,
            topics_created=topics_created,
            topics_updated=topics_updated,
            topics_resynthesized=topics_resynthesized,
            topics_merged=topics_merged,
            cues_recorded=cues_recorded,
            decisions_recorded=decisions_recorded,
            commit_conflicts=commit_conflicts,
            breadcrumbs=tuple(breadcrumbs),
            truncated_by_budget=truncated,
            used_own_model=used_own_model,
            skipped_team_model_for_own_model_user=skipped_team_for_own,
        )


# -- Deduplicated Entry Points (Post-Compaction & MemReview Sweep) ----------------------


def build_dream_citation_loaders(
    *,
    knowledge_repository: Any = None,
    schedule_store: Any = None,
    objective_repository: Any = None,
    task_manager: Any = None,
) -> tuple[Optional[CitationIdLoader], Optional[CitationIdLoader], Optional[CitationIdLoader]]:
    """Build Gate-1 citation id loaders scoped to the verified person's authoritative stores."""

    obj_repo = objective_repository or getattr(task_manager, "objective_repository", None)
    obj_loader: Optional[CitationIdLoader] = None
    if obj_repo is not None and callable(getattr(obj_repo, "list_objectives_for_user", None)):

        def _load_objectives(team_id: str, owner: str) -> set[str]:
            items = obj_repo.list_objectives_for_user(
                owner_canonical_user_id=owner,
                team_id=team_id,
                include_closed=True,
                limit=500,
            )
            return {
                str(getattr(obj, "objective_id", "") or "").strip()
                for obj in (items or ())
                if str(getattr(obj, "objective_id", "") or "").strip()
            }

        obj_loader = _load_objectives

    kb_loader: Optional[CitationIdLoader] = None
    if knowledge_repository is not None and callable(getattr(knowledge_repository, "list_catalog_entries", None)):

        def _load_kb(team_id: str, owner: str) -> set[str]:
            entries = knowledge_repository.list_catalog_entries(
                team_id=team_id,
                reader_person_id=owner,
                limit=1000,
                per_topic_limit=500,
            )
            refs: set[str] = set()
            for entry in entries or ():
                pid = str(getattr(entry, "page_id", "") or "").strip()
                slug = str(getattr(entry, "slug", "") or "").strip()
                if pid:
                    refs.add(pid)
                if slug:
                    refs.add(slug)
            return refs

        kb_loader = _load_kb

    sched_loader: Optional[CitationIdLoader] = None
    if schedule_store is not None and callable(getattr(schedule_store, "list_valid_scheduled_messages", None)):

        def _load_schedules(team_id: str, owner: str) -> set[str]:
            msgs = schedule_store.list_valid_scheduled_messages(team_id=team_id)
            out: set[str] = set()
            for msg in msgs or ():
                if owner_canonical_user_id_for_schedule(msg) != owner:
                    continue
                sid = str(getattr(msg, "schedule_id", "") or "").strip()
                if sid:
                    out.add(sid)
            return out

        sched_loader = _load_schedules

    return obj_loader, kb_loader, sched_loader


def make_post_compaction_dream_hook(
    dream_repository: Optional[DreamTopicRepository],
    ranker: Optional[DreamRecallRanker],
    *,
    stores: Any = None,
    knowledge_repository: Any = None,
    schedule_store: Any = None,
    objective_repository: Any = None,
    task_manager: Any = None,
    max_turns_per_pass: int = DEFAULT_MAX_TURNS_PER_PASS,
    max_seconds_per_pass: float = DEFAULT_MAX_SECONDS_PER_PASS,
    logger_: Optional[logging.Logger] = None,
) -> Optional[Callable[[ConversationStore, Mapping[str, Any], Sequence[Mapping[str, Any]], Mapping[str, Any]], Any]]:
    """Build a bounded, strictly deterministic post-compaction Dream consolidation callback.

    Resolves ``stores`` lazily on each invocation so stores created after agent construction
    (such as ``schedule_store`` initialized via ``ensure_schedule_store()``) are picked up.
    """

    if dream_repository is None or ranker is None:
        return None
    log = logger_ or logger

    def _hook(
        store: ConversationStore,
        thread: Mapping[str, Any],
        turns_to_compact: Sequence[Mapping[str, Any]],
        epoch: Mapping[str, Any],
    ) -> Optional[DreamConsolidationPassResult]:
        team_id = str(thread.get("team_id") or "").strip()
        owner = str(thread.get("owner_canonical_user_id") or "").strip()
        conv_id = str(thread.get("conversation_id") or "").strip()
        if not (team_id and owner and conv_id) or is_worker_conversation_id(conv_id):
            return None
        obj_loader, kb_loader, sched_loader = build_dream_citation_loaders(
            knowledge_repository=(
                knowledge_repository if knowledge_repository is not None else getattr(stores, "knowledge_repository", None)
            ),
            schedule_store=(
                schedule_store if schedule_store is not None else getattr(stores, "schedule_store", None)
            ),
            objective_repository=(
                objective_repository if objective_repository is not None else getattr(stores, "objective_repository", None)
            ),
            task_manager=task_manager,
        )
        runtime = DreamConsolidationRuntime(
            dream_repository=dream_repository,
            ranker=ranker,
            conversation_store=store,
            max_turns_per_pass=max_turns_per_pass,
            max_seconds_per_pass=max_seconds_per_pass,
            valid_objective_ids_loader=obj_loader,
            valid_kb_refs_loader=kb_loader,
            valid_schedule_ids_loader=sched_loader,
            logger_=log,
        )
        result = runtime.consolidate_conversation(
            team_id=team_id,
            owner_scope_key=owner,
            conversation_id=conv_id,
            allow_llm_synthesis=False,
        )
        epoch_id = str(epoch.get("context_epoch_id") or "").strip() if isinstance(epoch, Mapping) else ""
        updater = getattr(store, "update_context_epoch_dream_breadcrumbs", None)
        if epoch_id and callable(updater):
            try:
                compacted_turn_indices = {
                    int(t.get("turn_index") or 0)
                    for t in (turns_to_compact or ())
                    if isinstance(t, Mapping) and int(t.get("turn_index") or 0) > 0
                }
                crumbs: list[dict[str, Any]] = []
                seen_crumb_keys: set[tuple[str, str]] = set()
                for crumb in result.breadcrumbs:
                    c_turns = {int(i) for i in (crumb.get("turn_indices") or ()) if int(i) > 0}
                    if compacted_turn_indices and c_turns and not (c_turns & compacted_turn_indices):
                        continue
                    tid = str(crumb.get("topic_id") or "").strip()
                    eid = str(crumb.get("episode_id") or "").strip()
                    if tid and eid and (tid, eid) not in seen_crumb_keys:
                        seen_crumb_keys.add((tid, eid))
                        crumbs.append({"topic_id": tid, "episode_id": eid})
                conv_episodes = dream_repository.list_episodes(
                    team_id=team_id,
                    owner_scope_key=owner,
                    conversation_id=conv_id,
                    limit=100,
                    order_by="newest",
                )
                for ep in conv_episodes:
                    if not compacted_turn_indices or (set(ep.turn_indices) & compacted_turn_indices):
                        key = (str(ep.topic_id), str(ep.episode_id))
                        if key[0] and key[1] and key not in seen_crumb_keys:
                            seen_crumb_keys.add(key)
                            crumbs.append({"topic_id": ep.topic_id, "episode_id": ep.episode_id})
                if crumbs:
                    updater(epoch_id, crumbs)
            except Exception as exc:
                log.warning(
                    "Failed to persist Layer-3 Dream breadcrumbs onto compacted context epoch; "
                    "continuing without breadcrumbs. event=dream_epoch_breadcrumbs_failed "
                    "conversation_id=%s context_epoch_id=%s error=%s",
                    conv_id,
                    epoch_id,
                    exc,
                )
        return result

    return _hook


def run_memory_review_dream_sweep(
    agent: Any,
    *,
    owner_canonical_user_id: str,
    max_turns_per_pass: int = DEFAULT_MAX_TURNS_PER_PASS,
    max_seconds_per_pass: float = DEFAULT_MAX_SECONDS_PER_PASS,
) -> Optional[DreamConsolidationPassResult]:
    """Run a bounded, strictly deterministic Dream sweep during MemReview schedule preparation.

    Deduplicates automatically with post-compaction triggers via ``dream_consolidated_at_utc``.
    """

    from runtime_settings.memory_config import dream_consolidation_enabled

    if not dream_consolidation_enabled(getattr(agent, "memory_config", None)):
        return None
    stores = getattr(agent, "stores", None)
    dream_repo = getattr(stores, "dream_topic_repository", None)
    ranker = getattr(stores, "dream_recall_ranker", None)
    conv_store = getattr(stores, "conversation_store", None)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    owner = str(owner_canonical_user_id or "").strip()
    if dream_repo is None or ranker is None or conv_store is None or not (team_id and owner):
        return None
    obj_loader, kb_loader, sched_loader = build_dream_citation_loaders(
        knowledge_repository=getattr(stores, "knowledge_repository", None),
        schedule_store=getattr(stores, "schedule_store", None),
        objective_repository=getattr(stores, "objective_repository", None),
        task_manager=getattr(agent, "task_manager", None),
    )
    runtime = DreamConsolidationRuntime(
        dream_repository=dream_repo,
        ranker=ranker,
        conversation_store=conv_store,
        max_turns_per_pass=max_turns_per_pass,
        max_seconds_per_pass=max_seconds_per_pass,
        own_model_checker=make_agent_own_model_checker(agent),
        valid_objective_ids_loader=obj_loader,
        valid_kb_refs_loader=kb_loader,
        valid_schedule_ids_loader=sched_loader,
        logger_=getattr(agent, "logger", logger),
    )
    return runtime.consolidate_owner(
        team_id=team_id,
        owner_scope_key=owner,
        allow_llm_synthesis=False,
    )


def make_agent_own_model_checker(agent: Any) -> OwnModelChecker:
    """Return an ``OwnModelChecker`` backed by ``custom_agents.person_model_runtime.own_model``."""

    from custom_agents.person_model_runtime import own_model as resolve_own_model

    def _check(team_id: str, owner_scope_key: str) -> Any:
        del team_id
        return resolve_own_model(agent, owner_scope_key)

    return _check


__all__ = [
    "ACTR_DECAY_EXPONENT",
    "ACTIVE_REVIVAL_THRESHOLD",
    "ATTACH_BM25_THRESHOLD",
    "DEFAULT_MAX_SECONDS_PER_PASS",
    "DEFAULT_MAX_TURNS_PER_PASS",
    "DORMANT_ACTIVATION_THRESHOLD",
    "DreamConsolidationPassResult",
    "DreamConsolidationRuntime",
    "ExtractedCitations",
    "ExtractedDecision",
    "ExtractedDreamSegment",
    "RESYNTHESIS_TOUCH_THRESHOLD",
    "build_dream_citation_loaders",
    "can_promote_dream_to_pinned_memory",
    "compute_actr_activation",
    "is_eligible_dream_turn",
    "is_ephemeral_chatter_turn",
    "make_agent_own_model_checker",
    "make_post_compaction_dream_hook",
    "run_memory_review_dream_sweep",
    "verify_segment_citations_gate1",
]

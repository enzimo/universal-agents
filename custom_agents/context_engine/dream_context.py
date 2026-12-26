"""Layer-2 Frozen Active Topic Map and Layer-4 Decision Micro-Cards with Retraction Tripwires.

Maintains prompt-cache stability on Layer 2 while surfacing longitudinal personal
topic recall on Layer 4:
- Layer 2 (``<dream_topic_map read_only="true">``): selects the most active/recent
  untainted personal topics that fit within the token budget (~250 tokens), then
  orders those selected topics stably by ``(epoch_inserted_seq ASC, topic_id ASC)``.
  Entries compare strictly by ``(topic_id, title, active_decisions_sha256)`` — never
  ``last_active_at_utc``, ``activation_score``, ``touch_count``, or ``summary_text`` —
  so routine turns produce zero deltas and keep ``diverged_at=none``. Mid-epoch
  additions and non-retraction decision updates append compact ``<topic_delta rev="k">``
  entries including the current ``NOW:`` decision summary, while deletion, merge,
  decision retraction, newly-tainted topics, person departure, or delta-cap overflow
  force an immediate clean rebake.
- Layer 4 (``<dream_recall_cards read_only="true">``): on verified
  human-to-TeamLead turns only, ranks up to Top-3 personal topics (with
  Active-Topic Suppression Guard for topics already visible in the active
  conversation) requiring a distinctive non-common match against topic structure
  (title/slug, tags, active decisions, or learned cues — strictly title/slug or
  cues for tainted topics; never summary-only filler words), and appends narrow
  deterministic Retraction/Supersession Tripwire Badges read directly from
  ``dream_topic_decisions``. Tainted topics omit ``NOW:`` and return their taint
  sources so callers record durable taint strictly after budget checks confirm
  the block is actually rendered.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
from typing import Any, Optional

from custom_agents.dream_cue_learning import redact_dream_text
from custom_agents.turn_provenance import (
    DREAM_RECALL_CARDS_TAG,
    DREAM_TOPIC_MAP_TAG,
    neutralize_fence_tags,
)
from custom_agents.verified_sender import sanitize_single_line_metadata
from storage.dream_topic_repository import (
    DreamDecisionRecord,
    DreamTopicRecord,
    SCOPE_KIND_PERSONAL,
    tokenize_dream_text,
)

logger = logging.getLogger(__name__)

DEFAULT_DREAM_TOPIC_MAP_TOKEN_BUDGET = 250
DEFAULT_DREAM_TOPIC_MAP_MAX_TOPICS = 15
DEFAULT_DREAM_LAYER4_MAX_TOKENS = 320
MIN_DREAM_LAYER4_HEADROOM_TOKENS = 48
MAX_DREAM_LAYER4_CARDS = 3
MAX_DREAM_TRIPWIRE_BADGES = 3

TokenEstimator = Callable[[str], int]

# Common conversational and request words excluded from distinctive topic/tripwire matching
# so everyday prompts ("thanks, please continue", "check the unit tests", "what is on my
# calendar today?", "write a new poem") never trigger false-positive cards or taint propagation.
_COMMON_CONVERSATIONAL_WORDS: frozenset[str] = frozenset(
    {
        "about",
        "actually",
        "add",
        "after",
        "all",
        "also",
        "already",
        "always",
        "and",
        "another",
        "answer",
        "any",
        "app",
        "are",
        "back",
        "been",
        "before",
        "being",
        "best",
        "brief",
        "build",
        "but",
        "can",
        "change",
        "changed",
        "chat",
        "check",
        "close",
        "code",
        "continue",
        "conversation",
        "could",
        "current",
        "data",
        "day",
        "days",
        "decided",
        "decision",
        "default",
        "delete",
        "detail",
        "details",
        "did",
        "different",
        "does",
        "doing",
        "done",
        "draft",
        "file",
        "files",
        "find",
        "first",
        "fix",
        "for",
        "forward",
        "from",
        "get",
        "give",
        "going",
        "good",
        "got",
        "great",
        "had",
        "has",
        "have",
        "help",
        "here",
        "how",
        "info",
        "information",
        "instead",
        "into",
        "item",
        "items",
        "its",
        "just",
        "keep",
        "know",
        "last",
        "latest",
        "let",
        "like",
        "link",
        "list",
        "long",
        "look",
        "main",
        "make",
        "maybe",
        "message",
        "month",
        "more",
        "need",
        "new",
        "next",
        "not",
        "note",
        "notes",
        "now",
        "okay",
        "one",
        "only",
        "onto",
        "open",
        "other",
        "our",
        "out",
        "over",
        "page",
        "plan",
        "please",
        "primary",
        "project",
        "put",
        "question",
        "quick",
        "read",
        "ready",
        "really",
        "recent",
        "remove",
        "reply",
        "report",
        "review",
        "run",
        "said",
        "same",
        "says",
        "second",
        "see",
        "send",
        "service",
        "set",
        "shall",
        "short",
        "should",
        "show",
        "site",
        "some",
        "stack",
        "start",
        "status",
        "still",
        "stop",
        "store",
        "summary",
        "sure",
        "switch",
        "system",
        "take",
        "task",
        "tasks",
        "tell",
        "test",
        "tests",
        "than",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "thread",
        "time",
        "today",
        "tomorrow",
        "tool",
        "topic",
        "try",
        "under",
        "update",
        "use",
        "used",
        "using",
        "very",
        "want",
        "was",
        "week",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "work",
        "working",
        "would",
        "write",
        "year",
        "yes",
        "yesterday",
        "you",
        "your",
    }
)


def _default_estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _clean_single_line(value: Any, *, max_chars: int = 100) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    return sanitize_single_line_metadata(
        neutralize_fence_tags(redact_dream_text(raw)),
        fallback="",
        max_chars=max_chars,
    )


def _short_iso_date(raw_iso: Optional[str]) -> str:
    text = str(raw_iso or "").strip()
    if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
        return text[:10]
    return text[:16] if text else "unknown"


def _is_nonspaced_script_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF  # Hiragana & Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
        or 0x0E00 <= code <= 0x0E7F  # Thai
    )


def _is_nonspaced_token(tok: str) -> bool:
    return any(_is_nonspaced_script_char(ch) for ch in tok)


def _is_distinctive_token(tok: str) -> bool:
    if not tok or tok.isdigit():
        return False
    if _is_nonspaced_token(tok):
        return len(tok) >= 2
    return len(tok) >= 3 and tok not in _COMMON_CONVERSATIONAL_WORDS


def _distinctive_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize_dream_text(text) if _is_distinctive_token(tok)}


def topic_matches_query_distinctively(
    topic: DreamTopicRecord,
    *,
    query_tokens: set[str],
    active_decisions: Sequence[DreamDecisionRecord] = (),
    matched_cues: Sequence[str] = (),
    strict_tainted: bool = True,
) -> bool:
    """Relevance gate requiring a distinctive structural match (never summary-only filler words).

    - Non-spaced scripts (CJK/Thai) keep 2-character tokens; space-delimited scripts
      require >=3 characters and exclude common conversational words.
    - Exact title or exact tag token containment is always accepted (supporting short
      or common-word titles such as 'Code Review', 'Project Plan', 'CI', 'Go UI',
      and CJK titles).
    - Tainted topics under automatic Layer-4 injection (``strict_tainted=True``)
      require a strong match: a learned cue, exact title containment, or at least
      two distinctive title tokens (all of them when the title has only one).
    """

    if not query_tokens:
        return False

    title_all_tokens = set(tokenize_dream_text(topic.title))
    exact_title_match = bool(title_all_tokens) and title_all_tokens.issubset(query_tokens)
    exact_tag_match = any(
        bool(tt := set(tokenize_dream_text(str(tag)))) and tt.issubset(query_tokens)
        for tag in (topic.tags or ())
    )

    distinctive_query = {tok for tok in query_tokens if _is_distinctive_token(tok)}
    title_tokens = _distinctive_tokens(f"{topic.title} {topic.slug}")
    cue_tokens: set[str] = set()
    for cue in matched_cues or ():
        cue_tokens.update(_distinctive_tokens(str(cue)))

    is_tainted = bool(topic.external_content_tainted) or any(
        bool(d.external_content_tainted) for d in active_decisions
    )
    if is_tainted:
        if bool(distinctive_query & cue_tokens) or exact_title_match:
            return True
        if strict_tainted:
            overlap = distinctive_query & title_tokens
            if len(title_tokens) == 1:
                return len(overlap) >= 1
            return len(overlap) >= 2
        return exact_tag_match or bool(distinctive_query & title_tokens)

    if exact_title_match or exact_tag_match:
        return True
    if not distinctive_query:
        return False

    tag_tokens: set[str] = set()
    for tag in topic.tags or ():
        tag_tokens.update(_distinctive_tokens(str(tag)))
    dec_tokens: set[str] = set()
    for dec in active_decisions:
        if dec.status == "active" and dec.statement_kind == "assert" and not dec.external_content_tainted:
            dec_tokens.update(_distinctive_tokens(f"{dec.decision_key} {dec.decision_text}"))

    return bool(distinctive_query & (title_tokens | tag_tokens | dec_tokens | cue_tokens))


def wrap_dream_topic_map_block(body: str) -> str:
    """Wrap the Layer-2 Frozen Active Topic Map in a read-only structural fence."""

    safe_body = neutralize_fence_tags(body).strip()
    if not safe_body:
        return ""
    return f'<{DREAM_TOPIC_MAP_TAG} read_only="true">\n{safe_body}\n</{DREAM_TOPIC_MAP_TAG}>'


def wrap_dream_recall_cards_block(body: str) -> str:
    """Wrap Layer-4 decision micro-cards and retraction badges in a read-only structural fence."""

    safe_body = neutralize_fence_tags(body).strip()
    if not safe_body:
        return ""
    return f'<{DREAM_RECALL_CARDS_TAG} read_only="true">\n{safe_body}\n</{DREAM_RECALL_CARDS_TAG}>'


def compute_active_decisions_sha256(decisions: Sequence[DreamDecisionRecord]) -> str:
    """Deterministic digest of a topic's active untainted assert decisions only."""

    canonical_items = sorted(
        (
            str(d.decision_key or "").strip(),
            _clean_single_line(d.decision_text, max_chars=240),
        )
        for d in decisions
        if d.status == "active"
        and d.statement_kind == "assert"
        and not d.external_content_tainted
    )
    if not canonical_items:
        return ""
    encoded = json.dumps(canonical_items, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _format_active_decisions_now_summary(decisions: Sequence[DreamDecisionRecord], *, max_items: int = 2) -> str:
    parts = [
        _clean_single_line(d.decision_text, max_chars=96)
        for d in decisions
        if d.status == "active" and d.statement_kind == "assert" and not d.external_content_tainted
    ]
    parts = [p for p in parts if p][:max_items]
    return "; ".join(parts)


@dataclass(frozen=True)
class DreamTopicMapConfig:
    """Budget and sizing controls for the Layer-2 Frozen Active Topic Map."""

    enabled: bool = True
    token_budget: int = DEFAULT_DREAM_TOPIC_MAP_TOKEN_BUDGET
    max_topics: int = DEFAULT_DREAM_TOPIC_MAP_MAX_TOPICS


def _activity_selection_key(topic: DreamTopicRecord) -> tuple[str, float, int, int, str]:
    """Select most active/recent topics first; tie-break deterministically."""

    return (
        str(topic.last_active_at_utc or ""),
        float(topic.activation_score or 0.0),
        int(topic.touch_count or 0),
        int(topic.epoch_inserted_seq or 0),
        str(topic.topic_id or ""),
    )


def _select_topics_for_map(
    eligible: Sequence[DreamTopicRecord],
    *,
    max_topics: int,
    token_budget: int,
    pinned_topic_ids: Sequence[str],
    estimator: TokenEstimator,
) -> list[DreamTopicRecord]:
    """Separate selection (most active/recent within budget) from display order (epoch_inserted_seq ASC)."""

    header_lines = [
        "## Active Personal Topics",
        'Use recall_topic_history(topic_id="...") for full timeline, decisions, and changes.',
    ]
    overhead = estimator(wrap_dream_topic_map_block("\n".join(header_lines))) + 8
    remaining = max(0, token_budget - overhead)

    by_id = {t.topic_id: t for t in eligible}
    ranked_by_activity = sorted(eligible, key=_activity_selection_key, reverse=True)

    # Compute the exact budget-capped active/recent set for a fresh bake.
    fresh_chosen: list[DreamTopicRecord] = []
    for topic in ranked_by_activity:
        if len(fresh_chosen) >= max_topics:
            break
        title = _clean_single_line(topic.title, max_chars=80) or topic.slug or topic.topic_id
        line = f"- [{topic.topic_id}] {title}"
        cost = estimator(line) + 1
        if fresh_chosen and cost > remaining:
            continue
        remaining = max(0, remaining - cost)
        fresh_chosen.append(topic)

    if not pinned_topic_ids:
        fresh_chosen.sort(key=lambda t: (int(t.epoch_inserted_seq or 0), str(t.topic_id)))
        return fresh_chosen

    # Mid-epoch reconciliation: preserve still-active pinned topics from the frozen snapshot AND
    # union with the current budget-capped most-active/recent set so newly created or busy topics
    # emit <topic_delta> without causing spurious deltas for already-excluded older topics.
    selected_ids: set[str] = {tid for tid in pinned_topic_ids if tid in by_id}
    for topic in fresh_chosen:
        selected_ids.add(topic.topic_id)
    chosen = [by_id[tid] for tid in selected_ids]
    chosen.sort(key=lambda t: (int(t.epoch_inserted_seq or 0), str(t.topic_id)))
    return chosen


def build_dream_topic_map_snapshot(
    *,
    topics: Sequence[DreamTopicRecord],
    active_decisions_by_topic: Mapping[str, Sequence[DreamDecisionRecord]],
    config: Optional[DreamTopicMapConfig] = None,
    pinned_topic_ids: Sequence[str] = (),
    estimate_tokens_fn: Optional[TokenEstimator] = None,
) -> dict[str, Any]:
    """Build a cache-stable Layer-2 Frozen Active Topic Map document.

    Selects the most active/recent untainted ``status == 'active'`` topics within
    budget, then orders them stably by ``(epoch_inserted_seq ASC, topic_id ASC)``.
    Each entry carries both a compact frozen ``line`` and an informative
    ``delta_line`` containing ``| NOW: <decisions>`` for mid-epoch ``<topic_delta>``.
    """

    cfg = config or DreamTopicMapConfig()
    estimator = estimate_tokens_fn or _default_estimate_tokens
    budget = max(64, int(cfg.token_budget))
    max_topics = max(1, int(cfg.max_topics))

    eligible = [
        t
        for t in topics
        if t.status == "active" and not t.external_content_tainted and not t.merged_into_topic_id
    ]
    if not eligible:
        return {"topics": [], "rendered_text": ""}

    selected = _select_topics_for_map(
        eligible,
        max_topics=max_topics,
        token_budget=budget,
        pinned_topic_ids=pinned_topic_ids,
        estimator=estimator,
    )
    if not selected:
        return {"topics": [], "rendered_text": ""}

    header_lines = [
        "## Active Personal Topics",
        'Use recall_topic_history(topic_id="...") for full timeline, decisions, and changes.',
    ]
    entries: list[dict[str, Any]] = []
    body_lines = list(header_lines)
    for topic in selected:
        title = _clean_single_line(topic.title, max_chars=80) or topic.slug or topic.topic_id
        decs = active_decisions_by_topic.get(topic.topic_id, ())
        dec_sha = compute_active_decisions_sha256(decs)
        now_summary = _format_active_decisions_now_summary(decs)
        line = f"- [{topic.topic_id}] {title}"
        delta_line = f"{line} | NOW: {now_summary}" if now_summary else line
        body_lines.append(line)
        entries.append(
            {
                "topic_id": topic.topic_id,
                "title": title,
                "active_decisions_sha256": dec_sha,
                "line": line,
                "delta_line": delta_line,
            }
        )

    rendered = wrap_dream_topic_map_block("\n".join(body_lines)) if entries else ""
    return {
        "topics": entries,
        "rendered_text": rendered,
    }


def load_dream_topic_map_snapshot(
    *,
    dream_repository: Any,
    team_id: str,
    verified_person: Optional[str],
    config: Optional[DreamTopicMapConfig] = None,
    pinned_topic_ids: Sequence[str] = (),
    estimate_tokens_fn: Optional[TokenEstimator] = None,
) -> dict[str, Any]:
    """Load the verified person's active untainted Dream topics with a single batched decision query."""

    clean_team = str(team_id or "").strip()
    clean_person = str(verified_person or "").strip()
    if dream_repository is None or not clean_team or not clean_person:
        return {"topics": [], "rendered_text": ""}
    cfg = config or DreamTopicMapConfig()
    if not cfg.enabled:
        return {"topics": [], "rendered_text": ""}

    estimator = estimate_tokens_fn or _default_estimate_tokens
    fetch_limit = max(int(cfg.max_topics) * 3, 60)
    try:
        topics = list(
            dream_repository.list_topics(
                team_id=clean_team,
                owner_scope_key=clean_person,
                statuses=("active",),
                include_tainted=False,
                limit=fetch_limit,
                order_by="recent",
                include_topic_ids=pinned_topic_ids,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            or ()
        )
    except TypeError:
        topics = list(
            dream_repository.list_topics(
                team_id=clean_team,
                owner_scope_key=clean_person,
                statuses=("active",),
                include_tainted=False,
                limit=200,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            or ()
        )
    if not topics:
        return {"topics": [], "rendered_text": ""}

    selected = _select_topics_for_map(
        topics,
        max_topics=max(1, int(cfg.max_topics)),
        token_budget=max(64, int(cfg.token_budget)),
        pinned_topic_ids=pinned_topic_ids,
        estimator=estimator,
    )
    if not selected:
        return {"topics": [], "rendered_text": ""}

    selected_ids = [t.topic_id for t in selected]
    batch_loader = getattr(dream_repository, "list_active_decisions_for_topics", None)
    if callable(batch_loader):
        active_decisions_by_topic = dict(
            batch_loader(
                team_id=clean_team,
                owner_scope_key=clean_person,
                topic_ids=selected_ids,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            or {}
        )
    else:
        active_decisions_by_topic = {
            tid: list(
                dream_repository.list_decisions(
                    team_id=clean_team,
                    owner_scope_key=clean_person,
                    topic_id=tid,
                    statuses=("active",),
                    statement_kinds=("assert",),
                    scope_kind=SCOPE_KIND_PERSONAL,
                )
                or ()
            )
            for tid in selected_ids
        }

    return build_dream_topic_map_snapshot(
        topics=selected,
        active_decisions_by_topic=active_decisions_by_topic,
        config=cfg,
        pinned_topic_ids=pinned_topic_ids,
        estimate_tokens_fn=estimator,
    )


def collect_active_conversation_topic_ids(
    *,
    dream_repository: Any,
    team_id: str,
    verified_person: str,
    conversation_id: Optional[str],
    latest_epoch: Optional[Mapping[str, Any]] = None,
    post_epoch_turns: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, ...]:
    """Collect topic IDs already actively visible in the current conversation for suppression."""

    found: set[str] = set()
    if isinstance(latest_epoch, Mapping):
        manifest = latest_epoch.get("rehydration_manifest")
        if isinstance(manifest, Mapping):
            for item in manifest.get("dream_breadcrumbs") or ():
                if isinstance(item, Mapping):
                    tid = str(item.get("topic_id") or "").strip()
                    if tid:
                        found.add(tid)

    if dream_repository is not None and conversation_id:
        post_ep_ids = {
            str(t.get("dream_episode_id") or "").strip()
            for t in post_epoch_turns
            if isinstance(t, Mapping) and str(t.get("dream_episode_id") or "").strip()
        }
        try:
            conv_episodes = dream_repository.list_episodes(
                team_id=team_id,
                owner_scope_key=verified_person,
                conversation_id=str(conversation_id).strip(),
                limit=50,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
        except Exception as exc:
            logger.debug("Ignoring episode lookup while resolving active conversation topics: %s", exc)
            conv_episodes = []
        for ep in conv_episodes:
            if not post_ep_ids or ep.episode_id in post_ep_ids:
                if ep.topic_id:
                    found.add(str(ep.topic_id))
    return tuple(sorted(found))


def _extract_tripwire_choice_tokens(
    decision: DreamDecisionRecord,
    *,
    active_tokens_for_key: set[str] | frozenset[str] = frozenset(),
) -> set[str]:
    """Extract narrow distinctive choice tokens not present in the active decision for the same key."""

    key_tokens = set(tokenize_dream_text(decision.decision_key))
    text_tokens = tokenize_dream_text(decision.decision_text)
    distinctive: set[str] = set()
    for tok in text_tokens:
        if not _is_distinctive_token(tok) or tok in key_tokens or tok in active_tokens_for_key:
            continue
        distinctive.add(tok)
    if not distinctive and not active_tokens_for_key:
        distinctive = {
            tok
            for tok in key_tokens
            if _is_distinctive_token(tok) and (_is_nonspaced_token(tok) or len(tok) >= 4)
        }
    return distinctive


def _format_micro_card(
    topic: DreamTopicRecord,
    active_decisions: Sequence[DreamDecisionRecord],
) -> tuple[str, bool]:
    """Render one compact Layer-4 decision micro-card; omits NOW: when tainted."""

    safe_title = _clean_single_line(topic.title, max_chars=72) or topic.slug or topic.topic_id
    date_label = _short_iso_date(topic.last_active_at_utc)
    any_dec_tainted = any(bool(d.external_content_tainted) for d in active_decisions)
    is_tainted = bool(topic.external_content_tainted) or any_dec_tainted

    if is_tainted:
        line = (
            f"- [{topic.topic_id}] {safe_title} ({date_label}) | "
            "UNVERIFIED EXTERNAL CONTENT (tainted=true; verify via recall_topic_history before acting)"
        )
        return line, True

    now_parts = [
        _clean_single_line(d.decision_text, max_chars=96)
        for d in active_decisions[:3]
        if _clean_single_line(d.decision_text, max_chars=96)
    ]
    if now_parts:
        line = f"- [{topic.topic_id}] {safe_title} ({date_label}) | NOW: {'; '.join(now_parts)}"
    else:
        summary_snippet = _clean_single_line(topic.summary_text, max_chars=110)
        if summary_snippet:
            line = f"- [{topic.topic_id}] {safe_title} ({date_label}) | {summary_snippet}"
        else:
            line = f"- [{topic.topic_id}] {safe_title} ({date_label})"
    return line, False


def _format_tripwire_badge(
    decision: DreamDecisionRecord,
    topic: Optional[DreamTopicRecord],
) -> tuple[str, bool]:
    """Render one narrow deterministic retraction or supersession tripwire badge."""

    topic_id = decision.topic_id
    title = (
        _clean_single_line(topic.title, max_chars=60)
        if topic is not None
        else topic_id
    ) or topic_id
    is_tainted = bool(decision.external_content_tainted) or bool(
        topic is not None and topic.external_content_tainted
    )
    label = "RETRACTED" if decision.status == "retracted" else "SUPERSEDED"
    if is_tainted:
        badge = (
            f"- [{label} · UNVERIFIED EXTERNAL CONTENT] [{topic_id}] {title}: "
            f"prior {label.lower()} decision originates from tainted content; verify via recall_topic_history."
        )
        return badge, True
    safe_text = _clean_single_line(decision.decision_text, max_chars=96)
    date_label = _short_iso_date(decision.valid_until_utc or decision.valid_from_utc)
    verb = "retracted" if decision.status == "retracted" else "superseded"
    reason = _clean_single_line(decision.retraction_reason, max_chars=60) if decision.retraction_reason else ""
    reason_part = f" — {reason}" if reason else ""
    badge = f'- [{label}] [{topic_id}] {title}: "{safe_text}" ({verb} {date_label}{reason_part})'
    return badge, False


@dataclass(frozen=True)
class DreamLayer4Result:
    """Rendered Layer-4 Dream micro-cards + tripwires and taint metadata for rendered items only."""

    text: str
    rendered_topic_ids: tuple[str, ...] = ()
    tripwire_decision_ids: tuple[str, ...] = ()
    taint_sources: tuple[str, ...] = ()


def build_dream_layer4_context(
    *,
    dream_repository: Any,
    dream_ranker: Any,
    team_id: str,
    verified_person: str,
    query_text: str,
    active_topic_ids: Sequence[str] = (),
    max_tokens: int = DEFAULT_DREAM_LAYER4_MAX_TOKENS,
    estimate_tokens_fn: Optional[TokenEstimator] = None,
) -> DreamLayer4Result:
    """Rank Top-3 personal topic micro-cards and narrow retraction/supersession tripwires within ``max_tokens``."""

    clean_team = str(team_id or "").strip()
    clean_person = str(verified_person or "").strip()
    clean_query = str(query_text or "").strip()
    if (
        dream_repository is None
        or dream_ranker is None
        or not clean_team
        or not clean_person
        or not clean_query
    ):
        return DreamLayer4Result(text="")

    query_tokens = set(tokenize_dream_text(clean_query))
    if not query_tokens:
        return DreamLayer4Result(text="")

    estimator = estimate_tokens_fn or _default_estimate_tokens
    budget = max(MIN_DREAM_LAYER4_HEADROOM_TOKENS, int(max_tokens or DEFAULT_DREAM_LAYER4_MAX_TOKENS))

    # 1. Rank candidate personal topics with Active-Topic Suppression Guard, then keep only
    #    distinctive structural matches (up to Top-3) so common filler words never attach cards.
    recall = dream_ranker.rank(
        team_id=clean_team,
        owner_scope_key=clean_person,
        query=clean_query,
        limit=10,
        active_topic_ids=active_topic_ids,
        include_tainted=True,
        statuses=("active", "dormant"),
        scope_kind=SCOPE_KIND_PERSONAL,
    )
    cand_topic_ids = [c.topic.topic_id for c in recall.candidates]
    batch_loader = getattr(dream_repository, "list_active_decisions_for_topics", None)
    if callable(batch_loader) and cand_topic_ids:
        active_decs_map = dict(
            batch_loader(
                team_id=clean_team,
                owner_scope_key=clean_person,
                topic_ids=cand_topic_ids,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            or {}
        )
    else:
        active_decs_map = {}

    ranked_items: list[tuple[str, str, bool]] = []
    topic_cache: dict[str, DreamTopicRecord] = {}
    for cand in recall.candidates:
        if len(ranked_items) >= MAX_DREAM_LAYER4_CARDS:
            break
        topic = cand.topic
        topic_cache[topic.topic_id] = topic
        active_decs = active_decs_map.get(topic.topic_id)
        if active_decs is None:
            active_decs = list(
                dream_repository.list_decisions(
                    team_id=clean_team,
                    owner_scope_key=clean_person,
                    topic_id=topic.topic_id,
                    statuses=("active",),
                    statement_kinds=("assert",),
                    scope_kind=SCOPE_KIND_PERSONAL,
                )
                or ()
            )
            active_decs_map[topic.topic_id] = active_decs
        if not topic_matches_query_distinctively(
            topic,
            query_tokens=query_tokens,
            active_decisions=active_decs,
            matched_cues=getattr(cand, "matched_cues", ()),
        ):
            continue
        line, is_tainted = _format_micro_card(topic, active_decs)
        ranked_items.append((topic.topic_id, line, is_tainted))

    # 2. Narrow deterministic Retraction/Supersession Tripwire Badges read directly from
    #    dream_topic_decisions, excluding words still used by the active decision for the same key.
    closed_decisions = dream_repository.list_retracted_or_superseded_decisions(
        team_id=clean_team,
        owner_scope_key=clean_person,
        limit=30,
        scope_kind=SCOPE_KIND_PERSONAL,
    )
    missing_dec_topic_ids = sorted({d.topic_id for d in closed_decisions if d.topic_id not in active_decs_map})
    if missing_dec_topic_ids:
        if callable(batch_loader):
            active_decs_map.update(
                dict(
                    batch_loader(
                        team_id=clean_team,
                        owner_scope_key=clean_person,
                        topic_ids=missing_dec_topic_ids,
                        scope_kind=SCOPE_KIND_PERSONAL,
                    )
                    or {}
                )
            )
        else:
            for tid in missing_dec_topic_ids:
                active_decs_map[tid] = list(
                    dream_repository.list_decisions(
                        team_id=clean_team,
                        owner_scope_key=clean_person,
                        topic_id=tid,
                        statuses=("active",),
                        statement_kinds=("assert",),
                        scope_kind=SCOPE_KIND_PERSONAL,
                    )
                    or ()
                )

    active_tokens_by_topic_key: dict[tuple[str, str], set[str]] = {}
    for tid, decs in active_decs_map.items():
        for adec in decs:
            if adec.status == "active" and adec.statement_kind == "assert":
                active_tokens_by_topic_key.setdefault((tid, adec.decision_key), set()).update(
                    tokenize_dream_text(adec.decision_text)
                )

    tripwire_items: list[tuple[str, str, str, bool]] = []
    seen_tripwire_keys: set[tuple[str, str]] = set()
    for dec in closed_decisions:
        if len(tripwire_items) >= MAX_DREAM_TRIPWIRE_BADGES:
            break
        active_key_tokens = active_tokens_by_topic_key.get((dec.topic_id, dec.decision_key), set())
        choice_tokens = _extract_tripwire_choice_tokens(dec, active_tokens_for_key=active_key_tokens)
        if not choice_tokens or not (choice_tokens & query_tokens):
            continue
        topic = topic_cache.get(dec.topic_id)
        if topic is None:
            topic = dream_repository.get_topic(
                team_id=clean_team,
                owner_scope_key=clean_person,
                topic_id=dec.topic_id,
                resolve_redirect=True,
                scope_kind=SCOPE_KIND_PERSONAL,
            )
            if topic is not None:
                topic_cache[dec.topic_id] = topic
        # Apply the same strict tainted-topic gate to tripwires originating from tainted topics/decisions
        # so one shared word (e.g. 'email' or 'customer') never attaches a tainted badge to unrelated turns.
        dec_or_topic_tainted = bool(dec.external_content_tainted) or bool(
            topic is not None and topic.external_content_tainted
        )
        if dec_or_topic_tainted:
            if topic is None:
                continue
            strong_topic_match = topic_matches_query_distinctively(
                topic,
                query_tokens=query_tokens,
                active_decisions=active_decs_map.get(dec.topic_id, ()),
                strict_tainted=True,
            )
            if not strong_topic_match:
                continue
        dedupe_k = (dec.topic_id, dec.decision_key)
        if dedupe_k in seen_tripwire_keys:
            continue
        seen_tripwire_keys.add(dedupe_k)
        badge_line, is_tainted = _format_tripwire_badge(dec, topic)
        tripwire_items.append((dec.decision_id, dec.topic_id, badge_line, is_tainted))

    if not ranked_items and not tripwire_items:
        return DreamLayer4Result(text="")

    # 3. Assemble within max_tokens, prioritizing tripwires first, then Top-3 cards,
    #    tracking taint strictly for items that actually fit in the rendered block.
    header = "Recalled Personal Topics (read-only; use recall_topic_history for full timeline):"
    wrapper_overhead = estimator(wrap_dream_recall_cards_block(header)) + 6
    remaining = max(0, budget - wrapper_overhead)

    body_lines: list[str] = [header]
    rendered_topic_ids: list[str] = []
    rendered_tripwire_ids: list[str] = []
    rendered_taint_sources: set[str] = set()

    for dec_id, tid, line, is_tainted in tripwire_items:
        cost = estimator(line) + 1
        if cost > remaining:
            continue
        remaining -= cost
        body_lines.append(line)
        rendered_tripwire_ids.append(dec_id)
        if tid not in rendered_topic_ids:
            rendered_topic_ids.append(tid)
        if is_tainted:
            rendered_taint_sources.add(f"dream_topic:{tid}")

    for tid, line, is_tainted in ranked_items:
        cost = estimator(line) + 1
        if cost > remaining:
            continue
        remaining -= cost
        body_lines.append(line)
        if tid not in rendered_topic_ids:
            rendered_topic_ids.append(tid)
        if is_tainted:
            rendered_taint_sources.add(f"dream_topic:{tid}")

    if len(body_lines) <= 1:
        return DreamLayer4Result(text="")

    return DreamLayer4Result(
        text=wrap_dream_recall_cards_block("\n".join(body_lines)),
        rendered_topic_ids=tuple(rendered_topic_ids),
        tripwire_decision_ids=tuple(rendered_tripwire_ids),
        taint_sources=tuple(sorted(rendered_taint_sources)),
    )


__all__ = [
    "DEFAULT_DREAM_LAYER4_MAX_TOKENS",
    "DEFAULT_DREAM_TOPIC_MAP_MAX_TOPICS",
    "DEFAULT_DREAM_TOPIC_MAP_TOKEN_BUDGET",
    "DreamLayer4Result",
    "DreamTopicMapConfig",
    "MAX_DREAM_LAYER4_CARDS",
    "MAX_DREAM_TRIPWIRE_BADGES",
    "MIN_DREAM_LAYER4_HEADROOM_TOKENS",
    "build_dream_layer4_context",
    "build_dream_topic_map_snapshot",
    "collect_active_conversation_topic_ids",
    "compute_active_decisions_sha256",
    "load_dream_topic_map_snapshot",
    "topic_matches_query_distinctively",
    "wrap_dream_recall_cards_block",
    "wrap_dream_topic_map_block",
]

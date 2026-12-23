"""Compact Layer-4 Active Working Brief builder and persistence manager.

Maintains a compact (~300-600 token) topic-scoped working state brief per
``(lineage_key, owner_agent_id)`` combining:
- Topic-keyed state from the latest context epoch and uncompacted post-epoch turns
  (rendered strictly inside a content fence, preserving the separation between
  store/LLM-verified evidence and unconfirmed heuristic statements rendered as
  ``stated in turn N``).
- Last-Write-Wins consolidated active ``<context_delta>`` overrides from ONLY the
  current epoch's live reconciled deltas (never stored in ``task_working_briefs``
  so deleted memories can never linger or reappear in later prompts).

Design invariants:
- Emitted only in trailing uncached Layer 4 (never mutating cached Layers 1-3).
- Omitted on simple single-turn threads with no persisted topic state, no prior
  turns, single topic, and no active Layer-2 deltas.
- Runtime override lines are kept strictly separate from conversation-derived
  working notes, and all conversation-derived text is fenced with
  ``render_fenced_message_content``.
- Owner- and conversation-bound: persisted briefs are never reused across people,
  teams, or conversations, and memory/override text is never stored in SQL rows.
- Ephemeral task state only: survives waits, pauses, and restarts, is cleaned up
  on finalization, archival, and orphan sweeps, and never auto-promotes into
  ``coremem`` or ``usermem``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import logging
import re
from typing import Any, Optional

from custom_agents.context_engine.layer2_snapshot import (
    consolidate_active_deltas,
    neutralize_context_delta_tags,
)
from custom_agents.context_engine.topic_state import (
    DEFAULT_TOPIC_KEY,
    StructuredTopicCheckpoint,
    TopicState,
    coerce_topic_checkpoint,
    extract_evidence_claims,
    merge_topic_states_heuristic,
)
from custom_agents.saved_output_retention import SavedOutputRetention
from custom_agents.token_estimation import estimate_tokens
from custom_agents.verified_sender import render_fenced_message_content

_LOGGER = logging.getLogger(__name__)

DEFAULT_WORKING_BRIEF_MAX_TOKENS = 600
_MAX_BULLETS_PER_GROUP = 5
_MAX_LINE_CHARS = 180
_KEY_ASSIGN_VALUE_RE = re.compile(
    r"\b([a-z][a-z0-9_.-]{1,48})\s*(?:=|:|\bto\b)\s*([A-Za-z0-9$./:@_-]+)",
    re.IGNORECASE,
)
_SENTENCE_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+|;")


@dataclass(frozen=True)
class WorkingBriefResult:
    """Rendered and persisted Layer-4 working brief outcome for one turn."""

    emitted: bool = False
    persisted: bool = False
    reused_persisted: bool = False
    active_topic: str = DEFAULT_TOPIC_KEY
    markdown: str = ""
    brief_json: dict[str, Any] = field(default_factory=dict)
    estimated_tokens: int = 0
    consolidated_delta_count: int = 0


def _norm_opt_str(value: Any) -> Optional[str]:
    cleaned = str(value or "").strip()
    return cleaned or None


def _truncate_line(text: Any, limit: int = _MAX_LINE_CHARS) -> str:
    cleaned = " ".join(neutralize_context_delta_tags(str(text or "")).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _select_active_topic(
    checkpoint: StructuredTopicCheckpoint,
    *,
    current_request_text: str,
) -> str:
    if not checkpoint.topics:
        return DEFAULT_TOPIC_KEY
    lowered_req = str(current_request_text or "").lower()
    if lowered_req:
        matched: list[str] = []
        for topic_key in sorted(checkpoint.topics.keys(), key=len, reverse=True):
            if topic_key == DEFAULT_TOPIC_KEY:
                continue
            if re.search(rf"(?<![a-z0-9_-]){re.escape(topic_key)}(?![a-z0-9_-])", lowered_req):
                matched.append(topic_key)
        if len(matched) == 1:
            return matched[0]
    if checkpoint.active_topic in checkpoint.topics:
        return checkpoint.active_topic
    return next(iter(checkpoint.topics.keys()))


def _format_consolidated_delta_line(item: Mapping[str, Any]) -> str:
    kind = str(item.get("kind") or "")
    if kind == "fact":
        bank = str(item.get("bank") or "memory")
        memory_id = item.get("memory_id")
        line = _truncate_line(item.get("line") or "")
        return f"- [{bank} #{memory_id}] {line}" if line else ""
    if kind == "section":
        section = str(item.get("section") or "context")
        added_lines = item.get("added_lines")
        if isinstance(added_lines, list) and added_lines:
            joined = "; ".join(_truncate_line(entry, 90) for entry in added_lines[:3])
            return f"- [{section}] {joined}"
        text = _truncate_line(item.get("text") or "")
        return f"- [{section}] {text}" if text else ""
    return ""


def _latest_decision_values_by_key(topic: TopicState) -> dict[str, tuple[str, str]]:
    """Return ``key -> (normalized_lower_value, display_value)`` for latest topic decisions."""
    latest: dict[str, tuple[str, str]] = {}
    for dec in topic.decisions:
        key = str(dec.key or "").strip().lower()
        if not key:
            continue
        raw_val = str(dec.value or "").strip()
        if "=" in raw_val:
            raw_val = raw_val.split("=", 1)[1].strip()
        if raw_val:
            latest[key] = (raw_val.lower(), raw_val)
    return latest


def _assigns_superseded_decision(text: str, latest_by_key: Mapping[str, tuple[str, str]]) -> bool:
    if not text or not latest_by_key:
        return False
    for match in _KEY_ASSIGN_VALUE_RE.finditer(text):
        key = match.group(1).strip().lower()
        assigned_val = match.group(2).strip().rstrip(".,;!?)").lower()
        current = latest_by_key.get(key)
        if current is not None and assigned_val and assigned_val != current[0]:
            return True
    return False


_ASSIGNMENT_FILLER_RE = re.compile(
    r"\b(?:set|use|keep|configure|change|update|make|with|to|and|the|a|an|for|on|in|please|also|then)\b",
    re.IGNORECASE,
)


def _rewrite_superseded_clause(clause: str, latest_by_key: Mapping[str, tuple[str, str]]) -> str:
    """Drop standalone superseded assignments; rewrite mixed-rule sentences to preserve standing rules."""
    if not _assigns_superseded_decision(clause, latest_by_key):
        return clause

    # Check whether the sentence carries meaningful standing content beyond the assignment(s).
    stripped = _KEY_ASSIGN_VALUE_RE.sub(" ", clause)
    stripped = _ASSIGNMENT_FILLER_RE.sub(" ", stripped)
    remaining_words = re.findall(r"[A-Za-z0-9_]{2,}", stripped)
    if len(remaining_words) < 2:
        return ""

    def _replace_match(match: re.Match[str]) -> str:
        orig_key = match.group(1).strip()
        key = orig_key.lower()
        raw_assigned = match.group(2).strip()
        trailing_punct = ""
        cleaned_assigned = raw_assigned
        while cleaned_assigned and cleaned_assigned[-1] in ".,;!?)":
            trailing_punct = cleaned_assigned[-1] + trailing_punct
            cleaned_assigned = cleaned_assigned[:-1]
        current = latest_by_key.get(key)
        if current is not None and cleaned_assigned and cleaned_assigned.lower() != current[0]:
            return f"{orig_key} (now {current[1]}){trailing_punct}"
        return match.group(0)

    return _KEY_ASSIGN_VALUE_RE.sub(_replace_match, clause).strip()


def _strip_superseded_clauses(text: str, latest_by_key: Mapping[str, tuple[str, str]]) -> str:
    """Drop standalone superseded parameter clauses and annotate mixed-rule sentences."""
    if not text or not latest_by_key:
        return text
    clauses = [part.strip() for part in _SENTENCE_CLAUSE_SPLIT_RE.split(text) if part.strip()]
    if not clauses:
        return ""
    kept = [
        rewritten
        for clause in clauses
        if (rewritten := _rewrite_superseded_clause(clause, latest_by_key))
    ]
    return " ".join(kept).strip()


def _build_fenced_topic_notes(
    *,
    checkpoint: StructuredTopicCheckpoint,
    active_topic: str,
    sibling_topics: Sequence[str],
    prefix_lines: Sequence[str],
    budget: int,
    estimate_tokens_fn: Callable[[str], int],
) -> list[str]:
    """Render conversation-derived topic notes (including topic names) strictly inside a content fence."""

    topic = checkpoint.topics.get(active_topic)
    if topic is None:
        return []

    note_lines: list[str] = [f"Topic: {active_topic}"]
    if sibling_topics:
        note_lines.append(f"Other active topics: {', '.join(sibling_topics[:6])}")
    seen_notes: set[str] = set()
    latest_by_key = _latest_decision_values_by_key(topic)
    header_line_count = len(note_lines)

    def _assemble_with(candidate_notes: Sequence[str]) -> str:
        body = "\n".join(candidate_notes)
        fenced = render_fenced_message_content(
            body,
            label="WORKING NOTES FROM EARLIER TURNS",
            empty_placeholder="",
        )
        return "\n".join([*prefix_lines, fenced])

    def _try_add_lines(candidate_lines: Sequence[str]) -> bool:
        if not candidate_lines:
            return False
        trial_notes = [*note_lines, *candidate_lines]
        if estimate_tokens_fn(_assemble_with(trial_notes)) <= budget:
            note_lines.extend(candidate_lines)
            return True
        return False

    def _append_group(
        heading: str,
        items: Sequence[str],
        *,
        limit: int = _MAX_BULLETS_PER_GROUP,
        filter_superseded: bool = False,
    ) -> None:
        cleaned_items: list[str] = []
        for item in items:
            candidate = _strip_superseded_clauses(str(item or ""), latest_by_key) if filter_superseded else str(item or "")
            truncated = _truncate_line(candidate)
            if not truncated:
                continue
            dedup_key = truncated.lower()
            if dedup_key in seen_notes:
                continue
            cleaned_items.append(truncated)
            if len(cleaned_items) >= limit:
                break
        if not cleaned_items:
            return
        first_bullet = f"- {cleaned_items[0]}"
        if not _try_add_lines([heading, first_bullet]):
            return
        seen_notes.add(cleaned_items[0].lower())
        for text_item in cleaned_items[1:]:
            if not _try_add_lines([f"- {text_item}"]):
                break
            seen_notes.add(text_item.lower())

    verified, unverified = extract_evidence_claims(checkpoint, topic_key=active_topic)
    _append_group("Verified decisions & outputs:", verified)
    _append_group("Cancelled / superseded:", topic.cancelled_items)
    _append_group("Active assumptions:", topic.active_assumptions)
    if topic.next_step_intent:
        next_step = _truncate_line(topic.next_step_intent)
        if next_step and next_step.lower() not in seen_notes:
            if _try_add_lines([f"Next step: {next_step}"]):
                seen_notes.add(next_step.lower())
    if topic.current_state:
        curr_state = _truncate_line(topic.current_state)
        if curr_state and curr_state.lower() not in seen_notes:
            if _try_add_lines([f"Current state: {curr_state}"]):
                seen_notes.add(curr_state.lower())
    _append_group("Stated in earlier turns (unconfirmed):", unverified)
    _append_group("Constraints:", topic.constraints, limit=3, filter_superseded=True)
    _append_group("Goals:", topic.goals, limit=3, filter_superseded=True)
    _append_group("Pending asks:", topic.pending_user_asks, limit=3, filter_superseded=True)
    _append_group("Open questions:", topic.open_questions, limit=3)

    if len(note_lines) <= header_line_count:
        return []
    fenced = render_fenced_message_content(
        "\n".join(note_lines),
        label="WORKING NOTES FROM EARLIER TURNS",
        empty_placeholder="",
    )
    if estimate_tokens_fn("\n".join([*prefix_lines, fenced])) > budget:
        return []
    return [fenced]


def render_working_brief_markdown(
    *,
    checkpoint: StructuredTopicCheckpoint,
    active_topic: str,
    consolidated_deltas: Sequence[Mapping[str, Any]] = (),
    delta_rev: int = 0,
    max_tokens: int = DEFAULT_WORKING_BRIEF_MAX_TOKENS,
    estimate_tokens_fn: Callable[[str], int] = estimate_tokens,
) -> tuple[str, int]:
    """Render a compact, token-bounded Layer-4 working brief for ``active_topic``.

    Runtime-generated active context overrides appear in their own top section;
    all conversation-derived topic names and working notes are enclosed in a content fence.
    """

    budget = max(80, int(max_tokens or DEFAULT_WORKING_BRIEF_MAX_TOKENS))
    sibling_topics = [
        key for key in checkpoint.topics.keys() if key != active_topic and key != DEFAULT_TOPIC_KEY
    ]

    lines: list[str] = ["[Active Working Brief]"]

    def _try_append(candidate_lines: Sequence[str]) -> bool:
        if not candidate_lines:
            return False
        trial = "\n".join([*lines, *candidate_lines])
        if estimate_tokens_fn(trial) <= budget:
            lines.extend(candidate_lines)
            return True
        return False

    # 1. Runtime-generated consolidated active <context_delta> overrides from the current epoch only.
    if consolidated_deltas:
        delta_lines = [
            formatted
            for item in consolidated_deltas[:8]
            if (formatted := _format_consolidated_delta_line(item))
        ]
        if delta_lines:
            heading = f"Active context overrides (rev {max(0, int(delta_rev))}):"
            if _try_append([heading, delta_lines[0]]):
                for bullet in delta_lines[1:]:
                    if not _try_append([bullet]):
                        break

    # 2. Conversation-derived topic names and working notes strictly fenced as untrusted earlier-turn notes.
    fenced_notes = _build_fenced_topic_notes(
        checkpoint=checkpoint,
        active_topic=active_topic,
        sibling_topics=sibling_topics,
        prefix_lines=lines,
        budget=budget,
        estimate_tokens_fn=estimate_tokens_fn,
    )
    lines.extend(fenced_notes)

    if len(lines) == 1:
        return "", 0
    rendered = "\n".join(lines)
    return rendered, estimate_tokens_fn(rendered)


def _load_owned_persisted_brief_row(
    *,
    store: Any,
    lineage_key: str,
    owner_agent_id: str,
    conversation_id: Optional[str],
    team_id: Optional[str],
    owner_canonical_user_id: Optional[str],
    logger: logging.Logger,
) -> Optional[dict[str, Any]]:
    getter = getattr(store, "get_working_brief", None)
    if not callable(getter) or not lineage_key or not owner_agent_id:
        return None
    try:
        row = getter(lineage_key=lineage_key, owner_agent_id=owner_agent_id)
    except Exception as exc:
        logger.warning(
            "Failed to load persisted working brief. event=working_brief_load_failed "
            "lineage_key=%s owner_agent_id=%s error=%s",
            lineage_key,
            owner_agent_id,
            exc,
        )
        return None
    if not isinstance(row, Mapping):
        return None
    if _norm_opt_str(row.get("owner_canonical_user_id")) != _norm_opt_str(owner_canonical_user_id):
        logger.warning(
            "Ignoring persisted working brief due to owner mismatch. "
            "event=working_brief_owner_mismatch lineage_key=%s owner_agent_id=%s",
            lineage_key,
            owner_agent_id,
        )
        return None
    if _norm_opt_str(conversation_id) and _norm_opt_str(row.get("conversation_id")) != _norm_opt_str(conversation_id):
        return None
    if _norm_opt_str(team_id) and _norm_opt_str(row.get("team_id")) not in (None, _norm_opt_str(team_id)):
        return None
    return dict(row)


def _resolve_topic_checkpoint_from_inputs(
    *,
    latest_epoch: Optional[Mapping[str, Any]],
    persisted_row: Optional[Mapping[str, Any]],
    post_epoch_turns: Sequence[Mapping[str, Any]],
    context_epoch_id: Optional[str] = None,
    saved_outputs: Optional[SavedOutputRetention] = None,
) -> tuple[StructuredTopicCheckpoint, Optional[Mapping[str, Any]], Optional[Mapping[str, Any]]]:
    """Shared topic-checkpoint builder used by WorkingBriefManager and the pre-turn ambiguity router."""

    raw_epoch_topics = (
        latest_epoch.get("topic_states")
        if isinstance(latest_epoch, Mapping) and isinstance(latest_epoch.get("topic_states"), Mapping)
        else None
    )
    epoch_topic_seed = (
        raw_epoch_topics
        if isinstance(raw_epoch_topics, Mapping) and bool(raw_epoch_topics.get("topics"))
        else None
    )
    persisted_seed = None
    if persisted_row is not None:
        same_epoch = (
            not context_epoch_id
            or _norm_opt_str(persisted_row.get("context_epoch_id")) == _norm_opt_str(context_epoch_id)
        )
        brief_payload = persisted_row.get("brief_json")
        if same_epoch and isinstance(brief_payload, Mapping) and isinstance(brief_payload.get("checkpoint"), Mapping):
            persisted_seed = brief_payload.get("checkpoint")

    seed_checkpoint = coerce_topic_checkpoint(epoch_topic_seed or persisted_seed)
    if post_epoch_turns:
        checkpoint, _trimmed = merge_topic_states_heuristic(
            seed_checkpoint,
            post_epoch_turns,
            saved_outputs=saved_outputs,
        )
    else:
        checkpoint = seed_checkpoint
    return checkpoint, epoch_topic_seed, persisted_seed


_TERMINAL_TURN_STATUSES = frozenset({"completed", "failed", "cancelled"})


def resolve_conversation_topic_checkpoint(
    *,
    store: Any,
    conversation_id: Optional[str],
    owner_agent_id: str,
    owner_canonical_user_id: Optional[str],
    team_id: Optional[str],
    lineage_key: Optional[str] = None,
    exclude_task_id: Optional[str] = None,
    saved_outputs: Optional[SavedOutputRetention] = None,
    logger: Optional[logging.Logger] = None,
) -> StructuredTopicCheckpoint:
    """Read-only topic checkpoint from durable conversation epoch + post-epoch terminal turns.

    Enforces thread owner and team checks fail-closed so callers running before
    ``WorkingBriefManager.build_and_persist`` observe the exact same active and
    dormant topic state as Layer-4 working-brief assembly.
    """

    log = logger or _LOGGER
    clean_cid = _norm_opt_str(conversation_id)
    if store is None or not clean_cid:
        return coerce_topic_checkpoint(None)

    # Verify thread ownership and team fail-closed before reading epochs or turns.
    get_thread = getattr(store, "get_thread", None)
    if callable(get_thread):
        try:
            thread_row = get_thread(clean_cid)
        except Exception as exc:
            log.warning(
                "Failed to load thread for topic checkpoint; failing closed. "
                "event=topic_checkpoint_thread_load_failed conversation_id=%s error=%s",
                clean_cid,
                exc,
            )
            return coerce_topic_checkpoint(None)
        if not isinstance(thread_row, Mapping):
            return coerce_topic_checkpoint(None)
        if _norm_opt_str(owner_canonical_user_id) and (
            _norm_opt_str(thread_row.get("owner_canonical_user_id")) != _norm_opt_str(owner_canonical_user_id)
        ):
            return coerce_topic_checkpoint(None)
        if _norm_opt_str(team_id) and (
            _norm_opt_str(thread_row.get("team_id")) not in (None, _norm_opt_str(team_id))
        ):
            return coerce_topic_checkpoint(None)

    latest_epoch: Optional[Mapping[str, Any]] = None
    get_epoch = getattr(store, "get_latest_context_epoch", None)
    if callable(get_epoch):
        try:
            raw_epoch = get_epoch(clean_cid)
            if isinstance(raw_epoch, Mapping):
                latest_epoch = raw_epoch
        except Exception as exc:
            log.debug("Failed to load latest context epoch for topic checkpoint: %s", exc)

    through_turn = int((latest_epoch or {}).get("through_turn_index") or 0)
    post_epoch_turns: list[Mapping[str, Any]] = []
    get_recent = getattr(store, "get_recent_turns", None)
    if callable(get_recent):
        try:
            raw_turns = get_recent(
                clean_cid,
                limit=64,
                include_pending_delivery=True,
                include_memory_review_turns=False,
                after_turn_index=through_turn if through_turn > 0 else None,
            )
        except TypeError:
            try:
                raw_turns = get_recent(clean_cid, limit=64)
            except Exception:
                raw_turns = []
        except Exception as exc:
            log.debug("Failed to load post-epoch turns for topic checkpoint: %s", exc)
            raw_turns = []
        for turn in raw_turns or ():
            if not isinstance(turn, Mapping):
                continue
            if exclude_task_id and turn.get("task_id") == exclude_task_id:
                continue
            if int(turn.get("turn_index") or 0) <= through_turn:
                continue
            status = str(turn.get("task_status") or "").strip().lower()
            if status in _TERMINAL_TURN_STATUSES:
                post_epoch_turns.append(turn)

    persisted_row = (
        _load_owned_persisted_brief_row(
            store=store,
            lineage_key=lineage_key,
            owner_agent_id=owner_agent_id,
            conversation_id=clean_cid,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
            logger=log,
        )
        if lineage_key
        else None
    )
    epoch_id = _norm_opt_str((latest_epoch or {}).get("context_epoch_id"))
    checkpoint, _, _ = _resolve_topic_checkpoint_from_inputs(
        latest_epoch=latest_epoch,
        persisted_row=persisted_row,
        post_epoch_turns=post_epoch_turns,
        context_epoch_id=epoch_id,
        saved_outputs=saved_outputs,
    )
    return checkpoint


class WorkingBriefManager:
    """Build, gate, and persist compact Layer-4 Active Working Briefs."""

    def __init__(
        self,
        *,
        max_tokens: int = DEFAULT_WORKING_BRIEF_MAX_TOKENS,
        estimate_tokens_fn: Callable[[str], int] | None = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.max_tokens = max(80, int(max_tokens or DEFAULT_WORKING_BRIEF_MAX_TOKENS))
        self.estimate_tokens = estimate_tokens_fn or estimate_tokens
        self.logger = logger or _LOGGER

    def _load_owned_persisted_brief(
        self,
        *,
        store: Any,
        lineage_key: str,
        owner_agent_id: str,
        conversation_id: Optional[str],
        team_id: Optional[str],
        owner_canonical_user_id: Optional[str],
    ) -> Optional[dict[str, Any]]:
        return _load_owned_persisted_brief_row(
            store=store,
            lineage_key=lineage_key,
            owner_agent_id=owner_agent_id,
            conversation_id=conversation_id,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
            logger=self.logger,
        )

    def _delete_stale_persisted_brief(
        self,
        *,
        store: Any,
        lineage_key: str,
        owner_agent_id: str,
    ) -> None:
        deleter = getattr(store, "delete_working_brief", None)
        if not callable(deleter) or not lineage_key or not owner_agent_id:
            return
        try:
            deleter(lineage_key=lineage_key, owner_agent_id=owner_agent_id)
        except Exception as exc:
            self.logger.warning(
                "Failed to delete empty persisted working brief. event=working_brief_delete_failed "
                "lineage_key=%s owner_agent_id=%s error=%s",
                lineage_key,
                owner_agent_id,
                exc,
            )

    def build_and_persist(
        self,
        *,
        store: Any,
        lineage_key: str,
        owner_agent_id: str,
        task_id: str,
        root_task_id: str,
        conversation_id: Optional[str],
        team_id: Optional[str],
        owner_canonical_user_id: Optional[str],
        latest_epoch: Optional[Mapping[str, Any]],
        post_epoch_turns: Sequence[Mapping[str, Any]],
        current_request_text: str = "",
        reconciled_deltas: Sequence[Mapping[str, Any]] = (),
        context_epoch_id: Optional[str] = None,
        base_snapshot_sha256: Optional[str] = None,
        delta_rev: int = 0,
        saved_outputs: Optional[SavedOutputRetention] = None,
        max_tokens: Optional[int] = None,
    ) -> WorkingBriefResult:
        """Build a bounded Layer-4 brief when gated on, persisting topic state only (never memory overrides)."""

        effective_max_tokens = max(80, int(max_tokens or self.max_tokens))
        persisted_row = self._load_owned_persisted_brief(
            store=store,
            lineage_key=lineage_key,
            owner_agent_id=owner_agent_id,
            conversation_id=conversation_id,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
        )

        checkpoint, epoch_topic_seed, persisted_seed = _resolve_topic_checkpoint_from_inputs(
            latest_epoch=latest_epoch,
            persisted_row=persisted_row,
            post_epoch_turns=post_epoch_turns,
            context_epoch_id=context_epoch_id,
            saved_outputs=saved_outputs,
        )

        consolidated_deltas = consolidate_active_deltas(reconciled_deltas)
        epoch_has_compacted_context = bool(
            isinstance(latest_epoch, Mapping)
            and (
                int(latest_epoch.get("through_turn_index") or 0) > 0
                or bool(str(latest_epoch.get("summary_markdown") or "").strip())
                or bool(epoch_topic_seed)
            )
        )

        should_emit = bool(
            persisted_seed is not None
            or len(post_epoch_turns) >= 1
            or epoch_has_compacted_context
            or len(checkpoint.topics) >= 2
            or bool(consolidated_deltas)
        )
        if not should_emit:
            if persisted_row is not None:
                self._delete_stale_persisted_brief(
                    store=store,
                    lineage_key=lineage_key,
                    owner_agent_id=owner_agent_id,
                )
            return WorkingBriefResult(emitted=False)

        active_topic = _select_active_topic(checkpoint, current_request_text=current_request_text)
        # Render the live prompt markdown (with current-epoch live deltas) AND the persisted topic-only
        # markdown (strictly without memory/override text so deleted memories can never persist in SQL).
        markdown, est_tokens = render_working_brief_markdown(
            checkpoint=checkpoint,
            active_topic=active_topic,
            consolidated_deltas=consolidated_deltas,
            delta_rev=delta_rev,
            max_tokens=effective_max_tokens,
            estimate_tokens_fn=self.estimate_tokens,
        )
        if not markdown:
            if persisted_row is not None:
                self._delete_stale_persisted_brief(
                    store=store,
                    lineage_key=lineage_key,
                    owner_agent_id=owner_agent_id,
                )
            return WorkingBriefResult(emitted=False)

        topic_only_markdown, topic_only_tokens = render_working_brief_markdown(
            checkpoint=checkpoint,
            active_topic=active_topic,
            consolidated_deltas=(),
            delta_rev=0,
            max_tokens=effective_max_tokens,
            estimate_tokens_fn=self.estimate_tokens,
        )
        persisted_brief_json = {
            "schema_version": 1,
            "active_topic": active_topic,
            "checkpoint": checkpoint.model_dump(mode="json"),
        }

        persisted = False
        upserter = getattr(store, "upsert_working_brief", None)
        if callable(upserter) and lineage_key and owner_agent_id and topic_only_markdown:
            try:
                upserter(
                    lineage_key=lineage_key,
                    owner_agent_id=owner_agent_id,
                    task_id=task_id or lineage_key,
                    root_task_id=root_task_id or lineage_key,
                    conversation_id=conversation_id,
                    team_id=team_id,
                    owner_canonical_user_id=_norm_opt_str(owner_canonical_user_id),
                    context_epoch_id=_norm_opt_str(context_epoch_id),
                    base_snapshot_sha256=_norm_opt_str(base_snapshot_sha256),
                    active_topic=active_topic,
                    brief_json=persisted_brief_json,
                    brief_markdown=topic_only_markdown,
                    delta_rev=max(0, int(delta_rev)),
                    estimated_tokens=topic_only_tokens,
                )
                persisted = True
            except Exception as exc:
                self.logger.warning(
                    "Failed to persist working brief; continuing with in-memory brief. "
                    "event=working_brief_persist_failed lineage_key=%s owner_agent_id=%s error=%s",
                    lineage_key,
                    owner_agent_id,
                    exc,
                )
        elif not topic_only_markdown and persisted_row is not None:
            self._delete_stale_persisted_brief(
                store=store,
                lineage_key=lineage_key,
                owner_agent_id=owner_agent_id,
            )

        return WorkingBriefResult(
            emitted=True,
            persisted=persisted,
            reused_persisted=persisted_seed is not None,
            active_topic=active_topic,
            markdown=markdown,
            brief_json=persisted_brief_json,
            estimated_tokens=est_tokens,
            consolidated_delta_count=len(consolidated_deltas),
        )


__all__ = [
    "DEFAULT_WORKING_BRIEF_MAX_TOKENS",
    "WorkingBriefManager",
    "WorkingBriefResult",
    "render_working_brief_markdown",
    "resolve_conversation_topic_checkpoint",
]

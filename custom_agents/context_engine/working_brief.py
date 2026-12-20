"""Compact Layer-4 Active Working Brief builder and persistence manager.

Maintains a compact (~300-600 token) topic-scoped working state brief per
``(lineage_key, owner_agent_id)`` combining:
- Topic-keyed state from the latest context epoch and uncompacted post-epoch turns
  (preserving the strict separation between store/LLM-verified evidence and
  unconfirmed heuristic statements rendered as ``stated in turn N``).
- Last-Write-Wins consolidated active ``<context_delta>`` overrides from ONLY the
  current epoch when the turn holds a verified frozen Layer-2 snapshot.

Design invariants:
- Emitted only in trailing uncached Layer 4 (never mutating cached Layers 1-3).
- Omitted on simple single-turn threads with no persisted brief, no prior turns,
  single topic, and no active Layer-2 deltas.
- Owner- and conversation-bound: persisted briefs are never reused across people,
  teams, or conversations, and stale pre-rebake overrides are never carried forward.
- Ephemeral task state only: survives waits, pauses, and restarts, is cleaned up
  when tasks complete or expire, and never auto-promotes into ``coremem`` or ``usermem``.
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
    coerce_topic_checkpoint,
    extract_evidence_claims,
    merge_topic_states_heuristic,
)
from custom_agents.saved_output_retention import SavedOutputRetention
from custom_agents.token_estimation import estimate_tokens

_LOGGER = logging.getLogger(__name__)

DEFAULT_WORKING_BRIEF_MAX_TOKENS = 600
_MAX_BULLETS_PER_GROUP = 5
_MAX_LINE_CHARS = 180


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


def render_working_brief_markdown(
    *,
    checkpoint: StructuredTopicCheckpoint,
    active_topic: str,
    consolidated_deltas: Sequence[Mapping[str, Any]] = (),
    delta_rev: int = 0,
    max_tokens: int = DEFAULT_WORKING_BRIEF_MAX_TOKENS,
    estimate_tokens_fn: Callable[[str], int] = estimate_tokens,
) -> tuple[str, int]:
    """Render a compact, token-bounded Layer-4 working brief for ``active_topic``."""

    budget = max(80, int(max_tokens or DEFAULT_WORKING_BRIEF_MAX_TOKENS))
    topic = checkpoint.topics.get(active_topic)
    sibling_topics = [
        key for key in checkpoint.topics.keys() if key != active_topic and key != DEFAULT_TOPIC_KEY
    ]

    lines: list[str] = [f"[Active Working Brief — Topic: {active_topic}]"]
    if sibling_topics:
        lines.append(f"Other active topics: {', '.join(sibling_topics[:6])}")

    def _try_append(candidate_lines: Sequence[str]) -> bool:
        if not candidate_lines:
            return False
        trial = "\n".join([*lines, *candidate_lines])
        if estimate_tokens_fn(trial) <= budget:
            lines.extend(candidate_lines)
            return True
        return False

    def _append_group(heading: str, items: Sequence[str], *, limit: int = _MAX_BULLETS_PER_GROUP) -> None:
        cleaned_items = [
            f"- {_truncate_line(item)}"
            for item in items[:limit]
            if str(item or "").strip()
        ]
        if not cleaned_items:
            return
        if not _try_append([heading, cleaned_items[0]]):
            return
        for bullet in cleaned_items[1:]:
            if not _try_append([bullet]):
                break

    # 1. Consolidated active <context_delta> overrides from the current epoch only.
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

    if topic is not None:
        verified, unverified = extract_evidence_claims(checkpoint, topic_key=active_topic)
        # 2. Store/LLM-verified decisions and artifacts.
        _append_group("Verified decisions & outputs:", verified)
        # 3. Cancelled items so dropped work is not resurrected.
        _append_group("Cancelled / superseded:", topic.cancelled_items)
        # 4. Active assumptions (already pruned of resolved assumptions).
        _append_group("Active assumptions:", topic.active_assumptions)
        # 5. Next-step intent and current state.
        if topic.next_step_intent:
            _try_append([f"Next step: {_truncate_line(topic.next_step_intent)}"])
        if topic.current_state:
            _try_append([f"Current state: {_truncate_line(topic.current_state)}"])
        # 6. Heuristic prose statements explicitly marked unconfirmed.
        _append_group("Stated in earlier turns (unconfirmed):", unverified)
        # 7. Constraints, goals, pending asks, open questions.
        _append_group("Constraints:", topic.constraints, limit=3)
        _append_group("Goals:", topic.goals, limit=3)
        _append_group("Pending asks:", topic.pending_user_asks, limit=3)
        _append_group("Open questions:", topic.open_questions, limit=3)

    if len(lines) == 1:
        return "", 0
    rendered = "\n".join(lines)
    return rendered, estimate_tokens_fn(rendered)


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
        getter = getattr(store, "get_working_brief", None)
        if not callable(getter) or not lineage_key or not owner_agent_id:
            return None
        try:
            row = getter(lineage_key=lineage_key, owner_agent_id=owner_agent_id)
        except Exception as exc:
            self.logger.warning(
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
            self.logger.warning(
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
    ) -> WorkingBriefResult:
        """Build a bounded Layer-4 brief when gated on, and persist it for wait/restart survival."""

        persisted_row = self._load_owned_persisted_brief(
            store=store,
            lineage_key=lineage_key,
            owner_agent_id=owner_agent_id,
            conversation_id=conversation_id,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
        )

        # Seed topic checkpoint from latest epoch's topic_states_json; fall back to same-epoch
        # persisted brief state so in-flight working state survives waits and restarts.
        epoch_topic_seed = (
            latest_epoch.get("topic_states_json")
            if isinstance(latest_epoch, Mapping) and isinstance(latest_epoch.get("topic_states_json"), Mapping)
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
            persisted_row is not None
            or len(post_epoch_turns) >= 1
            or epoch_has_compacted_context
            or len(checkpoint.topics) >= 2
            or bool(consolidated_deltas)
        )
        if not should_emit:
            return WorkingBriefResult(emitted=False)

        active_topic = _select_active_topic(checkpoint, current_request_text=current_request_text)
        markdown, est_tokens = render_working_brief_markdown(
            checkpoint=checkpoint,
            active_topic=active_topic,
            consolidated_deltas=consolidated_deltas,
            delta_rev=delta_rev,
            max_tokens=self.max_tokens,
            estimate_tokens_fn=self.estimate_tokens,
        )
        if not markdown and persisted_row is not None:
            # Preserve an existing persisted brief across waits/restarts even if no new turns arrived.
            persisted_md = neutralize_context_delta_tags(str(persisted_row.get("brief_markdown") or "").strip())
            if persisted_md:
                markdown = persisted_md
                est_tokens = self.estimate_tokens(markdown)
                active_topic = str(persisted_row.get("active_topic") or active_topic or DEFAULT_TOPIC_KEY)
        if not markdown:
            return WorkingBriefResult(emitted=False)

        brief_json = {
            "schema_version": 1,
            "active_topic": active_topic,
            "checkpoint": checkpoint.model_dump(mode="json"),
            "consolidated_deltas": consolidated_deltas,
            "delta_rev": max(0, int(delta_rev)),
        }

        persisted = False
        upserter = getattr(store, "upsert_working_brief", None)
        if callable(upserter) and lineage_key and owner_agent_id:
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
                    brief_json=brief_json,
                    brief_markdown=markdown,
                    delta_rev=max(0, int(delta_rev)),
                    estimated_tokens=est_tokens,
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

        return WorkingBriefResult(
            emitted=True,
            persisted=persisted,
            reused_persisted=persisted_row is not None,
            active_topic=active_topic,
            markdown=markdown,
            brief_json=brief_json,
            estimated_tokens=est_tokens,
            consolidated_delta_count=len(consolidated_deltas),
        )


__all__ = [
    "DEFAULT_WORKING_BRIEF_MAX_TOKENS",
    "WorkingBriefManager",
    "WorkingBriefResult",
    "render_working_brief_markdown",
]

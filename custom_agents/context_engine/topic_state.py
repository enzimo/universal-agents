"""Pure topic-keyed conversation state models, deterministic topic extraction, and heuristic merging.

Shared across outer-loop active working briefs and conversation compaction so both
use the exact same topic keys, Last-Write-Wins parameter decisions, assumption
resolution, cancellation clearing, and evidence-backed claim classification.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from pydantic import BaseModel, Field

from custom_agents.saved_output_retention import SavedOutputRetention, with_deleted_outputs_marked

MAX_TOPICS_PER_CHECKPOINT = 20
MAX_ITEMS_PER_TOPIC_LIST = 24
MAX_DECISIONS_PER_TOPIC = 32
DEFAULT_TOPIC_KEY = "general"

_EXPLICIT_TOPIC_RE = re.compile(
    r"(?:^|\n)\s*(?:topic|workstream|service|project|component)\s*[:=]\s*([A-Za-z0-9][A-Za-z0-9_.-]{1,60})",
    re.IGNORECASE,
)
_SLUG_RE = re.compile(r"\b([a-z][a-z0-9]*(?:[-_][a-z0-9]+)+)\b")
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
        "non-empty",
        "dry-run",
        "task_id",
        "turn_index",
        "user_req",
        "timer_req",
        "not_applicable",
    }
)
_KEY_VALUE_ASSIGN_RE = re.compile(
    r"\b([a-z][a-z0-9_.-]{2,48})\s*(?:=|:|\bto\b)\s*([A-Za-z0-9$./:@_-]+)",
    re.IGNORECASE,
)
_CHANGED_FROM_TO_RE = re.compile(
    r"\b(?:changed?|updat(?:ed?|ing)|set|switch(?:ed)?|revis(?:ed?|ing)|overrid(?:e|den|ing)|mov(?:ed?|ing))\s+"
    r"([a-z][a-z0-9_.-]{2,48})\s+(?:from\s+([^\s,;]+)\s+)?to\s+([A-Za-z0-9$./:@_-]+)",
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
    "confirmed",
    "superseded",
    "replaced",
    "no longer assume",
    "verified",
    "changed",
    "updated",
    "set to",
)
_COMPLETION_MARKERS = (
    "completed",
    "finished",
    "done with",
    "already done",
    "closed out",
)
_CONSTRAINT_MARKERS = ("must", "should", "need to", "required", "never", "do not", "limit", "cap")
_DECISION_MARKERS = ("decide", "decided", "decision", "chosen", "selected", "agreed", "switched", "set ", "updated ")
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


def extract_topic_key(
    turn: Mapping[str, Any],
    *,
    turn_tags: Sequence[str] = (),
    known_topics: Sequence[str] = (),
) -> str:
    """Deterministically assign a topic/workstream key for a conversation turn."""

    for tag in turn_tags:
        normalized = normalize_topic_key(tag)
        if normalized != DEFAULT_TOPIC_KEY:
            return normalized

    combined = "\n".join(
        str(turn.get(field) or "")
        for field in ("problem_text", "user_request_summary", "final_answer_text", "context_summary_text")
    )
    explicit = _EXPLICIT_TOPIC_RE.search(combined)
    if explicit:
        return normalize_topic_key(explicit.group(1))

    lowered = combined.lower()
    # Prefer matching an already-known topic slug when present in the request text.
    request_lower = str(turn.get("problem_text") or "").lower()
    for known in sorted({t for t in known_topics if t and t != DEFAULT_TOPIC_KEY}, key=len, reverse=True):
        if known in request_lower:
            return known

    for text_part in (str(turn.get("problem_text") or ""), lowered):
        for match in _SLUG_RE.finditer(text_part.lower()):
            candidate = match.group(1)
            if candidate in _STOP_SLUGS or candidate.startswith("task_") or candidate.startswith("conv_"):
                continue
            if len(candidate) >= 4:
                return normalize_topic_key(candidate)

    for known in sorted({t for t in known_topics if t and t != DEFAULT_TOPIC_KEY}, key=len, reverse=True):
        if known in lowered:
            return known
    return DEFAULT_TOPIC_KEY


def _extract_parameter_updates(text: str) -> list[tuple[str, Optional[str], str]]:
    """Extract (key, old_value_or_none, new_value) parameter decisions from turn text."""
    results: list[tuple[str, Optional[str], str]] = []
    seen_keys: set[str] = set()
    for match in _CHANGED_FROM_TO_RE.finditer(text or ""):
        key = match.group(1).strip().lower()
        old_val = match.group(2).strip() if match.group(2) else None
        new_val = match.group(3).strip().rstrip(".,;)")
        if key and new_val and key not in seen_keys:
            seen_keys.add(key)
            results.append((key, old_val, new_val))
    for match in _KEY_VALUE_ASSIGN_RE.finditer(text or ""):
        key = match.group(1).strip().lower()
        if key in {"http", "https", "note", "turn", "status", "user", "assistant", "topic", "service", "project"}:
            continue
        new_val = match.group(2).strip().rstrip(".,;)")
        if key and new_val and key not in seen_keys and ("_" in key or "-" in key or key in {"port", "cluster", "region", "budget", "cap", "limit", "batch", "timeout", "tag", "version"}):
            seen_keys.add(key)
            results.append((key, None, new_val))
    return results


def _tokens_for_match(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9][a-z0-9_-]{2,}", str(text or "").lower())
        if tok not in {"the", "and", "for", "with", "that", "this", "from", "will", "next", "step", "steps", "plan"}
    }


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


def coerce_topic_checkpoint(raw: Mapping[str, Any] | StructuredTopicCheckpoint | None) -> StructuredTopicCheckpoint:
    """Coerce stored topic_states_json or a model into a valid StructuredTopicCheckpoint."""
    if isinstance(raw, StructuredTopicCheckpoint):
        return raw.model_copy(deep=True)
    if not isinstance(raw, Mapping) or not raw:
        return StructuredTopicCheckpoint()
    try:
        return StructuredTopicCheckpoint.model_validate(dict(raw))
    except Exception:
        return StructuredTopicCheckpoint()


def _upsert_topic_decision(
    decisions: list[TopicDecision],
    decision: TopicDecision,
) -> list[TopicDecision]:
    updated: list[TopicDecision] = []
    norm_key = _norm_item_key(decision.key)
    norm_val = _norm_item_key(decision.value)
    for existing in decisions:
        if norm_key and _norm_item_key(existing.key) == norm_key:
            continue
        if not norm_key and _norm_item_key(existing.value) == norm_val:
            continue
        updated.append(existing)
    updated.append(decision)
    if len(updated) > MAX_DECISIONS_PER_TOPIC:
        updated = updated[-MAX_DECISIONS_PER_TOPIC:]
    return updated


def _resolve_superseded_assumptions(
    active_assumptions: list[str],
    resolved_assumptions: list[str],
    *,
    param_updates: Sequence[tuple[str, Optional[str], str]],
    turn_text: str,
    turn_index: int,
) -> tuple[list[str], list[str]]:
    if not active_assumptions:
        return active_assumptions, resolved_assumptions
    lowered_turn = turn_text.lower()
    has_resolution_signal = any(marker in lowered_turn for marker in _RESOLVED_MARKERS) or bool(param_updates)
    if not has_resolution_signal:
        return active_assumptions, resolved_assumptions

    updated_keys = {key for key, _old, _new in param_updates}
    old_values = {old.lower() for _key, old, _new in param_updates if old}
    turn_slugs = {
        match.group(1).lower()
        for match in _SLUG_RE.finditer(lowered_turn)
        if match.group(1).lower() not in _STOP_SLUGS
    }

    still_active: list[str] = []
    resolved = list(resolved_assumptions)
    for assumption in active_assumptions:
        lowered_assumption = assumption.lower()
        superseded = False
        for key in updated_keys:
            if key in lowered_assumption:
                superseded = True
                break
        if not superseded and old_values:
            if any(old_val in lowered_assumption for old_val in old_values):
                superseded = True
        if not superseded and any(marker in lowered_turn for marker in ("resolved", "confirmed", "no longer assume", "superseded")):
            a_tokens = _tokens_for_match(lowered_assumption)
            t_tokens = _tokens_for_match(lowered_turn)
            if len(a_tokens & t_tokens) >= 2 or bool(turn_slugs & a_tokens):
                superseded = True
        if superseded:
            resolved.append(f"{assumption} (resolved at turn {turn_index})")
        else:
            still_active.append(assumption)
    return still_active, resolved


def _apply_cancellations_to_topic(
    topic: TopicState,
    *,
    turn_text: str,
    turn_index: int,
) -> None:
    lowered = turn_text.lower()
    has_cancel = any(marker in lowered for marker in _CANCEL_MARKERS)
    has_complete = any(marker in lowered for marker in _COMPLETION_MARKERS)
    if not (has_cancel or has_complete):
        return

    turn_tokens = _tokens_for_match(lowered)
    turn_slugs = {
        match.group(1).lower()
        for match in _SLUG_RE.finditer(lowered)
        if match.group(1).lower() not in _STOP_SLUGS
    }
    if has_cancel:
        # Extract the concise cancelled sentence(s) as cancelled_items.
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", turn_text):
            cleaned_sentence = _clean_text(sentence)
            if cleaned_sentence and any(marker in cleaned_sentence.lower() for marker in _CANCEL_MARKERS):
                topic.cancelled_items.append(f"{_truncate(cleaned_sentence, 200)} (turn {turn_index})")

    if topic.next_step_intent:
        intent_tokens = _tokens_for_match(topic.next_step_intent)
        intent_slugs = {
            match.group(1).lower()
            for match in _SLUG_RE.finditer(topic.next_step_intent.lower())
            if match.group(1).lower() not in _STOP_SLUGS
        }
        overlap = intent_tokens & turn_tokens
        if bool(intent_slugs & turn_slugs) or len(overlap) >= 2:
            topic.next_step_intent = ""

    if has_cancel and topic.pending_user_asks:
        kept_asks: list[str] = []
        for ask in topic.pending_user_asks:
            ask_tokens = _tokens_for_match(ask)
            if len(ask_tokens & turn_tokens) >= 2:
                continue
            kept_asks.append(ask)
        topic.pending_user_asks = kept_asks


def merge_topic_states_heuristic(
    existing_checkpoint: Mapping[str, Any] | StructuredTopicCheckpoint | None,
    turns: Sequence[Mapping[str, Any]],
    *,
    turn_tags_by_index: Optional[Mapping[int, Sequence[str]]] = None,
    saved_outputs: Optional[SavedOutputRetention] = None,
) -> tuple[StructuredTopicCheckpoint, set[str]]:
    """Deterministically merge completed turns into topic-keyed checkpoint state.

    Preserves independent per-topic state across interleaved topics, updates
    parameter decisions using Last-Write-Wins semantics, clears resolved active
    assumptions, and clears cancelled or completed next-step intents.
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
        topic_key = extract_topic_key(
            turn,
            turn_tags=tags,
            known_topics=list(checkpoint.topics.keys()),
        )
        topic = checkpoint.topics.get(topic_key)
        if topic is None:
            topic = TopicState(topic_key=topic_key, title=topic_key)
            checkpoint.topics[topic_key] = topic
        topic.last_turn_index = max(topic.last_turn_index, turn_index)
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

        # First resolve/cancel earlier assumptions & next-step intents against this turn's updates.
        param_updates = _extract_parameter_updates(combined_text)
        topic.active_assumptions, topic.resolved_assumptions = _resolve_superseded_assumptions(
            topic.active_assumptions,
            topic.resolved_assumptions,
            param_updates=param_updates,
            turn_text=combined_text,
            turn_index=turn_index,
        )
        _apply_cancellations_to_topic(topic, turn_text=combined_text, turn_index=turn_index)

        for param_key, _old_val, new_val in param_updates:
            topic.decisions = _upsert_topic_decision(
                topic.decisions,
                TopicDecision(
                    key=param_key,
                    value=f"{param_key} = {new_val}",
                    turn_index=turn_index or None,
                    task_id=task_id or None,
                ),
            )

        if request_text:
            topic.goals.append(_truncate(request_text, 240))
            if any(marker in request_text.lower() for marker in _CONSTRAINT_MARKERS):
                topic.constraints.append(_truncate(request_text, 240))
            if "?" in request_text and not answer_text:
                topic.open_questions.append(_truncate(request_text, 240))
            if any(marker in request_text.lower() for marker in ("please ", "remember to", "pending", "todo", "later")):
                topic.pending_user_asks.append(_truncate(request_text, 240))

        if summary_text:
            topic.important_facts.append(_truncate(summary_text, 280))
            if any(marker in summary_text.lower() for marker in _DECISION_MARKERS) and not param_updates:
                topic.decisions = _upsert_topic_decision(
                    topic.decisions,
                    TopicDecision(
                        key="",
                        value=_truncate(summary_text, 240),
                        turn_index=turn_index or None,
                        task_id=task_id or None,
                    ),
                )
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
            # Do not re-introduce a next step that this same turn explicitly cancelled.
            if not any(marker in combined_text.lower() for marker in _CANCEL_MARKERS):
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
        # Deduplicate artifacts by storage_path keeping newest.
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
            lines.extend(f"- {item}" for item in topic.goals[-6:])
        if topic.decisions:
            lines.append("Active Decisions:")
            for dec in topic.decisions[-12:]:
                suffix = f" [turn {dec.turn_index}]" if dec.turn_index else ""
                lines.append(f"- {dec.value}{suffix}")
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
            lines.extend(f"- {item}" for item in topic.important_facts[-8:])
        if topic.artifacts:
            lines.append("Artifacts:")
            for art in topic.artifacts[-8:]:
                detail = f" ({art.summary_text})" if art.summary_text else ""
                lines.append(f"- {art.artifact_type}: {art.storage_path}{detail}")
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
        decisions.extend(f"{prefix}{dec.value}" for dec in topic.decisions)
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
    """Separate evidence-backed verified claims from unverified assumptions deterministically.

    Verified claims come only from recorded decisions (with a turn or task citation) and
    recorded tool artifact summaries. Unverified claims come only from active assumptions
    and open questions.
    """
    target_key = topic_key or checkpoint.active_topic
    topic = checkpoint.topics.get(target_key)
    if topic is None:
        return [], []
    verified: list[str] = []
    for dec in topic.decisions[-8:]:
        if dec.value:
            cite = f" (turn {dec.turn_index})" if dec.turn_index else ""
            verified.append(f"{dec.value}{cite}")
    for art in topic.artifacts[-4:]:
        if art.storage_path:
            label = f"{art.artifact_type}: {art.storage_path}"
            if art.summary_text:
                label = f"{label} — {art.summary_text}"
            verified.append(label)
    unverified: list[str] = [
        *topic.active_assumptions[-6:],
        *topic.open_questions[-4:],
    ]
    return _dedupe_newest_cap(verified, limit=8)[0], _dedupe_newest_cap(unverified, limit=6)[0]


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
]

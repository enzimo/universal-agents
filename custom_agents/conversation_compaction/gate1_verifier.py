"""Deterministic Gate-1 citation and artifact verifier for compacted context epochs.

Runs locally without extra LLM calls after structured checkpoint generation:
- Verifies every cited ``turn_index``, ``task_id``, ``attachment_id``,
  ``artifact_manifest_path``, and ``memory_id`` against authoritative turn and
  store records.
- Strips fabricated citations and unbacked artifact references cleanly instead
  of crashing compaction or turning them into trusted claims.
- Marks ``quality_degraded = True`` whenever any fabricated citation is stripped
  so operators and telemetry can monitor compaction fidelity.
- Grants ``evidence_confirmed = True`` on structured LLM decisions only when
  backed by a verified turn/task citation from the compacted turn set.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
import logging
import re
from typing import Any, Optional

from custom_agents.context_engine.layer2_snapshot import neutralize_context_delta_tags
from custom_agents.context_engine.topic_state import (
    StructuredTopicCheckpoint,
    TopicArtifactRef,
    TopicCheckpointCitations,
    TopicDecision,
    coerce_topic_checkpoint,
)

from custom_agents.conversation_compaction.synopsis import SYNOPSIS_LIST_FIELDS

_LOGGER = logging.getLogger(__name__)

_TURN_REF_RE = re.compile(r"\bturn(?:_index)?\s*[:=#]?\s*(\d+)\b", re.IGNORECASE)
_TASK_REF_RE = re.compile(r"\btask_id\s*[:=]\s*([A-Za-z0-9_.:-]+)", re.IGNORECASE)
_ATTACH_REF_RE = re.compile(r"\battachment_id\s*[:=]\s*([A-Za-z0-9_.:-]+)", re.IGNORECASE)
_MEMORY_REF_RE = re.compile(r"\b(coremem|usermem)\s*[:#]\s*(\d+)\b", re.IGNORECASE)

MAX_CITED_TURNS = 200
MAX_CITED_IDS = 128


@dataclass(frozen=True)
class Gate1VerificationResult:
    """Outcome of deterministic Gate-1 verification on one structured topic checkpoint."""

    checkpoint: StructuredTopicCheckpoint
    quality_degraded: bool = False
    stripped_citations: tuple[str, ...] = ()
    verified_decision_count: int = 0
    verified_artifact_count: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)
    verified_synopsis: Optional[dict[str, Any]] = None


def collect_authoritative_turn_references(
    turns: Sequence[Mapping[str, Any]],
    *,
    prior_checkpoint: Optional[StructuredTopicCheckpoint] = None,
    valid_memory_ids: Optional[Collection[str]] = None,
) -> dict[str, set[Any]]:
    """Collect authoritative turn, task, attachment, artifact, and memory IDs for verification.

    Memory IDs fail closed: when ``valid_memory_ids`` is omitted or empty, no memory ID
    is trusted so fabricated ``coremem:<id>`` / ``usermem:<id>`` citations are stripped.
    """

    turn_indexes: set[int] = set()
    task_ids: set[str] = set()
    attachment_ids: set[str] = set()
    artifact_paths: set[str] = set()
    memory_ids: set[str] = {str(item).strip().lower() for item in (valid_memory_ids or ()) if str(item).strip()}

    if prior_checkpoint is not None:
        turn_indexes.update(int(idx) for idx in prior_checkpoint.citations.turn_indexes if int(idx) > 0)
        task_ids.update(str(tid).strip() for tid in prior_checkpoint.citations.task_ids if str(tid).strip())
        attachment_ids.update(
            str(aid).strip() for aid in prior_checkpoint.citations.attachment_ids if str(aid).strip()
        )
        artifact_paths.update(
            str(path).strip() for path in prior_checkpoint.citations.artifact_manifest_paths if str(path).strip()
        )
        for topic in prior_checkpoint.topics.values():
            for dec in topic.decisions:
                # Gate-1 strips unverified turn/task refs before persisting a checkpoint,
                # so any surviving decision ref from prior_checkpoint was already verified.
                if dec.turn_index is not None and int(dec.turn_index) > 0:
                    turn_indexes.add(int(dec.turn_index))
                if dec.task_id and str(dec.task_id).strip():
                    task_ids.add(str(dec.task_id).strip())
            for art in topic.artifacts:
                if art.storage_path:
                    artifact_paths.add(str(art.storage_path).strip())
                if art.turn_index is not None and int(art.turn_index) > 0:
                    turn_indexes.add(int(art.turn_index))

    for turn in turns:
        t_idx = int(turn.get("turn_index") or 0)
        if t_idx > 0:
            turn_indexes.add(t_idx)
        tid = str(turn.get("task_id") or "").strip()
        if tid:
            task_ids.add(tid)
        for attachment in turn.get("attachments") or ():
            if isinstance(attachment, Mapping) and attachment.get("attachment_id"):
                attachment_ids.add(str(attachment["attachment_id"]).strip())
        for field_name in ("artifact_summary", "tool_artifact_manifest"):
            for artifact in turn.get(field_name) or ():
                if not isinstance(artifact, Mapping):
                    continue
                path = str(artifact.get("storage_path") or artifact.get("path") or "").strip()
                if path:
                    artifact_paths.add(path)

    return {
        "turn_indexes": turn_indexes,
        "task_ids": task_ids,
        "attachment_ids": attachment_ids,
        "artifact_paths": artifact_paths,
        "memory_ids": memory_ids,
    }


def _split_trailing_ref_punct(raw: str) -> tuple[str, str]:
    """Separate trailing sentence punctuation ('.', ':', '-') from a captured reference ID."""
    cleaned = raw.strip()
    idx = len(cleaned)
    while idx > 0 and cleaned[idx - 1] in ".:-":
        idx -= 1
    return cleaned[:idx], cleaned[idx:]


def _sanitize_inline_references(
    text: str,
    *,
    valid_turns: set[int],
    valid_tasks: set[str],
    valid_attachments: set[str],
    valid_memories: set[str],
    check_refs: bool,
    stripped: list[str],
    scope_prefix: str = "inline",
    verified_turns_out: Optional[set[int]] = None,
    verified_tasks_out: Optional[set[str]] = None,
    verified_attachments_out: Optional[set[str]] = None,
    verified_memories_out: Optional[set[str]] = None,
) -> str:
    """Neutralize context_delta tags, record verified inline refs, and strip fabricated LLM refs."""

    cleaned = neutralize_context_delta_tags(str(text or ""))
    if not cleaned:
        return cleaned

    had_fabricated = False
    for match in _TURN_REF_RE.finditer(cleaned):
        num = int(match.group(1))
        if num in valid_turns:
            if verified_turns_out is not None:
                verified_turns_out.add(num)
        elif check_refs:
            stripped.append(f"{scope_prefix}_turn:{num}")
            had_fabricated = True
    for match in _TASK_REF_RE.finditer(cleaned):
        tid, _punct = _split_trailing_ref_punct(match.group(1))
        if not tid:
            continue
        if tid in valid_tasks:
            if verified_tasks_out is not None:
                verified_tasks_out.add(tid)
        elif check_refs:
            stripped.append(f"{scope_prefix}_task:{tid}")
            had_fabricated = True
    for match in _ATTACH_REF_RE.finditer(cleaned):
        aid, _punct = _split_trailing_ref_punct(match.group(1))
        if not aid:
            continue
        if aid in valid_attachments:
            if verified_attachments_out is not None:
                verified_attachments_out.add(aid)
        elif check_refs:
            stripped.append(f"{scope_prefix}_attachment:{aid}")
            had_fabricated = True
    for match in _MEMORY_REF_RE.finditer(cleaned):
        mid = f"{match.group(1).lower()}:{match.group(2)}"
        if mid in valid_memories:
            if verified_memories_out is not None:
                verified_memories_out.add(mid)
        elif check_refs:
            stripped.append(f"{scope_prefix}_memory:{mid}")
            had_fabricated = True

    if not check_refs or not had_fabricated:
        return cleaned

    def _sub_task(m: re.Match[str]) -> str:
        tid, punct = _split_trailing_ref_punct(m.group(1))
        if not tid or tid in valid_tasks:
            return m.group(0)
        return f"[task ref removed]{punct}"

    def _sub_attach(m: re.Match[str]) -> str:
        aid, punct = _split_trailing_ref_punct(m.group(1))
        if not aid or aid in valid_attachments:
            return m.group(0)
        return f"[attachment ref removed]{punct}"

    cleaned = _TURN_REF_RE.sub(
        lambda m: m.group(0) if int(m.group(1)) in valid_turns else "[turn ref removed]",
        cleaned,
    )
    cleaned = _TASK_REF_RE.sub(_sub_task, cleaned)
    cleaned = _ATTACH_REF_RE.sub(_sub_attach, cleaned)
    cleaned = _MEMORY_REF_RE.sub(
        lambda m: m.group(0)
        if f"{m.group(1).lower()}:{m.group(2)}" in valid_memories
        else "[memory ref removed]",
        cleaned,
    )
    return cleaned


def verify_checkpoint_gate1(
    checkpoint: Mapping[str, Any] | StructuredTopicCheckpoint,
    *,
    turns: Sequence[Mapping[str, Any]],
    prior_checkpoint: Optional[StructuredTopicCheckpoint] = None,
    valid_memory_ids: Optional[Collection[str]] = None,
    from_llm: bool = False,
    synopsis: Optional[Mapping[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
) -> Gate1VerificationResult:
    """Verify and sanitize a structured topic checkpoint (and optional flat synopsis lists)."""

    log = logger or _LOGGER
    clean_cp = coerce_topic_checkpoint(checkpoint)
    auth = collect_authoritative_turn_references(
        turns,
        prior_checkpoint=prior_checkpoint,
        valid_memory_ids=valid_memory_ids,
    )
    valid_turns: set[int] = auth["turn_indexes"]
    valid_tasks: set[str] = auth["task_ids"]
    valid_attachments: set[str] = auth["attachment_ids"]
    valid_artifacts: set[str] = auth["artifact_paths"]
    valid_memories: set[str] = auth["memory_ids"]

    stripped: list[str] = []
    verified_decisions = 0
    verified_artifacts = 0

    # 1. Verify top-level citations list (memory_ids always fail closed).
    kept_turns: list[int] = []
    for idx in clean_cp.citations.turn_indexes:
        num = int(idx)
        if num in valid_turns:
            kept_turns.append(num)
        else:
            stripped.append(f"turn:{num}")

    kept_tasks: list[str] = []
    for tid in clean_cp.citations.task_ids:
        cleaned = str(tid or "").strip()
        if cleaned in valid_tasks:
            kept_tasks.append(cleaned)
        elif cleaned:
            stripped.append(f"task_id:{cleaned}")

    kept_attachments: list[str] = []
    for aid in clean_cp.citations.attachment_ids:
        cleaned = str(aid or "").strip()
        if cleaned in valid_attachments:
            kept_attachments.append(cleaned)
        elif cleaned:
            stripped.append(f"attachment_id:{cleaned}")

    kept_artifact_paths: list[str] = []
    for path in clean_cp.citations.artifact_manifest_paths:
        cleaned = str(path or "").strip()
        if cleaned in valid_artifacts:
            kept_artifact_paths.append(cleaned)
        elif cleaned:
            stripped.append(f"artifact:{cleaned}")

    kept_memories: list[str] = []
    for mid in clean_cp.citations.memory_ids:
        cleaned = str(mid or "").strip().lower()
        if not cleaned:
            continue
        if cleaned in valid_memories:
            kept_memories.append(cleaned)
        else:
            stripped.append(f"memory:{cleaned}")

    # Track every reference verified across decisions, artifacts, and text fields so
    # subsequent epochs carry forward all verified citations even if the model left
    # the top-level citations object incomplete.
    verified_inline_turns: set[int] = set()
    verified_inline_tasks: set[str] = set()
    verified_inline_attachments: set[str] = set()
    verified_inline_memories: set[str] = set()
    verified_artifact_paths: set[str] = set()

    # 2. Verify per-topic decisions, artifacts, and text lists.
    verified_topics = {}
    for topic_key, topic in clean_cp.topics.items():
        clean_decisions: list[TopicDecision] = []
        for dec in topic.decisions:
            t_idx = dec.turn_index
            tid = str(dec.task_id or "").strip() or None
            turn_ok = t_idx is not None and int(t_idx) in valid_turns
            task_ok = tid is not None and tid in valid_tasks
            if t_idx is not None and not turn_ok:
                stripped.append(f"decision_turn:{topic_key}:{t_idx}")
                t_idx = None
            elif turn_ok and t_idx is not None:
                verified_inline_turns.add(int(t_idx))
            if tid is not None and not task_ok:
                stripped.append(f"decision_task:{topic_key}:{tid}")
                tid = None
            elif task_ok and tid is not None:
                verified_inline_tasks.add(tid)
            confirmed = bool(
                dec.evidence_confirmed and (turn_ok or task_ok or (not from_llm and dec.evidence_confirmed))
            )
            if from_llm:
                confirmed = bool(dec.evidence_confirmed and (turn_ok or task_ok))
            if confirmed:
                verified_decisions += 1
            clean_val = _sanitize_inline_references(
                dec.value,
                valid_turns=valid_turns,
                valid_tasks=valid_tasks,
                valid_attachments=valid_attachments,
                valid_memories=valid_memories,
                check_refs=from_llm,
                stripped=stripped,
                scope_prefix=f"topic_{topic_key}_decision",
                verified_turns_out=verified_inline_turns,
                verified_tasks_out=verified_inline_tasks,
                verified_attachments_out=verified_inline_attachments,
                verified_memories_out=verified_inline_memories,
            )
            clean_rat = _sanitize_inline_references(
                dec.rationale,
                valid_turns=valid_turns,
                valid_tasks=valid_tasks,
                valid_attachments=valid_attachments,
                valid_memories=valid_memories,
                check_refs=from_llm,
                stripped=stripped,
                scope_prefix=f"topic_{topic_key}_rationale",
                verified_turns_out=verified_inline_turns,
                verified_tasks_out=verified_inline_tasks,
                verified_attachments_out=verified_inline_attachments,
                verified_memories_out=verified_inline_memories,
            )
            clean_decisions.append(
                dec.model_copy(
                    update={
                        "value": clean_val,
                        "rationale": clean_rat,
                        "turn_index": t_idx,
                        "task_id": tid,
                        "evidence_confirmed": confirmed,
                    }
                )
            )

        clean_artifacts: list[TopicArtifactRef] = []
        for art in topic.artifacts:
            path = str(art.storage_path or "").strip()
            if path and path not in valid_artifacts:
                stripped.append(f"topic_artifact:{topic_key}:{path}")
                continue
            art_turn = art.turn_index
            if art_turn is not None and int(art_turn) not in valid_turns:
                stripped.append(f"artifact_turn:{topic_key}:{art_turn}")
                art_turn = None
            elif art_turn is not None:
                verified_inline_turns.add(int(art_turn))
            if path:
                verified_artifacts += 1
                verified_artifact_paths.add(path)
                clean_artifacts.append(
                    art.model_copy(
                        update={
                            "storage_path": neutralize_context_delta_tags(path),
                            "summary_text": _sanitize_inline_references(
                                art.summary_text,
                                valid_turns=valid_turns,
                                valid_tasks=valid_tasks,
                                valid_attachments=valid_attachments,
                                valid_memories=valid_memories,
                                check_refs=from_llm,
                                stripped=stripped,
                                scope_prefix=f"topic_{topic_key}_artifact",
                                verified_turns_out=verified_inline_turns,
                                verified_tasks_out=verified_inline_tasks,
                                verified_attachments_out=verified_inline_attachments,
                                verified_memories_out=verified_inline_memories,
                            ),
                            "turn_index": art_turn,
                        }
                    )
                )

        topic_text_updates: dict[str, Any] = {
            "decisions": clean_decisions,
            "artifacts": clean_artifacts,
            "current_state": _sanitize_inline_references(
                topic.current_state,
                valid_turns=valid_turns,
                valid_tasks=valid_tasks,
                valid_attachments=valid_attachments,
                valid_memories=valid_memories,
                check_refs=from_llm,
                stripped=stripped,
                scope_prefix=f"topic_{topic_key}_state",
                verified_turns_out=verified_inline_turns,
                verified_tasks_out=verified_inline_tasks,
                verified_attachments_out=verified_inline_attachments,
                verified_memories_out=verified_inline_memories,
            ),
            "next_step_intent": _sanitize_inline_references(
                topic.next_step_intent,
                valid_turns=valid_turns,
                valid_tasks=valid_tasks,
                valid_attachments=valid_attachments,
                valid_memories=valid_memories,
                check_refs=from_llm,
                stripped=stripped,
                scope_prefix=f"topic_{topic_key}_next",
                verified_turns_out=verified_inline_turns,
                verified_tasks_out=verified_inline_tasks,
                verified_attachments_out=verified_inline_attachments,
                verified_memories_out=verified_inline_memories,
            ),
        }
        for list_attr in (
            "goals",
            "constraints",
            "important_facts",
            "rationales",
            "active_assumptions",
            "resolved_assumptions",
            "unconfirmed_changes",
            "tool_results",
            "rejected_approaches",
            "open_risks",
            "open_questions",
            "pending_user_asks",
            "cancelled_items",
        ):
            items = getattr(topic, list_attr, None)
            if isinstance(items, list) and items:
                topic_text_updates[list_attr] = [
                    _sanitize_inline_references(
                        item,
                        valid_turns=valid_turns,
                        valid_tasks=valid_tasks,
                        valid_attachments=valid_attachments,
                        valid_memories=valid_memories,
                        check_refs=from_llm,
                        stripped=stripped,
                        scope_prefix=f"topic_{topic_key}_{list_attr}",
                        verified_turns_out=verified_inline_turns,
                        verified_tasks_out=verified_inline_tasks,
                        verified_attachments_out=verified_inline_attachments,
                        verified_memories_out=verified_inline_memories,
                    )
                    for item in items
                ]

        verified_topics[topic_key] = topic.model_copy(update=topic_text_updates)

    # 3. Scan summary_markdown for inline fabricated citations and neutralize delta tags.
    summary_md = _sanitize_inline_references(
        str(clean_cp.summary_markdown or ""),
        valid_turns=valid_turns,
        valid_tasks=valid_tasks,
        valid_attachments=valid_attachments,
        valid_memories=valid_memories,
        check_refs=from_llm,
        stripped=stripped,
        scope_prefix="inline",
        verified_turns_out=verified_inline_turns,
        verified_tasks_out=verified_inline_tasks,
        verified_attachments_out=verified_inline_attachments,
        verified_memories_out=verified_inline_memories,
    )

    # 4. Also verify optional flat synopsis lists (goals, decisions, facts, etc.) so fabricated
    #    references cannot persist in conversation_threads.synopsis_json and feed future compactions.
    verified_synopsis: Optional[dict[str, Any]] = None
    if isinstance(synopsis, Mapping):
        verified_synopsis = dict(synopsis)
        for field_name in SYNOPSIS_LIST_FIELDS:
            raw_items = verified_synopsis.get(field_name)
            if isinstance(raw_items, list):
                verified_synopsis[field_name] = [
                    _sanitize_inline_references(
                        str(entry),
                        valid_turns=valid_turns,
                        valid_tasks=valid_tasks,
                        valid_attachments=valid_attachments,
                        valid_memories=valid_memories,
                        check_refs=from_llm,
                        stripped=stripped,
                        scope_prefix=f"synopsis_{field_name}",
                    )
                    for entry in raw_items
                ]
        for text_field in ("current_state", "next_step_intent"):
            if text_field in verified_synopsis and verified_synopsis[text_field]:
                verified_synopsis[text_field] = _sanitize_inline_references(
                    str(verified_synopsis[text_field]),
                    valid_turns=valid_turns,
                    valid_tasks=valid_tasks,
                    valid_attachments=valid_attachments,
                    valid_memories=valid_memories,
                    check_refs=from_llm,
                    stripped=stripped,
                    scope_prefix=f"synopsis_{text_field}",
                )
        if summary_md:
            verified_synopsis["summary_markdown"] = summary_md

    verified_cp = clean_cp.model_copy(
        update={
            "topics": verified_topics,
            "citations": TopicCheckpointCitations(
                turn_indexes=sorted(set(kept_turns) | verified_inline_turns)[-MAX_CITED_TURNS:],
                task_ids=sorted(set(kept_tasks) | verified_inline_tasks)[-MAX_CITED_IDS:],
                attachment_ids=sorted(set(kept_attachments) | verified_inline_attachments)[-MAX_CITED_IDS:],
                artifact_manifest_paths=sorted(set(kept_artifact_paths) | verified_artifact_paths)[-MAX_CITED_IDS:],
                memory_ids=sorted(set(kept_memories) | verified_inline_memories)[-MAX_CITED_IDS:],
            ),
            "summary_markdown": summary_md,
        }
    )
    quality_degraded = bool(stripped)
    if quality_degraded:
        log.warning(
            "Gate-1 compaction verification stripped fabricated citations. "
            "event=compaction_gate1_citations_stripped stripped_count=%s stripped=%s",
            len(stripped),
            ",".join(stripped[:12]),
        )
    return Gate1VerificationResult(
        checkpoint=verified_cp,
        quality_degraded=quality_degraded,
        stripped_citations=tuple(stripped),
        verified_decision_count=verified_decisions,
        verified_artifact_count=verified_artifacts,
        diagnostics={
            "stripped_count": len(stripped),
            "verified_decisions": verified_decisions,
            "verified_artifacts": verified_artifacts,
        },
        verified_synopsis=verified_synopsis,
    )


__all__ = [
    "Gate1VerificationResult",
    "MAX_CITED_IDS",
    "MAX_CITED_TURNS",
    "collect_authoritative_turn_references",
    "verify_checkpoint_gate1",
]

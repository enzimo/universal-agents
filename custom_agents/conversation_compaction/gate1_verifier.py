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

_LOGGER = logging.getLogger(__name__)

_TURN_REF_RE = re.compile(r"\bturn(?:_index)?\s*[:=#]?\s*(\d+)\b", re.IGNORECASE)
_TASK_REF_RE = re.compile(r"\btask_id\s*[:=]\s*([A-Za-z0-9_.:-]+)", re.IGNORECASE)
_ATTACH_REF_RE = re.compile(r"\battachment_id\s*[:=]\s*([A-Za-z0-9_.:-]+)", re.IGNORECASE)
_MEMORY_REF_RE = re.compile(r"\b(coremem|usermem)\s*[:#]\s*(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Gate1VerificationResult:
    """Outcome of deterministic Gate-1 verification on one structured topic checkpoint."""

    checkpoint: StructuredTopicCheckpoint
    quality_degraded: bool = False
    stripped_citations: tuple[str, ...] = ()
    verified_decision_count: int = 0
    verified_artifact_count: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


def collect_authoritative_turn_references(
    turns: Sequence[Mapping[str, Any]],
    *,
    prior_checkpoint: Optional[StructuredTopicCheckpoint] = None,
    valid_memory_ids: Optional[Collection[str]] = None,
) -> dict[str, set[Any]]:
    """Collect authoritative turn, task, attachment, artifact, and memory IDs for verification."""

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
            for art in topic.artifacts:
                if art.storage_path:
                    artifact_paths.add(str(art.storage_path).strip())
        if valid_memory_ids is None:
            memory_ids.update(
                str(mid).strip().lower() for mid in prior_checkpoint.citations.memory_ids if str(mid).strip()
            )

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


def verify_checkpoint_gate1(
    checkpoint: Mapping[str, Any] | StructuredTopicCheckpoint,
    *,
    turns: Sequence[Mapping[str, Any]],
    prior_checkpoint: Optional[StructuredTopicCheckpoint] = None,
    valid_memory_ids: Optional[Collection[str]] = None,
    from_llm: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Gate1VerificationResult:
    """Verify and sanitize a structured topic checkpoint against authoritative turn/artifact records."""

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
    check_memory_ids = valid_memory_ids is not None

    stripped: list[str] = []
    verified_decisions = 0
    verified_artifacts = 0

    # 1. Verify top-level citations list.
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
        if not check_memory_ids or cleaned in valid_memories:
            kept_memories.append(cleaned)
        else:
            stripped.append(f"memory:{cleaned}")

    # 2. Verify per-topic decisions and artifacts.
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
            if tid is not None and not task_ok:
                stripped.append(f"decision_task:{topic_key}:{tid}")
                tid = None
            confirmed = bool(
                dec.evidence_confirmed and (turn_ok or task_ok or (not from_llm and dec.evidence_confirmed))
            )
            if from_llm:
                confirmed = bool(dec.evidence_confirmed and (turn_ok or task_ok))
            if confirmed:
                verified_decisions += 1
            clean_decisions.append(
                dec.model_copy(
                    update={
                        "value": neutralize_context_delta_tags(dec.value),
                        "rationale": neutralize_context_delta_tags(dec.rationale),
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
            if path:
                verified_artifacts += 1
                clean_artifacts.append(
                    art.model_copy(
                        update={
                            "storage_path": neutralize_context_delta_tags(path),
                            "summary_text": neutralize_context_delta_tags(art.summary_text),
                            "turn_index": art_turn,
                        }
                    )
                )

        verified_topics[topic_key] = topic.model_copy(
            update={
                "decisions": clean_decisions,
                "artifacts": clean_artifacts,
            }
        )

    # 3. Scan summary_markdown for inline fabricated citations and neutralize delta tags.
    summary_md = neutralize_context_delta_tags(str(clean_cp.summary_markdown or ""))
    if summary_md and from_llm:
        for match in _TURN_REF_RE.finditer(summary_md):
            num = int(match.group(1))
            if valid_turns and num not in valid_turns:
                stripped.append(f"inline_turn:{num}")
        for match in _TASK_REF_RE.finditer(summary_md):
            tid = match.group(1).strip()
            if valid_tasks and tid not in valid_tasks:
                stripped.append(f"inline_task:{tid}")
        for match in _ATTACH_REF_RE.finditer(summary_md):
            aid = match.group(1).strip()
            if aid not in valid_attachments:
                stripped.append(f"inline_attachment:{aid}")
        if check_memory_ids:
            for match in _MEMORY_REF_RE.finditer(summary_md):
                mid = f"{match.group(1).lower()}:{match.group(2)}"
                if mid not in valid_memories:
                    stripped.append(f"inline_memory:{mid}")
        if any(item.startswith("inline_") for item in stripped):
            # Strip fabricated inline reference tokens cleanly from summary_markdown.
            summary_md = _TURN_REF_RE.sub(
                lambda m: m.group(0) if (not valid_turns or int(m.group(1)) in valid_turns) else "[turn ref removed]",
                summary_md,
            )
            summary_md = _TASK_REF_RE.sub(
                lambda m: m.group(0) if (not valid_tasks or m.group(1).strip() in valid_tasks) else "[task ref removed]",
                summary_md,
            )
            summary_md = _ATTACH_REF_RE.sub(
                lambda m: m.group(0) if m.group(1).strip() in valid_attachments else "[attachment ref removed]",
                summary_md,
            )
            if check_memory_ids:
                summary_md = _MEMORY_REF_RE.sub(
                    lambda m: m.group(0)
                    if f"{m.group(1).lower()}:{m.group(2)}" in valid_memories
                    else "[memory ref removed]",
                    summary_md,
                )

    verified_cp = clean_cp.model_copy(
        update={
            "topics": verified_topics,
            "citations": TopicCheckpointCitations(
                turn_indexes=sorted(set(kept_turns)),
                task_ids=sorted(set(kept_tasks)),
                attachment_ids=sorted(set(kept_attachments)),
                artifact_manifest_paths=sorted(set(kept_artifact_paths)),
                memory_ids=sorted(set(kept_memories)),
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
    )


__all__ = [
    "Gate1VerificationResult",
    "collect_authoritative_turn_references",
    "verify_checkpoint_gate1",
]

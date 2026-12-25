import logging
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from custom_agents.context_engine.native_history import (
    format_canonical_assistant_turn_text,
    format_canonical_user_turn_text,
)
from custom_agents.context_engine.topic_state import (
    StructuredTopicCheckpoint,
    coerce_topic_checkpoint,
    merge_topic_states_heuristic,
    project_legacy_synopsis,
    render_topic_checkpoint_markdown,
    seed_checkpoint_from_flat_synopsis,
)
from custom_agents.conversation_compaction.base import (
    ConversationCompactionConfig,
    ConversationCompactor,
)
from custom_agents.conversation_compaction.gate1_verifier import (
    Gate1VerificationResult,
    verify_checkpoint_gate1,
)
from custom_agents.conversation_compaction.synopsis import (
    MAX_SYNOPSIS_LIST_ENTRIES,
    build_context_epoch_delta,
    build_manual_epoch_summary_json,
    cap_synopsis_list,
    dedupe_newest_wins,
    render_synopsis_markdown,
)
from custom_agents.conversation_compaction.watermark_policy import (
    BatchCompactionPlan,
    TERMINAL_HISTORY_TURN_STATUSES,
    resolve_watermark_thresholds,
    select_compaction_batch,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.conversation_summary import strip_redundant_answer_from_context_summary
from custom_agents.saved_output_retention import with_deleted_outputs_marked
from storage.conversation_repository import (
    ContextEpochConflictError,
    is_memory_review_turn,
)
from ua_kernel.ports.conversation import CompactionResult


@dataclass(frozen=True)
class BatchCompactionOutcome:
    """Structured result from compacting one contiguous batch of completed turns."""

    merged_synopsis: Dict[str, Any]
    trimmed_fields: set[str]
    gate1: Gate1VerificationResult
    warm_compaction_attempted: bool = False
    warm_compaction_used: bool = False
    warm_compaction_cache_read_tokens: int = 0
    extra_diagnostics: Dict[str, Any] = field(default_factory=dict)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dedupe_strings(values: List[str]) -> List[str]:
    return dedupe_newest_wins(values)


def _extract_bullets(summary_text: str, header: str) -> List[str]:
    lines = [line.rstrip() for line in (summary_text or "").splitlines()]
    collected: List[str] = []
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


class HeuristicSlidingWindowCompactor(ConversationCompactor):
    compactor_type = "heuristic_sliding_window"

    def __init__(
        self,
        config: ConversationCompactionConfig,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        super().__init__(config=config, logger=logger)

    def estimate_prompt_tokens(self, text: str) -> int:
        return max(1, int(math.ceil(len(text or "") / 4)))

    def _prune_text(self, text: str) -> str:
        cleaned = (text or "").strip()
        if not cleaned:
            return ""
        patterns = [
            r"\b(?:sure|certainly|absolutely|of course|understood)\b[:,]?\s*",
            r"\b(?:here(?:'s| is) the result|here(?:'s| is) what I found)\b[:,]?\s*",
            r"\b(?:let me know if you need anything else)\b[.!]?",
        ]
        for pattern in patterns:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _truncate_text(self, text: str, limit: int = 1200) -> str:
        if len(text) <= limit:
            return text
        return text[: limit - 3].rstrip() + "..."

    def _merge_synopsis(self, existing: Dict[str, Any], turns: List[Dict[str, Any]]) -> Dict[str, Any]:
        synopsis, _ = self._merge_synopsis_with_stats(existing, turns)
        return synopsis

    def _merge_synopsis_with_stats(
        self,
        existing: Dict[str, Any],
        turns: List[Dict[str, Any]],
    ) -> tuple[Dict[str, Any], set[str]]:
        synopsis = dict(ConversationStore.default_synopsis())
        synopsis.update(existing or {})

        goals = list(synopsis.get("goals") or [])
        decisions = list(synopsis.get("decisions") or [])
        rationales = list(synopsis.get("rationales") or [])
        constraints = list(synopsis.get("constraints") or [])
        active_assumptions = list(synopsis.get("active_assumptions") or [])
        important_facts = list(synopsis.get("important_facts") or [])
        tool_results = list(synopsis.get("tool_results") or [])
        artifacts = list(synopsis.get("artifacts") or [])
        rejected_approaches = list(synopsis.get("rejected_approaches") or [])
        open_risks = list(synopsis.get("open_risks") or [])
        open_questions = list(synopsis.get("open_questions") or [])
        next_step_intent = (synopsis.get("next_step_intent") or "").strip()

        for turn in turns:
            request_text = self._prune_text(turn.get("problem_text", ""))
            raw_answer_text = str(turn.get("final_answer_text") or "")
            answer_text = self._prune_text(raw_answer_text)
            execution_history_text = self._prune_text(turn.get("execution_history_text", ""))
            summary_text = self._prune_text(
                strip_redundant_answer_from_context_summary(
                    turn.get("context_summary_text") or turn.get("turn_summary_text") or "",
                    raw_answer_text,
                )
            )
            clarification_text = self._prune_text(turn.get("clarification_summary_text", ""))
            rationale_lines = _extract_bullets(summary_text, "Decision rationale:")
            assumption_lines = _extract_bullets(summary_text, "Active assumptions:")
            rejected_lines = _extract_bullets(summary_text, "Rejected approaches:")
            risk_lines = _extract_bullets(summary_text, "Open risks:")
            next_step_lines = _extract_bullets(summary_text, "Next-step intent:")

            if request_text:
                goals.append(self._truncate_text(request_text, 240))
                if any(marker in request_text.lower() for marker in ("must", "should", "need to", "required")):
                    constraints.append(self._truncate_text(request_text, 240))
                if "?" in request_text and not answer_text:
                    open_questions.append(self._truncate_text(request_text, 240))
            if summary_text:
                important_facts.append(self._truncate_text(summary_text, 280))
                if any(marker in summary_text.lower() for marker in ("decide", "decision", "chosen", "selected")):
                    decisions.append(self._truncate_text(summary_text, 240))
            if answer_text:
                important_facts.append(self._truncate_text(answer_text, 280))
            if execution_history_text:
                important_facts.append(self._truncate_text(execution_history_text, 320))
            if clarification_text and "?" in clarification_text:
                open_questions.append(self._truncate_text(clarification_text, 240))
            rationales.extend([self._truncate_text(item, 240) for item in rationale_lines])
            active_assumptions.extend([self._truncate_text(item, 240) for item in assumption_lines])
            rejected_approaches.extend([self._truncate_text(item, 240) for item in rejected_lines])
            open_risks.extend([self._truncate_text(item, 240) for item in risk_lines])
            if next_step_lines:
                next_step_intent = self._truncate_text(" ".join(next_step_lines), 280)

            # A saved output deleted under the retention policy says so instead of naming its file.
            for artifact in with_deleted_outputs_marked(turn.get("tool_artifact_manifest"), self.config.saved_outputs):
                artifact_summary = (artifact or {}).get("summary_text")
                storage_path = (artifact or {}).get("storage_path")
                artifact_type = (artifact or {}).get("artifact_type")
                if artifact_summary:
                    tool_results.append(self._truncate_text(artifact_summary, 240))
                if storage_path:
                    artifacts.append(f"{artifact_type or 'artifact'}: {storage_path}")

        raw_lists = {
            "goals": goals,
            "decisions": decisions,
            "rationales": rationales,
            "constraints": constraints,
            "active_assumptions": active_assumptions,
            "important_facts": important_facts,
            "tool_results": tool_results,
            "artifacts": artifacts,
            "rejected_approaches": rejected_approaches,
            "open_risks": open_risks,
            "open_questions": open_questions,
        }
        trimmed_fields: set[str] = set()
        for field_name, values in raw_lists.items():
            capped, trimmed = cap_synopsis_list(values, max_entries=MAX_SYNOPSIS_LIST_ENTRIES)
            synopsis[field_name] = capped
            if trimmed:
                trimmed_fields.add(field_name)

        current_state = ""
        if turns:
            latest_turn = turns[-1]
            current_state = self._truncate_text(
                self._prune_text(latest_turn.get("turn_summary_text") or latest_turn.get("final_answer_text") or ""),
                280,
            )

        synopsis["current_state"] = current_state
        synopsis["next_step_intent"] = next_step_intent
        synopsis["summary_markdown"] = render_synopsis_markdown(synopsis)
        return synopsis, trimmed_fields

    def _render_synopsis_section(self, thread: Dict[str, Any]) -> str:
        synopsis_markdown = (thread or {}).get("synopsis_markdown") or ""
        if not synopsis_markdown.strip():
            return ""
        return "## Conversation Synopsis\n" + synopsis_markdown.strip()

    def _render_raw_turn(self, turn: Dict[str, Any]) -> str:
        lines = [
            f"### Turn {turn['turn_index']}",
            f"- Task ID: {turn['task_id']}",
            f"- Status: {turn.get('task_status') or 'unknown'}",
        ]
        if turn.get("correlation_id"):
            lines.append(f"- Correlation ID: {turn['correlation_id']}")
        if turn.get("problem_text"):
            lines.append(f"\nUser Request:\n{turn['problem_text']}")
        if turn.get("clarification_summary_text"):
            lines.append(f"\nClarifications:\n{turn['clarification_summary_text']}")
        if turn.get("final_answer_text"):
            lines.append(f"\nFinal Answer:\n{turn['final_answer_text']}")
        if turn.get("execution_history_text"):
            lines.append(f"\nExecution History:\n{turn['execution_history_text']}")
        if turn.get("turn_summary_text") and not turn.get("final_answer_text"):
            lines.append(f"\nTurn Summary:\n{turn['turn_summary_text']}")
        artifact_manifest = with_deleted_outputs_marked(turn.get("tool_artifact_manifest"), self.config.saved_outputs)
        if artifact_manifest:
            artifact_lines = []
            for artifact in artifact_manifest:
                summary_text = (artifact or {}).get("summary_text")
                storage_path = (artifact or {}).get("storage_path")
                artifact_type = (artifact or {}).get("artifact_type") or "artifact"
                rendered = f"- {artifact_type}"
                if summary_text:
                    rendered += f": {summary_text}"
                if storage_path:
                    rendered += f" [{storage_path}]"
                artifact_lines.append(rendered)
            if artifact_lines:
                lines.append("\nArtifacts:\n" + "\n".join(artifact_lines))
        return "\n".join(lines)

    def _render_recent_raw_turns(self, turns: List[Dict[str, Any]]) -> str:
        if not turns:
            return ""
        rendered_turns = "\n\n".join([self._render_raw_turn(turn) for turn in turns])
        return "## Recent Raw Turns\n" + rendered_turns

    def _candidate_prompt_context(
        self,
        *,
        thread: Dict[str, Any],
        turns: List[Dict[str, Any]],
        latest_request_text: str,
    ) -> str:
        sections = [
            "## Use Of This Context\n"
            "Prior turns are reference material only. The final `Task.answer` for the current turn must contain only "
            "the new reply to the current request, not a replay or concatenation of earlier `Final Answer` blocks."
        ]
        synopsis_section = self._render_synopsis_section(thread)
        if synopsis_section:
            sections.append(synopsis_section)
        raw_turn_section = self._render_recent_raw_turns(turns)
        if raw_turn_section:
            sections.append(raw_turn_section)
        if latest_request_text:
            sections.append("## Current Request\n" + latest_request_text.strip())
        return "\n\n".join([section for section in sections if section]).strip()

    def _render_projected_turn_for_budget(self, turn: Mapping[str, Any]) -> str:
        """Render one turn using the same canonical text NativeHistoryProjector sends."""
        user_text = format_canonical_user_turn_text(
            turn.get("problem_text") or "",
            task_id=str(turn.get("task_id") or "").strip() or None,
            include_turn_ids=True,
        )
        artifacts = turn.get("artifact_summary") or turn.get("tool_artifact_manifest") or ()
        asst_text = format_canonical_assistant_turn_text(
            turn.get("final_answer_text") or "",
            artifacts=artifacts if isinstance(artifacts, (list, tuple)) else (),
            saved_outputs=self.config.saved_outputs,
        )
        return f"{user_text}\n\n{asst_text}"

    def _compact_batch(
        self,
        *,
        previous_synopsis: Dict[str, Any],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
        warm_prefix: Optional[Mapping[str, Any]] = None,
        valid_memory_ids: Optional[Collection[str]] = None,
        timeout_seconds: Optional[float] = None,
        latest_epoch: Optional[Mapping[str, Any]] = None,
    ) -> BatchCompactionOutcome:
        del warm_prefix, timeout_seconds, latest_epoch
        merged_synopsis, trimmed_fields = HeuristicSlidingWindowCompactor._merge_synopsis_with_stats(
            self,
            previous_synopsis,
            turns,
        )
        raw_checkpoint, topic_trimmed = merge_topic_states_heuristic(
            prior_checkpoint,
            turns,
            saved_outputs=self.config.saved_outputs,
        )
        trimmed_fields = set(trimmed_fields) | set(topic_trimmed)
        # Keep model-facing summary and flat synopsis aligned with topic-keyed state so
        # resolved assumptions and cancelled next steps never linger in the prompt.
        topic_summary_md = render_topic_checkpoint_markdown(raw_checkpoint).strip()
        summary_md = topic_summary_md or str(merged_synopsis.get("summary_markdown") or "").strip()
        if raw_checkpoint.topics:
            topic_proj = project_legacy_synopsis(raw_checkpoint)
            merged_synopsis["active_assumptions"] = list(topic_proj.get("active_assumptions") or [])
            merged_synopsis["next_step_intent"] = str(topic_proj.get("next_step_intent") or "")
        raw_checkpoint = raw_checkpoint.model_copy(update={"summary_markdown": summary_md})
        gate1 = verify_checkpoint_gate1(
            raw_checkpoint,
            turns=turns,
            prior_checkpoint=prior_checkpoint,
            valid_memory_ids=valid_memory_ids,
            from_llm=False,
            synopsis=merged_synopsis,
            logger=self.logger,
        )
        if gate1.verified_synopsis is not None:
            merged_synopsis = gate1.verified_synopsis
        if gate1.checkpoint.summary_markdown:
            merged_synopsis["summary_markdown"] = gate1.checkpoint.summary_markdown
        return BatchCompactionOutcome(
            merged_synopsis=merged_synopsis,
            trimmed_fields=trimmed_fields,
            gate1=gate1,
        )

    def _build_epoch_commit_payload(
        self,
        *,
        conversation_id: str,
        thread: Dict[str, Any],
        latest_epoch: Optional[Dict[str, Any]],
        raw_turns_before: List[Dict[str, Any]],
        plan: BatchCompactionPlan,
        outcome: BatchCompactionOutcome,
        previous_synopsis: Dict[str, Any],
        pre_compact_estimated_tokens: int,
        post_compact_estimated_tokens: int,
        remaining_raw_turns: List[Dict[str, Any]],
        trigger: str,
        force: bool,
    ) -> Dict[str, Any]:
        compacted_turns = list(plan.turns_to_compact)
        new_summarized_through = int(compacted_turns[-1]["turn_index"])
        all_turn_indexes = [
            int(turn.get("turn_index") or 0)
            for turn in raw_turns_before
            if turn.get("turn_index")
        ]
        latest_turn_index = max(all_turn_indexes or [new_summarized_through])
        preserved_suffix_start = min(latest_turn_index + 1, new_summarized_through + 1)
        source_turn_ids = [
            str(turn.get("task_id") or "")
            for turn in compacted_turns
            if turn.get("task_id")
        ]
        source_epoch_ids = (
            [latest_epoch.get("context_epoch_id")]
            if isinstance(latest_epoch, dict) and latest_epoch.get("context_epoch_id")
            else []
        )
        rehydration_manifest = {
            "source_turn_range": [1, new_summarized_through],
            "source_turn_ids": source_turn_ids,
            "source_summary_fields": [
                "user_request_summary",
                "assistant_response_summary",
                "context_summary_text",
                "artifact_summary_json",
                "tool_artifact_manifest_json",
            ],
            "source_epoch_ids": source_epoch_ids,
            "artifact_refs": self._artifact_refs(compacted_turns),
            "preserved_suffix_start_turn": preserved_suffix_start,
            "summary_layering": "epoch_rollup; lower-level turn summaries and prior epochs are not overwritten",
            "compaction_reason": plan.reason,
            "batch_turn_count": len(compacted_turns),
        }
        epoch_summary_json = build_context_epoch_delta(
            previous_synopsis or {},
            outcome.merged_synopsis,
            compacted_turns=compacted_turns,
            trimmed_fields=outcome.trimmed_fields,
        )
        if trigger == "manual":
            manual_meta = build_manual_epoch_summary_json(
                outcome.merged_synopsis,
                through_turn_index=new_summarized_through,
            )
            epoch_summary_json["mode"] = manual_meta["mode"]
            epoch_summary_json["summary_list_counts"] = manual_meta["summary_list_counts"]
        now_ts = _utc_now()
        thread_compaction_update = {
            "synopsis_json": outcome.merged_synopsis,
            "synopsis_markdown": outcome.merged_synopsis.get("summary_markdown", ""),
            "summarized_through_turn_index": new_summarized_through,
            "last_token_estimate": post_compact_estimated_tokens,
            "last_compacted_at": now_ts,
            "compaction_version": int(thread.get("compaction_version", 1) or 1) + 1,
            "compactor_type": self.compactor_type,
            "compaction_state": {
                "raw_turn_count": len(remaining_raw_turns),
                "last_mode": "compacted",
                "last_reason": plan.reason,
                "last_batch_size": len(compacted_turns),
                "quality_degraded": outcome.gate1.quality_degraded,
                "warm_compaction_attempted": outcome.warm_compaction_attempted,
                "warm_compaction_used": outcome.warm_compaction_used,
                "warm_compaction_cache_read_tokens": outcome.warm_compaction_cache_read_tokens,
                "blocked_by_unfinished_turn_index": plan.blocked_by_unfinished_turn_index,
            },
        }
        verification_report = {
            **outcome.gate1.diagnostics,
            "warm_compaction_attempted": outcome.warm_compaction_attempted,
            "warm_compaction_used": outcome.warm_compaction_used,
            "warm_compaction_cache_read_tokens": outcome.warm_compaction_cache_read_tokens,
            **outcome.extra_diagnostics,
        }
        payload: Dict[str, Any] = {
            "conversation_id": conversation_id,
            "trigger": trigger,
            "expected_epoch_id": (
                latest_epoch.get("context_epoch_id")
                if isinstance(latest_epoch, dict)
                else None
            ),
            "through_turn_index": new_summarized_through,
            "preserved_suffix_start_turn": preserved_suffix_start,
            "latest_task_id": thread.get("latest_task_id"),
            "summary_json": epoch_summary_json,
            "summary_markdown": outcome.merged_synopsis.get("summary_markdown", ""),
            "rehydration_manifest": rehydration_manifest,
            "source_lengths_before": [
                {
                    "name": "conversation_compaction_candidate",
                    "estimated_tokens": pre_compact_estimated_tokens,
                    "raw_turn_count": len(raw_turns_before),
                }
            ],
            "source_lengths_after": [
                {
                    "name": "conversation_compaction_candidate",
                    "estimated_tokens": post_compact_estimated_tokens,
                    "raw_turn_count": len(remaining_raw_turns),
                }
            ],
            "pre_compact_estimated_tokens": pre_compact_estimated_tokens,
            "post_compact_estimated_tokens": post_compact_estimated_tokens,
            "compactor_type": self.compactor_type,
            "owner_canonical_user_id": thread.get("owner_canonical_user_id"),
            # Clear frozen Layer-2 snapshot atomically so the next turn rebakes cleanly against the new epoch.
            "base_snapshot_sha256": None,
            "base_snapshot_json": None,
            "delta_rev": 0,
            "deltas": [],
            "topic_states": outcome.gate1.checkpoint.model_dump(mode="json"),
            "quality_degraded": outcome.gate1.quality_degraded,
            "verification_report": verification_report,
            "rebake_required": True,
            "rebake_reason": "manual_compaction" if force else "batch_compaction",
            "thread_compaction_update": thread_compaction_update,
            "expected_compacted_task_ids": [
                str(t["task_id"]) for t in plan.turns_to_compact if t.get("task_id")
            ],
        }
        if isinstance(latest_epoch, dict) and latest_epoch.get("context_epoch_id"):
            payload["expected_snapshot_revision"] = int(
                latest_epoch.get("snapshot_revision") or 0
            )
        return payload

    def _artifact_refs(self, turns: List[Dict[str, Any]]) -> List[str]:
        refs: List[str] = []
        for turn in turns:
            for artifact in turn.get("tool_artifact_manifest") or []:
                if not isinstance(artifact, dict):
                    continue
                storage_path = artifact.get("storage_path") or artifact.get("path")
                if storage_path:
                    refs.append(str(storage_path))
        return _dedupe_strings(refs)

    def compact_if_needed(
        self,
        *,
        store: ConversationStore,
        conversation_id: str,
        latest_request_text: str = "",
        exclude_task_id: Optional[str] = None,
        force: bool = False,
        trigger: str = "post_turn",
        warm_prefix: Optional[Mapping[str, Any]] = None,
        valid_memory_ids: Optional[Collection[str]] = None,
        timeout_seconds: Optional[float] = None,
    ) -> CompactionResult:
        thread = store.get_thread(conversation_id)
        if not thread:
            return CompactionResult(compacted=False, token_estimate=0, prompt_context="")

        latest_epoch_getter = getattr(store, "get_latest_context_epoch", None)
        latest_epoch = (
            latest_epoch_getter(conversation_id)
            if callable(latest_epoch_getter)
            else None
        )
        effective_through = max(
            int(thread.get("summarized_through_turn_index", 0) or 0),
            int((latest_epoch or {}).get("through_turn_index", 0) or 0),
        )
        turns = store.get_recent_turns(
            conversation_id,
            include_pending_delivery=False,
            after_turn_index=effective_through,
        )
        turns = [turn for turn in turns if not is_memory_review_turn(turn)]
        all_post_epoch_turns = [
            turn for turn in turns if int(turn.get("turn_index") or 0) > effective_through
        ]
        # Before letting an unfinished earlier turn block compaction permanently,
        # reconcile any stale turns whose tasks are already terminal/archived or cancelled.
        has_unfinished_non_excluded = any(
            (not exclude_task_id or turn.get("task_id") != exclude_task_id)
            and str(turn.get("task_status") or "").strip().lower() not in TERMINAL_HISTORY_TURN_STATUSES
            and not (
                not str(turn.get("task_status") or "").strip()
                and str(turn.get("final_answer_text") or "").strip()
            )
            for turn in all_post_epoch_turns
        )
        reconcile_fn = getattr(store, "reconcile_terminal_turns", None)
        if has_unfinished_non_excluded and callable(reconcile_fn):
            try:
                reconciled_count = int(
                    reconcile_fn(conversation_id, after_turn_index=effective_through) or 0
                )
            except Exception as exc:
                self.logger.warning(
                    "Failed to reconcile stale unfinished turns before compaction; continuing with stored statuses: %s",
                    exc,
                )
                reconciled_count = 0
            if reconciled_count > 0:
                turns = store.get_recent_turns(
                    conversation_id,
                    include_pending_delivery=False,
                    after_turn_index=effective_through,
                )
                turns = [turn for turn in turns if not is_memory_review_turn(turn)]
                all_post_epoch_turns = [
                    turn for turn in turns if int(turn.get("turn_index") or 0) > effective_through
                ]
        # Keep any exclude_task_id turn in the barrier sequence as non-compactable so
        # compaction never skips over an earlier unfinished excluded turn and loses its answer.
        barrier_turns = [
            ({**turn, "task_status": "in_progress"} if exclude_task_id and turn.get("task_id") == exclude_task_id else turn)
            for turn in all_post_epoch_turns
        ]
        raw_turns = [
            turn
            for turn in all_post_epoch_turns
            if not exclude_task_id or turn.get("task_id") != exclude_task_id
        ]
        candidate = self._candidate_prompt_context(
            thread=thread,
            turns=raw_turns,
            latest_request_text=latest_request_text,
        )
        token_estimate = self.estimate_prompt_tokens(candidate)
        synopsis_section = self._render_synopsis_section(thread)
        base_tokens = self.estimate_prompt_tokens(synopsis_section) if synopsis_section else 0

        thresholds = resolve_watermark_thresholds(
            context_window_tokens=self.config.context_window_tokens,
            workload_profile=self.config.workload_profile,
            trigger_ratio=self.config.trigger_ratio,
            target_ratio=self.config.target_ratio,
            min_recent_turns=self.config.min_recent_turns,
            max_recent_turns=self.config.max_recent_turns,
            trigger_turn_count=self.config.trigger_turn_count,
            target_recent_turns=self.config.target_recent_turns,
            max_active_history_tokens=self.config.max_active_history_tokens,
            target_active_history_tokens=self.config.target_active_history_tokens,
            min_batch_turns=self.config.min_batch_turns,
        )
        plan = select_compaction_batch(
            turns=barrier_turns,
            thresholds=thresholds,
            estimate_turn_tokens=lambda turn: self.estimate_prompt_tokens(
                self._render_projected_turn_for_budget(turn)
            ),
            base_tokens=base_tokens,
            force=force,
        )

        if not plan.should_compact:
            store.update_thread_token_estimate(
                conversation_id,
                token_estimate=token_estimate,
                compactor_type=self.compactor_type,
                compaction_state={
                    "raw_turn_count": len(raw_turns),
                    "eligible_turn_count": plan.eligible_turn_count,
                    "blocked_by_unfinished_turn_index": plan.blocked_by_unfinished_turn_index,
                    "last_mode": plan.reason,
                    "trigger_tokens": thresholds.trigger_tokens,
                    "target_tokens": thresholds.target_tokens,
                    "trigger_turns": thresholds.trigger_turns,
                    "target_turns": thresholds.target_turns,
                },
            )
            return CompactionResult(
                compacted=False,
                token_estimate=token_estimate,
                prompt_context=candidate,
                context_epoch_id=(latest_epoch or {}).get("context_epoch_id"),
                through_turn_index=effective_through or None,
                preserved_suffix_start_turn=(latest_epoch or {}).get("preserved_suffix_start_turn"),
                summary_trimmed=False,
                summary_trim_already_warned=bool(thread.get("summary_trim_warned_at")),
            )

        previous_synopsis = thread.get("synopsis_json") or {}
        raw_prior_checkpoint = coerce_topic_checkpoint(
            (latest_epoch or {}).get("topic_states") if isinstance(latest_epoch, Mapping) else None
        )
        fallback_prior_md = str(
            thread.get("synopsis_markdown")
            or (latest_epoch or {}).get("summary_markdown")
            or ""
        ).strip()
        prior_checkpoint = seed_checkpoint_from_flat_synopsis(
            raw_prior_checkpoint,
            previous_synopsis,
            fallback_summary_markdown=fallback_prior_md,
        )
        resolved_memory_ids = valid_memory_ids
        if resolved_memory_ids is None and callable(self.config.load_valid_memory_ids):
            try:
                resolved_memory_ids = set(
                    self.config.load_valid_memory_ids(
                        thread.get("team_id"),
                        thread.get("owner_canonical_user_id"),
                    )
                    or ()
                )
            except Exception as exc:
                self.logger.warning(
                    "Failed to load visible memory IDs for Gate-1 compaction verification; failing closed. "
                    "event=compaction_memory_ids_load_failed conversation_id=%s error=%s",
                    conversation_id,
                    exc,
                )
                resolved_memory_ids = frozenset()
        turns_to_compact = list(plan.turns_to_compact)
        if callable(self.config.pre_compaction_review_hook) and turns_to_compact:
            try:
                self.config.pre_compaction_review_hook(store, thread, turns_to_compact)
            except Exception as exc:
                self.logger.warning(
                    "Pre-compaction memory review hook failed; continuing compaction. "
                    "event=pre_compaction_memory_review_failed conversation_id=%s error=%s",
                    conversation_id,
                    exc,
                )
        effective_timeout = (
            self.config.compaction_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        outcome = self._compact_batch(
            previous_synopsis=previous_synopsis,
            prior_checkpoint=prior_checkpoint,
            turns=turns_to_compact,
            warm_prefix=warm_prefix,
            valid_memory_ids=resolved_memory_ids,
            timeout_seconds=effective_timeout,
            latest_epoch=latest_epoch if isinstance(latest_epoch, Mapping) else None,
        )

        new_summarized_through = int(turns_to_compact[-1]["turn_index"])
        remaining_raw_turns = [
            turn for turn in raw_turns if int(turn.get("turn_index") or 0) > new_summarized_through
        ]
        refreshed_thread_preview = {
            **thread,
            "synopsis_json": outcome.merged_synopsis,
            "synopsis_markdown": outcome.merged_synopsis.get("summary_markdown", ""),
            "summarized_through_turn_index": new_summarized_through,
        }
        refreshed_candidate = self._candidate_prompt_context(
            thread=refreshed_thread_preview,
            turns=remaining_raw_turns,
            latest_request_text=latest_request_text,
        )
        refreshed_tokens = self.estimate_prompt_tokens(refreshed_candidate)

        commit_payload = self._build_epoch_commit_payload(
            conversation_id=conversation_id,
            thread=thread,
            latest_epoch=latest_epoch if isinstance(latest_epoch, dict) else None,
            raw_turns_before=raw_turns,
            plan=plan,
            outcome=outcome,
            previous_synopsis=previous_synopsis,
            pre_compact_estimated_tokens=token_estimate,
            post_compact_estimated_tokens=refreshed_tokens,
            remaining_raw_turns=remaining_raw_turns,
            trigger=trigger,
            force=force,
        )
        try:
            epoch = store.commit_context_epoch(**commit_payload)
        except ContextEpochConflictError as exc:
            self.logger.warning(
                "Skipped conversation compaction commit due to CAS epoch conflict. "
                "event=conversation_compaction_cas_conflict conversation_id=%s error=%s",
                conversation_id,
                exc,
            )
            return CompactionResult(
                compacted=False,
                token_estimate=token_estimate,
                prompt_context=candidate,
                context_epoch_id=(latest_epoch or {}).get("context_epoch_id"),
                through_turn_index=effective_through or None,
                preserved_suffix_start_turn=(latest_epoch or {}).get("preserved_suffix_start_turn"),
                summary_trimmed=False,
                summary_trim_already_warned=bool(thread.get("summary_trim_warned_at")),
            )

        if callable(self.config.post_compaction_dream_hook) and turns_to_compact:
            try:
                self.config.post_compaction_dream_hook(store, thread, turns_to_compact, epoch)
            except Exception as exc:
                self.logger.warning(
                    "Post-compaction Dream consolidation hook failed; compaction result preserved. "
                    "event=post_compaction_dream_failed conversation_id=%s error=%s",
                    conversation_id,
                    exc,
                )

        return CompactionResult(
            compacted=True,
            token_estimate=refreshed_tokens,
            prompt_context=refreshed_candidate,
            context_epoch_id=epoch.get("context_epoch_id"),
            through_turn_index=new_summarized_through,
            preserved_suffix_start_turn=epoch.get("preserved_suffix_start_turn"),
            summary_trimmed=bool(outcome.trimmed_fields),
            summary_trim_already_warned=bool(thread.get("summary_trim_warned_at")),
            quality_degraded=outcome.gate1.quality_degraded,
            topic_count=len(outcome.gate1.checkpoint.topics),
            compacted_turn_count=len(turns_to_compact),
            warm_compaction_attempted=outcome.warm_compaction_attempted,
            warm_compaction_used=outcome.warm_compaction_used,
            warm_compaction_cache_read_tokens=outcome.warm_compaction_cache_read_tokens,
            layer2_rebaked=True,
        )

    def build_prompt_context(
        self,
        *,
        store: ConversationStore,
        conversation_id: str,
        latest_request_text: str,
        exclude_task_id: Optional[str] = None,
    ) -> str:
        return self.compact_if_needed(
            store=store,
            conversation_id=conversation_id,
            latest_request_text=latest_request_text,
            exclude_task_id=exclude_task_id,
        ).prompt_context

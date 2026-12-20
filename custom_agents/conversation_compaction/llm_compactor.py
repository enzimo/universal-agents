from collections.abc import Collection, Mapping
from copy import deepcopy
import json
import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from custom_agents.context_engine.native_history import NativeHistoryConfig, NativeHistoryProjector
from custom_agents.context_engine.topic_state import (
    StructuredTopicCheckpoint,
    TopicCheckpointCitations,
    TopicState,
    coerce_topic_checkpoint,
    merge_topic_states_heuristic,
    normalize_topic_key,
    render_topic_checkpoint_markdown,
)
from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.gate1_verifier import verify_checkpoint_gate1
from custom_agents.conversation_compaction.heuristic_compactor import (
    BatchCompactionOutcome,
    HeuristicSlidingWindowCompactor,
)
from custom_agents.conversation_compaction.synopsis import (
    MAX_SYNOPSIS_LIST_ENTRIES,
    detect_rolling_trimmed_fields,
    normalize_synopsis_lists,
    render_synopsis_markdown,
)
from custom_agents.conversation_summary import strip_redundant_answer_from_context_summary
from custom_agents.person_model_runtime import current_summary_model, new_summary_agent
from custom_agents.prompt_caching import (
    clone_model_with_cache_config,
    clone_model_without_cache_config,
    resolve_upkeep_reasoning_effort,
)
from custom_agents.saved_output_retention import with_deleted_outputs_marked
from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model
from ua_kernel.model_request_options import normalize_model_provider


LLM_COMPACTION_SYSTEM_PROMPT = f"""You compact durable task-oriented conversation history.

Return only structured memory that preserves information needed to continue the
conversation correctly.

Rules:
- Preserve user goals, decisions, constraints, important facts, tool results, artifact references, and open questions.
- Preserve distilled reasoning state such as decision rationales, active assumptions, rejected approaches, open risks, and next-step intent.
- Organize active workstreams into `topics` keyed by concise slug (`topic_key`) and set `active_topic`.
- Cite ONLY authoritative `turn_index`, `task_id`, `attachment_id`, `artifact_manifest_path`, and `memory_id` values present in the source turns. Never fabricate citations or file paths.
- Set `evidence_confirmed=true` on a topic decision only when it is directly backed by an authoritative turn or task citation.
- Keep every list bounded to at most the newest {MAX_SYNOPSIS_LIST_ENTRIES} distinct entries, dropping the oldest items first when a list reaches the cap.
- Remove filler, repetition, and conversational noise.
- Keep the summary faithful to the source turns.
- Prefer concrete facts over generic wording.
- `summary_markdown` must be concise, operator-readable, and focused on the newest goals, decisions, and facts.
"""


class StructuredConversationSynopsis(BaseModel):
    goals: List[str] = Field(default_factory=list)
    decisions: List[str] = Field(default_factory=list)
    rationales: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    active_assumptions: List[str] = Field(default_factory=list)
    important_facts: List[str] = Field(default_factory=list)
    tool_results: List[str] = Field(default_factory=list)
    artifacts: List[str] = Field(default_factory=list)
    rejected_approaches: List[str] = Field(default_factory=list)
    open_risks: List[str] = Field(default_factory=list)
    open_questions: List[str] = Field(default_factory=list)
    current_state: str = ""
    next_step_intent: str = ""
    summary_markdown: str = ""
    active_topic: str = ""
    topics: List[TopicState] = Field(default_factory=list)
    citations: Optional[TopicCheckpointCitations] = None


def _extract_cache_read_tokens(result: Any) -> int:
    metrics = getattr(result, "metrics", None)
    usage = getattr(metrics, "accumulated_usage", None)
    if not isinstance(usage, Mapping):
        return 0
    for key in ("cacheReadInputTokens", "cache_read_input_tokens"):
        val = usage.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    return 0


def _sanitize_warm_prefix_messages(raw_messages: Any) -> list[dict[str, Any]]:
    """Copy only text-only alternating (user, assistant) messages so a tool-free agent stays valid."""

    if not isinstance(raw_messages, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        blocks = msg.get("content")
        if not isinstance(blocks, list):
            continue
        text_blocks = [
            {"text": str(block["text"])}
            for block in blocks
            if isinstance(block, Mapping) and "text" in block and isinstance(block["text"], str)
        ]
        if not text_blocks:
            continue
        if not cleaned and role != "user":
            continue
        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["content"].extend(text_blocks)
        else:
            cleaned.append({"role": role, "content": text_blocks})
    # Warm compaction appends a trailing user prompt, so prefix must end on an assistant turn.
    if cleaned and cleaned[-1]["role"] == "user":
        cleaned.pop()
    return cleaned


class LLMSummarizingConversationCompactor(HeuristicSlidingWindowCompactor):
    compactor_type = "llm_summarizing"

    def __init__(
        self,
        config: ConversationCompactionConfig,
        logger: Optional[logging.Logger] = None,
        summarization_model: Any = None,
    ) -> None:
        super().__init__(config=config, logger=logger)
        self._summarization_model = summarization_model
        if self._summarization_model is not None:
            return
        try:
            self._summarization_model = self._build_model()
        except Exception as exc:
            self.logger.warning(
                "Failed to initialize llm_summarizing compactor model; falling back to heuristic summaries: %s",
                exc,
            )

    def _effective_provider_and_model_id(self) -> tuple[str, str]:
        provider = self.config.compaction_model_provider or self.config.default_model_provider
        model_id = self.config.compaction_model_id or self.config.default_model_id
        return (
            normalize_model_provider(provider),
            str(model_id or "").strip().lower(),
        )

    def _build_model(self) -> Any:
        provider = self.config.compaction_model_provider or self.config.default_model_provider
        model_id = self.config.compaction_model_id or self.config.default_model_id
        upkeep_effort = resolve_upkeep_reasoning_effort(
            self.config.prompt_caching,
            self.config.reasoning_effort,
            provider=provider,
            model_id=model_id,
            default_provider=self.config.default_model_provider,
            default_model_id=self.config.default_model_id,
        )
        return build_strands_model(
            StrandsModelFactoryConfig(
                provider=provider,
                model_id=model_id,
                temperature=self.config.temperature if str(provider).strip().lower() == "litellm" else None,
                reasoning_effort=upkeep_effort,
                context_window_tokens=self.config.context_window_tokens,
                litellm_api_base=self.config.litellm_api_base,
                litellm_api_mode=self.config.litellm_api_mode,
                openai_codex=self.config.openai_codex,
                xai_oauth=self.config.xai_oauth,
                instance_root=self.config.instance_root,
            )
        )

    def _turn_payload(self, turn: Dict[str, Any]) -> Dict[str, Any]:
        final_answer_text = str(turn.get("final_answer_text") or "")
        context_summary_text = strip_redundant_answer_from_context_summary(
            turn.get("context_summary_text") or turn.get("turn_summary_text") or "",
            final_answer_text,
        )
        return {
            "turn_index": turn.get("turn_index"),
            "task_id": turn.get("task_id"),
            "correlation_id": turn.get("correlation_id"),
            "task_status": turn.get("task_status"),
            "problem_text": turn.get("problem_text"),
            "clarification_summary_text": turn.get("clarification_summary_text"),
            "final_answer_text": final_answer_text,
            "execution_history_text": turn.get("execution_history_text"),
            "turn_summary_text": context_summary_text,
            "tool_artifact_manifest": [
                {
                    "artifact_type": artifact.get("artifact_type"),
                    "summary_text": artifact.get("summary_text"),
                    "storage_path": artifact.get("storage_path"),
                }
                # A saved output deleted under the retention policy says so instead of naming its file.
                for artifact in with_deleted_outputs_marked(
                    turn.get("tool_artifact_manifest"), self.config.saved_outputs
                )
            ],
        }

    def _build_markdown_from_output(self, synopsis: Dict[str, Any]) -> str:
        return render_synopsis_markdown(synopsis)

    def _is_warm_prefix_eligible(self, warm_prefix: Optional[Mapping[str, Any]]) -> bool:
        if not self.config.warm_compaction_enabled:
            return False
        if not isinstance(warm_prefix, Mapping) or not warm_prefix.get("cache_enabled"):
            return False
        if not warm_prefix.get("system_prompt"):
            return False
        warm_provider = normalize_model_provider(warm_prefix.get("provider"))
        warm_model_id = str(warm_prefix.get("model_id") or "").strip().lower()
        if not warm_provider or not warm_model_id:
            return False
        comp_provider, comp_model_id = self._effective_provider_and_model_id()
        # If a person's own model is active, match against that model's config when available.
        person_model = current_summary_model()
        if person_model is not None:
            person_cfg = person_model.get_config() if hasattr(person_model, "get_config") else {}
            person_model_id = str((person_cfg or {}).get("model_id") or "").strip().lower()
            if person_model_id and person_model_id != warm_model_id:
                return False
            return True
        return comp_provider == warm_provider and comp_model_id == warm_model_id

    def _build_warm_prefix_messages(
        self,
        *,
        turns: List[Dict[str, Any]],
        warm_prefix: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        supplied = _sanitize_warm_prefix_messages(warm_prefix.get("messages"))
        if supplied:
            return supplied
        projector = NativeHistoryProjector(
            config=NativeHistoryConfig(saved_outputs=self.config.saved_outputs)
        )
        projected: list[dict[str, Any]] = []
        for turn in turns:
            projected.extend(projector._build_turn_pair(turn))
        return projected

    def _checkpoint_from_structured_output(
        self,
        *,
        raw_output: Dict[str, Any],
        capped_synopsis: Dict[str, Any],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
    ) -> StructuredTopicCheckpoint:
        raw_topics = raw_output.get("topics")
        raw_citations = raw_output.get("citations")
        summary_md = str(capped_synopsis.get("summary_markdown") or "").strip()

        if isinstance(raw_topics, list) and raw_topics:
            topic_map: dict[str, Any] = {}
            for item in raw_topics:
                if not isinstance(item, Mapping):
                    continue
                key = normalize_topic_key(item.get("topic_key") or item.get("title") or "")
                topic_copy = dict(item)
                topic_copy["topic_key"] = key
                topic_map[key] = topic_copy
            active_raw = str(raw_output.get("active_topic") or "").strip()
            active_key = normalize_topic_key(active_raw) if active_raw else (
                next(iter(topic_map.keys())) if topic_map else prior_checkpoint.active_topic
            )
            cp = coerce_topic_checkpoint(
                {
                    "active_topic": active_key,
                    "topics": topic_map,
                    "citations": raw_citations or {},
                    "summary_markdown": summary_md,
                }
            )
            if not cp.summary_markdown:
                cp = cp.model_copy(update={"summary_markdown": render_topic_checkpoint_markdown(cp)})
            return cp

        # Model returned only flat synopsis lists: keep deterministic topic states synchronized.
        merged_cp, _topic_trimmed = merge_topic_states_heuristic(
            prior_checkpoint,
            turns,
            saved_outputs=self.config.saved_outputs,
        )
        update_fields: dict[str, Any] = {
            "summary_markdown": summary_md or render_topic_checkpoint_markdown(merged_cp),
        }
        if isinstance(raw_citations, Mapping):
            update_fields["citations"] = TopicCheckpointCitations.model_validate(raw_citations)
        active_raw = str(raw_output.get("active_topic") or "").strip()
        if active_raw:
            update_fields["active_topic"] = normalize_topic_key(active_raw)
        return merged_cp.model_copy(update=update_fields)

    def _finalize_llm_structured_output(
        self,
        *,
        structured_output: StructuredConversationSynopsis,
        bounded_existing: Dict[str, Any],
        existing_trimmed: set[str],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
        valid_memory_ids: Optional[Collection[str]],
        warm_attempted: bool,
        warm_used: bool,
        cache_read_tokens: int,
    ) -> BatchCompactionOutcome:
        raw_synopsis = structured_output.model_dump()
        capped_synopsis, llm_trimmed = normalize_synopsis_lists(
            raw_synopsis,
            max_entries=MAX_SYNOPSIS_LIST_ENTRIES,
        )
        rolling_trimmed = detect_rolling_trimmed_fields(
            bounded_existing,
            capped_synopsis,
            max_entries=MAX_SYNOPSIS_LIST_ENTRIES,
        )
        if (
            not str(capped_synopsis.get("summary_markdown") or "").strip()
            or llm_trimmed
            or existing_trimmed
        ):
            capped_synopsis["summary_markdown"] = self._build_markdown_from_output(capped_synopsis)

        # Strip non-synopsis checkpoint keys before storing into conversation_threads.synopsis_json.
        synopsis_only = {
            k: v for k, v in capped_synopsis.items() if k not in {"active_topic", "topics", "citations"}
        }
        raw_checkpoint = self._checkpoint_from_structured_output(
            raw_output=raw_synopsis,
            capped_synopsis=synopsis_only,
            prior_checkpoint=prior_checkpoint,
            turns=turns,
        )
        gate1 = verify_checkpoint_gate1(
            raw_checkpoint,
            turns=turns,
            prior_checkpoint=prior_checkpoint,
            valid_memory_ids=valid_memory_ids,
            from_llm=True,
            logger=self.logger,
        )
        if gate1.checkpoint.summary_markdown:
            synopsis_only["summary_markdown"] = gate1.checkpoint.summary_markdown

        return BatchCompactionOutcome(
            merged_synopsis=synopsis_only,
            trimmed_fields=existing_trimmed | llm_trimmed | rolling_trimmed,
            gate1=gate1,
            warm_compaction_attempted=warm_attempted,
            warm_compaction_used=warm_used,
            warm_compaction_cache_read_tokens=cache_read_tokens,
        )

    def _run_warm_compaction(
        self,
        *,
        bounded_existing: Dict[str, Any],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
        warm_prefix: Mapping[str, Any],
    ) -> tuple[StructuredConversationSynopsis, int]:
        from strands import Agent
        from strands.agent.conversation_manager.null_conversation_manager import NullConversationManager

        base_model = current_summary_model() or self._summarization_model
        if base_model is None:
            raise RuntimeError("LLM summarization model is not available.")

        cache_config = warm_prefix.get("cache_config")
        warm_model = (
            clone_model_with_cache_config(base_model, cache_config)
            if cache_config is not None
            else clone_model_without_cache_config(base_model)
        )
        copied_system_prompt = deepcopy(warm_prefix["system_prompt"])
        prefix_messages = self._build_warm_prefix_messages(turns=turns, warm_prefix=warm_prefix)

        turn_refs = [
            {
                "turn_index": turn.get("turn_index"),
                "task_id": turn.get("task_id"),
                "artifact_paths": [
                    str(a.get("storage_path") or a.get("path"))
                    for a in with_deleted_outputs_marked(
                        turn.get("tool_artifact_manifest"), self.config.saved_outputs
                    )
                    if isinstance(a, Mapping) and (a.get("storage_path") or a.get("path"))
                ],
            }
            for turn in turns
        ]
        warm_prompt = (
            f"{LLM_COMPACTION_SYSTEM_PROMPT}\n\n"
            "Compact the preceding conversation turns into a durable structured checkpoint.\n"
            f"Authoritative turn references for this batch:\n{json.dumps(turn_refs, ensure_ascii=True, indent=2)}\n\n"
            f"Existing synopsis JSON:\n{json.dumps(bounded_existing, ensure_ascii=True, indent=2)}\n\n"
            f"Existing topic checkpoint JSON:\n{json.dumps(prior_checkpoint.model_dump(mode='json'), ensure_ascii=True, indent=2)}"
        )
        # Fresh tool-free agent: never mutates any live turn's Strands agent or messages.
        warm_agent = Agent(
            model=warm_model,
            tools=[],
            system_prompt=copied_system_prompt,
            messages=prefix_messages,
            conversation_manager=NullConversationManager(),
            callback_handler=None,
        )
        result = warm_agent(warm_prompt, structured_output_model=StructuredConversationSynopsis)
        structured_output = result.structured_output
        if structured_output is None:
            raise RuntimeError("Warm LLM compactor did not return structured output.")
        return structured_output, _extract_cache_read_tokens(result)

    def _run_cold_compaction(
        self,
        *,
        bounded_existing: Dict[str, Any],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
    ) -> StructuredConversationSynopsis:
        if self._summarization_model is None and current_summary_model() is None:
            raise RuntimeError("LLM summarization model is not available.")

        prompt = (
            "Update the durable conversation synopsis and structured topic checkpoint.\n\n"
            f"Existing synopsis JSON:\n{json.dumps(bounded_existing, ensure_ascii=True, indent=2)}\n\n"
            f"New turn block JSON:\n{json.dumps([self._turn_payload(turn) for turn in turns], ensure_ascii=True, indent=2)}\n\n"
            f"Existing topic checkpoint JSON:\n{json.dumps(prior_checkpoint.model_dump(mode='json'), ensure_ascii=True, indent=2)}"
        )
        summarizer = new_summary_agent(
            self._summarization_model, system_prompt=LLM_COMPACTION_SYSTEM_PROMPT
        )
        result = summarizer(prompt, structured_output_model=StructuredConversationSynopsis)
        structured_output = result.structured_output
        if structured_output is None:
            raise RuntimeError("LLM compactor did not return structured output.")
        return structured_output

    def _compact_batch(
        self,
        *,
        previous_synopsis: Dict[str, Any],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
        warm_prefix: Optional[Mapping[str, Any]] = None,
        valid_memory_ids: Optional[Collection[str]] = None,
    ) -> BatchCompactionOutcome:
        bounded_existing, existing_trimmed = normalize_synopsis_lists(
            previous_synopsis or {},
            max_entries=MAX_SYNOPSIS_LIST_ENTRIES,
        )
        if existing_trimmed:
            bounded_existing["summary_markdown"] = self._build_markdown_from_output(
                bounded_existing
            )

        warm_attempted = False
        if self._is_warm_prefix_eligible(warm_prefix):
            warm_attempted = True
            try:
                assert warm_prefix is not None
                structured_output, cache_read_tokens = self._run_warm_compaction(
                    bounded_existing=bounded_existing,
                    prior_checkpoint=prior_checkpoint,
                    turns=turns,
                    warm_prefix=warm_prefix,
                )
                return self._finalize_llm_structured_output(
                    structured_output=structured_output,
                    bounded_existing=bounded_existing,
                    existing_trimmed=existing_trimmed,
                    prior_checkpoint=prior_checkpoint,
                    turns=turns,
                    valid_memory_ids=valid_memory_ids,
                    warm_attempted=True,
                    warm_used=True,
                    cache_read_tokens=cache_read_tokens,
                )
            except Exception as exc:
                self.logger.warning(
                    "Prefix-matched warm compaction failed; falling back to cold LLM compaction. "
                    "event=warm_compaction_failed_fallback_cold error=%s",
                    exc,
                )

        try:
            structured_output = self._run_cold_compaction(
                bounded_existing=bounded_existing,
                prior_checkpoint=prior_checkpoint,
                turns=turns,
            )
            return self._finalize_llm_structured_output(
                structured_output=structured_output,
                bounded_existing=bounded_existing,
                existing_trimmed=existing_trimmed,
                prior_checkpoint=prior_checkpoint,
                turns=turns,
                valid_memory_ids=valid_memory_ids,
                warm_attempted=warm_attempted,
                warm_used=False,
                cache_read_tokens=0,
            )
        except Exception as exc:
            self.logger.warning(
                "LLM-backed conversation compaction failed; falling back to heuristic checkpoint merge. "
                "event=llm_compaction_failed_fallback_heuristic error=%s",
                exc,
            )
            fallback = super()._compact_batch(
                previous_synopsis=previous_synopsis,
                prior_checkpoint=prior_checkpoint,
                turns=turns,
                warm_prefix=None,
                valid_memory_ids=valid_memory_ids,
            )
            return BatchCompactionOutcome(
                merged_synopsis=fallback.merged_synopsis,
                trimmed_fields=fallback.trimmed_fields,
                gate1=fallback.gate1,
                warm_compaction_attempted=warm_attempted,
                warm_compaction_used=False,
                warm_compaction_cache_read_tokens=0,
                extra_diagnostics={"llm_fallback_to_heuristic": True},
            )

    def _merge_synopsis_with_stats(
        self,
        existing: Dict[str, Any],
        turns: List[Dict[str, Any]],
    ) -> tuple[Dict[str, Any], set[str]]:
        outcome = self._compact_batch(
            previous_synopsis=existing,
            prior_checkpoint=StructuredTopicCheckpoint(),
            turns=turns,
        )
        return outcome.merged_synopsis, outcome.trimmed_fields

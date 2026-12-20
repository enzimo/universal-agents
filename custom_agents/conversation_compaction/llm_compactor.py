import json
import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.heuristic_compactor import HeuristicSlidingWindowCompactor
from custom_agents.conversation_compaction.synopsis import (
    MAX_SYNOPSIS_LIST_ENTRIES,
    detect_rolling_trimmed_fields,
    normalize_synopsis_lists,
    render_synopsis_markdown,
)
from custom_agents.conversation_summary import strip_redundant_answer_from_context_summary
from custom_agents.prompt_caching import resolve_upkeep_reasoning_effort
from custom_agents.saved_output_retention import with_deleted_outputs_marked
from custom_agents.person_model_runtime import new_summary_agent
from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model


LLM_COMPACTION_SYSTEM_PROMPT = f"""You compact durable task-oriented conversation history.

Return only structured memory that preserves information needed to continue the
conversation correctly.

Rules:
- Preserve user goals, decisions, constraints, important facts, tool results, artifact references, and open questions.
- Preserve distilled reasoning state such as decision rationales, active assumptions, rejected approaches, open risks, and next-step intent.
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

    def _generate_synopsis_with_llm(
        self,
        existing_synopsis: Dict[str, Any],
        turns: List[Dict[str, Any]],
    ) -> tuple[Dict[str, Any], set[str]]:
        if self._summarization_model is None:
            raise RuntimeError("LLM summarization model is not available.")

        bounded_existing, existing_trimmed = normalize_synopsis_lists(
            existing_synopsis or {},
            max_entries=MAX_SYNOPSIS_LIST_ENTRIES,
        )
        if existing_trimmed:
            bounded_existing["summary_markdown"] = self._build_markdown_from_output(
                bounded_existing
            )
        prompt = (
            "Update the durable conversation synopsis.\n\n"
            f"Existing synopsis JSON:\n{json.dumps(bounded_existing, ensure_ascii=True, indent=2)}\n\n"
            f"New turn block JSON:\n{json.dumps([self._turn_payload(turn) for turn in turns], ensure_ascii=True, indent=2)}"
        )
        summarizer = new_summary_agent(
            self._summarization_model, system_prompt=LLM_COMPACTION_SYSTEM_PROMPT
        )
        result = summarizer(prompt, structured_output_model=StructuredConversationSynopsis)
        structured_output = result.structured_output
        if structured_output is None:
            raise RuntimeError("LLM compactor did not return structured output.")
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
        return capped_synopsis, existing_trimmed | llm_trimmed | rolling_trimmed

    def _merge_synopsis_with_stats(
        self,
        existing: Dict[str, Any],
        turns: List[Dict[str, Any]],
    ) -> tuple[Dict[str, Any], set[str]]:
        try:
            return self._generate_synopsis_with_llm(existing, turns)
        except Exception as exc:
            self.logger.warning(
                "LLM-backed conversation compaction failed; falling back to heuristic synopsis merge: %s",
                exc,
            )
            return super()._merge_synopsis_with_stats(existing, turns)

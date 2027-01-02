import asyncio
from collections.abc import AsyncGenerator, Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
import contextvars
from copy import deepcopy
import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from strands.types.exceptions import ModelThrottledException

from custom_agents.context_engine.topic_state import (
    MAX_DECISIONS_PER_TOPIC,
    MAX_ITEMS_PER_TOPIC_LIST,
    MAX_TOPICS_PER_CHECKPOINT,
    StructuredTopicCheckpoint,
    TopicCheckpointCitations,
    TopicState,
    apply_flat_synopsis_to_active_topic,
    coerce_topic_checkpoint,
    merge_topic_states_heuristic,
    normalize_topic_key,
    render_topic_checkpoint_markdown,
)
from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.gate1_verifier import (
    Gate1VerificationResult,
    verify_checkpoint_gate1,
)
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
    build_upkeep_strands_model,
    clone_model_with_cache_config,
    clone_model_without_cache_config,
    resolve_upkeep_reasoning_effort,
    stream_with_ttl_fallback,
    sync_learned_model_state,
    warm_compaction_cache_config,
)
from custom_agents.saved_output_retention import with_deleted_outputs_marked
from custom_agents.strands_model_factory import (
    StrandsModelFactoryConfig,
    build_strands_model,
)
from ua_kernel.model_request_options import normalize_model_provider
from ua_kernel.provider_errors import classify_provider_error, iter_exception_chain


LLM_COMPACTION_SYSTEM_PROMPT = f"""You compact durable task-oriented conversation history.

Return only structured memory that preserves information needed to continue the
conversation correctly.

Rules:
- Preserve user goals, decisions, constraints, important facts, tool results, artifact references, and open questions.
- Preserve distilled reasoning state such as decision rationales, active assumptions, rejected approaches, open risks, and next-step intent.
- Organize active workstreams into `topics` keyed by concise slug (`topic_key`) and set `active_topic`.
- Return only topics added or updated in this batch; omitted prior topics are kept automatically, and setting `status="closed"` removes a retired topic.
- When entries under `general` belong to a named topic, move them into that named topic and return `general` with only what remains, or set its `status` to `"closed"`.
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


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)
_COLD_COMPACTION_TRANSIENT_RETRY_BACKOFF_SECONDS = 1.5
_COLD_COMPACTION_TRANSIENT_RETRY_MIN_REMAINING_SECONDS = 0.5


class _WarmCompactionToolAttemptError(RuntimeError):
    """Raised when the model attempts a tool call during warm compaction (tools are never executed)."""


class _WarmCompactionTruncatedError(RuntimeError):
    """Raised when warm compaction stops at max_tokens before finishing its JSON response."""


def _is_transient_cold_compaction_error(exc: BaseException) -> bool:
    """Return whether a cold LLM compaction failure is a transient overload or connectivity error."""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return False
    classification = classify_provider_error(exc)
    if classification.model_key or classification.key_rejected:
        return False
    if classification.overload or classification.connectivity:
        return True
    return any(isinstance(item, ModelThrottledException) for item in iter_exception_chain(exc))


def _cold_compaction_retry_backoff(remaining_seconds: Optional[float]) -> Optional[float]:
    """Return bounded backoff seconds for one cold-compaction retry, or None if deadline budget is too tight."""
    if remaining_seconds is None:
        return _COLD_COMPACTION_TRANSIENT_RETRY_BACKOFF_SECONDS
    if remaining_seconds <= _COLD_COMPACTION_TRANSIENT_RETRY_MIN_REMAINING_SECONDS:
        return None
    return min(
        _COLD_COMPACTION_TRANSIENT_RETRY_BACKOFF_SECONDS,
        max(0.0, remaining_seconds * 0.25),
    )


def _sleep_for_retry(seconds: float) -> None:
    time.sleep(seconds)


def _parse_json_synopsis(raw_text: str) -> StructuredConversationSynopsis:
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        raise RuntimeError("Warm LLM compactor returned empty text.")
    fenced = _JSON_FENCE_RE.search(cleaned)
    candidate = fenced.group(1) if fenced else cleaned
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, dict):
        raise RuntimeError("Warm LLM compactor JSON response must be an object.")
    return StructuredConversationSynopsis.model_validate(parsed)


def _run_coroutine_sync(coro: Any) -> Any:
    """Run ``coro`` synchronously while preserving all ContextVars (person identity, agent ref)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


async def _collect_warm_stream_json(
    *,
    model: Any,
    messages: list[dict[str, Any]],
    tool_specs: Optional[list[dict[str, Any]]],
    system_prompt: Optional[str],
    system_prompt_content: Optional[list[dict[str, Any]]],
    timeout_seconds: Optional[float],
    provider: str = "",
    model_id: str = "",
    cache_config: Any = None,
) -> tuple[StructuredConversationSynopsis, int]:
    """Stream one prefix-matched warm compaction turn without executing any tool calls."""

    async def _call_stream(active_cfg: Any) -> AsyncGenerator[Any, None]:
        scoped_model = (
            clone_model_with_cache_config(model, active_cfg)
            if active_cfg is not None
            else clone_model_without_cache_config(model)
        )
        stream_kwargs: dict[str, Any] = {
            "messages": messages,
            "tool_specs": tool_specs,
            "system_prompt": system_prompt,
        }
        if system_prompt_content is not None:
            stream_kwargs["system_prompt_content"] = system_prompt_content
        try:
            async for event in scoped_model.stream(**stream_kwargs):
                yield event
        finally:
            sync_learned_model_state(scoped_model, model)

    async def _consume() -> tuple[str, int]:
        text_parts: list[str] = []
        cache_read_tokens = 0
        event_stream = (
            stream_with_ttl_fallback(
                _call_stream,
                provider=provider,
                model_id=model_id,
                cache_config=cache_config,
            )
            if cache_config is not None
            else _call_stream(None)
        )
        async for event in event_stream:
            if not isinstance(event, Mapping):
                continue
            start = event.get("contentBlockStart")
            if isinstance(start, Mapping):
                inner_start = start.get("start")
                if isinstance(inner_start, Mapping) and inner_start.get("toolUse"):
                    raise _WarmCompactionToolAttemptError(
                        "Warm compaction model attempted a tool call; aborting without executing tools."
                    )
            delta = event.get("contentBlockDelta")
            if isinstance(delta, Mapping):
                inner_delta = delta.get("delta")
                if isinstance(inner_delta, Mapping):
                    if inner_delta.get("toolUse"):
                        raise _WarmCompactionToolAttemptError(
                            "Warm compaction model emitted toolUse delta; aborting without executing tools."
                        )
                    if isinstance(inner_delta.get("text"), str):
                        text_parts.append(inner_delta["text"])
            stop = event.get("messageStop")
            if isinstance(stop, Mapping):
                stop_reason = stop.get("stopReason")
                if stop_reason == "tool_use":
                    raise _WarmCompactionToolAttemptError(
                        "Warm compaction model stopped with tool_use; aborting without executing tools."
                    )
                if stop_reason == "max_tokens":
                    raise _WarmCompactionTruncatedError(
                        "Warm compaction response was truncated at max_tokens before finishing JSON output."
                    )
            metadata = event.get("metadata")
            if isinstance(metadata, Mapping):
                usage = metadata.get("usage")
                if isinstance(usage, Mapping):
                    for key in ("cacheReadInputTokens", "cache_read_input_tokens"):
                        val = usage.get(key)
                        if isinstance(val, (int, float)) and val > 0:
                            cache_read_tokens = max(cache_read_tokens, int(val))
        return "".join(text_parts), cache_read_tokens

    if timeout_seconds is not None and timeout_seconds > 0:
        raw_text, cache_read_tokens = await asyncio.wait_for(_consume(), timeout=timeout_seconds)
    else:
        raw_text, cache_read_tokens = await _consume()
    return _parse_json_synopsis(raw_text), cache_read_tokens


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
        self._has_injected_model: bool = summarization_model is not None
        self._warm_models_lock = threading.Lock()
        self._warm_models_by_effort: dict[Optional[str], Any] = {}
        provider = self.config.compaction_model_provider or self.config.default_model_provider
        model_id = self.config.compaction_model_id or self.config.default_model_id
        if self._summarization_model is not None:
            self._compaction_reasoning_effort: Optional[str] = (
                str(self.config.reasoning_effort or "").strip().lower() or None
            )
            return
        upkeep_effort = resolve_upkeep_reasoning_effort(
            self.config.prompt_caching,
            self.config.reasoning_effort,
            provider=provider,
            model_id=model_id,
            default_provider=self.config.default_model_provider,
            default_model_id=self.config.default_model_id,
        )
        self._compaction_reasoning_effort = str(upkeep_effort or "").strip().lower() or None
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
        return build_upkeep_strands_model(
            upkeep_provider=self.config.compaction_model_provider,
            upkeep_model_id=self.config.compaction_model_id,
            default_provider=self.config.default_model_provider,
            default_model_id=self.config.default_model_id,
            prompt_caching=self.config.prompt_caching,
            reasoning_effort=self.config.reasoning_effort,
            temperature=self.config.temperature,
            context_window_tokens=self.config.context_window_tokens,
            litellm_api_base=self.config.litellm_api_base,
            litellm_api_mode=self.config.litellm_api_mode,
            openai_codex=self.config.openai_codex,
            xai_oauth=self.config.xai_oauth,
            instance_root=self.config.instance_root,
        )

    def _build_warm_model(self, *, reasoning_effort: Optional[str]) -> Any:
        """Build a warm-compaction model matching the live turn's reasoning effort so cached prefixes match."""
        provider = str(
            self.config.compaction_model_provider or self.config.default_model_provider or ""
        ).strip()
        model_id = str(
            self.config.compaction_model_id or self.config.default_model_id or ""
        ).strip()
        if not provider or not model_id:
            raise ValueError("Warm compaction model selection requires a provider and model_id.")
        return build_strands_model(
            StrandsModelFactoryConfig(
                provider=provider,
                model_id=model_id,
                temperature=self.config.temperature if provider.lower() == "litellm" else None,
                reasoning_effort=reasoning_effort,
                context_window_tokens=self.config.context_window_tokens,
                litellm_api_base=self.config.litellm_api_base,
                litellm_api_mode=self.config.litellm_api_mode,
                openai_codex=self.config.openai_codex,
                xai_oauth=self.config.xai_oauth,
                instance_root=self.config.instance_root,
            )
        )

    def _warm_model_for_prefix(self, warm_prefix: Mapping[str, Any]) -> Any:
        """Select or cache the model used for prefix-matched warm compaction."""
        person_model = current_summary_model()
        if person_model is not None:
            return person_model
        if self._has_injected_model:
            return self._summarization_model
        warm_effort = str(warm_prefix.get("reasoning_effort") or "").strip().lower() or None
        if warm_effort == self._compaction_reasoning_effort and self._summarization_model is not None:
            return self._summarization_model
        with self._warm_models_lock:
            cached = self._warm_models_by_effort.get(warm_effort)
            if cached is not None:
                return cached
        built = self._build_warm_model(reasoning_effort=warm_effort)
        with self._warm_models_lock:
            self._warm_models_by_effort.setdefault(warm_effort, built)
            return self._warm_models_by_effort[warm_effort]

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

    def _is_warm_prefix_eligible(
        self,
        warm_prefix: Optional[Mapping[str, Any]],
        *,
        turns: List[Dict[str, Any]],
        latest_epoch: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        if not self.config.warm_compaction_enabled:
            return False
        if not isinstance(warm_prefix, Mapping) or not warm_prefix.get("cache_enabled"):
            return False
        if isinstance(latest_epoch, Mapping):
            # Mid-turn memory deletions or epoch invalidations mark rebake_required and bump
            # snapshot_revision; refuse warm compaction so deleted facts cannot leak into summaries.
            if bool(latest_epoch.get("rebake_required")):
                return False
            warm_rev = warm_prefix.get("snapshot_revision")
            if warm_rev is not None:
                epoch_rev = int(latest_epoch.get("snapshot_revision") or 0)
                if int(warm_rev) != epoch_rev:
                    return False
            warm_sha = str(warm_prefix.get("base_snapshot_sha256") or "").strip()
            if warm_sha:
                epoch_sha = str(latest_epoch.get("base_snapshot_sha256") or "").strip()
                if epoch_sha != warm_sha:
                    return False
        has_system = bool(warm_prefix.get("system_prompt") or warm_prefix.get("system_prompt_content"))
        raw_messages = warm_prefix.get("messages")
        if not has_system or not isinstance(raw_messages, list) or not raw_messages:
            return False
        # Every turn in the batch being compacted must have been present in the live request messages;
        # otherwise fall back to cold compaction so no unseen turn is ever marked summarized.
        raw_included = warm_prefix.get("included_task_ids")
        if not raw_included:
            return False
        included_ids = {str(tid).strip() for tid in raw_included if str(tid).strip()}
        required_ids = {str(t.get("task_id") or "").strip() for t in turns if str(t.get("task_id") or "").strip()}
        if not required_ids or not required_ids.issubset(included_ids):
            return False
        warm_provider = normalize_model_provider(warm_prefix.get("provider"))
        warm_model_id = str(warm_prefix.get("model_id") or "").strip().lower()
        if not warm_provider or not warm_model_id:
            return False
        warm_effort = str(warm_prefix.get("reasoning_effort") or "").strip().lower() or None
        comp_provider, comp_model_id = self._effective_provider_and_model_id()
        # If a person's own model is active, match against that model's config when available.
        person_model = current_summary_model()
        if person_model is not None:
            person_cfg = person_model.get_config() if hasattr(person_model, "get_config") else {}
            person_model_id = str((person_cfg or {}).get("model_id") or "").strip().lower()
            if person_model_id and person_model_id != warm_model_id:
                return False
            return True
        if self._has_injected_model:
            if warm_effort != self._compaction_reasoning_effort:
                return False
            return comp_provider == warm_provider and comp_model_id == warm_model_id
        if self._summarization_model is None:
            return False
        return comp_provider == warm_provider and comp_model_id == warm_model_id

    def _build_warm_prefix_messages(
        self,
        *,
        warm_prefix: Mapping[str, Any],
        warm_prompt: str,
    ) -> list[dict[str, Any]]:
        """Preserve the live request's exact leading messages byte-for-byte, then append the JSON prompt."""
        raw_live = warm_prefix.get("messages")
        if not isinstance(raw_live, list) or not raw_live:
            raise RuntimeError("Warm compaction requires the live turn's leading messages.")
        messages: list[dict[str, Any]] = [
            {k: deepcopy(v) for k, v in msg.items() if k != "tracking_id"}
            for msg in raw_live
            if isinstance(msg, Mapping)
        ]
        if not messages:
            raise RuntimeError("Warm compaction live message prefix is empty.")
        # Keep alternating roles valid without modifying any earlier live message.
        if str(messages[-1].get("role") or "").strip().lower() == "user":
            reply_text = str(warm_prefix.get("assistant_reply_text") or "").strip() or "[Turn completed]"
            messages.append({"role": "assistant", "content": [{"text": reply_text}]})
        messages.append({"role": "user", "content": [{"text": warm_prompt}]})
        return messages

    @staticmethod
    def _union_citations(
        prior: TopicCheckpointCitations,
        incoming: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        inc_model = (
            TopicCheckpointCitations.model_validate(incoming)
            if isinstance(incoming, Mapping)
            else TopicCheckpointCitations()
        )
        return {
            "turn_indexes": sorted(set(prior.turn_indexes) | set(inc_model.turn_indexes)),
            "task_ids": sorted(set(prior.task_ids) | set(inc_model.task_ids)),
            "attachment_ids": sorted(set(prior.attachment_ids) | set(inc_model.attachment_ids)),
            "artifact_manifest_paths": sorted(
                set(prior.artifact_manifest_paths) | set(inc_model.artifact_manifest_paths)
            ),
            "memory_ids": sorted(set(prior.memory_ids) | set(inc_model.memory_ids)),
        }

    def _checkpoint_from_structured_output(
        self,
        *,
        raw_output: Dict[str, Any],
        capped_synopsis: Dict[str, Any],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
        had_persisted_topic_states: bool = False,
    ) -> tuple[StructuredTopicCheckpoint, set[str]]:
        raw_topics = raw_output.get("topics")
        raw_citations = raw_output.get("citations")
        summary_md = str(capped_synopsis.get("summary_markdown") or "").strip()
        merged_citations = self._union_citations(prior_checkpoint.citations, raw_citations)
        topic_trimmed: set[str] = set()

        if isinstance(raw_topics, list) and raw_topics:
            # Start from all existing topics so untouched topics are never silently dropped.
            topic_map: dict[str, Any] = {
                key: state.model_dump(mode="json")
                for key, state in prior_checkpoint.topics.items()
            }
            latest_batch_turn = max((int(t.get("turn_index") or 0) for t in turns), default=0)
            _TOPIC_LIST_FIELDS = (
                "goals",
                "rationales",
                "constraints",
                "active_assumptions",
                "resolved_assumptions",
                "unconfirmed_changes",
                "important_facts",
                "tool_results",
                "rejected_approaches",
                "open_risks",
                "open_questions",
                "pending_user_asks",
                "cancelled_items",
                "artifacts",
            )
            for item in raw_topics:
                if not isinstance(item, Mapping):
                    continue
                key = normalize_topic_key(item.get("topic_key") or item.get("title") or "")
                status = str(item.get("status") or "active").strip().lower()
                if status == "closed":
                    topic_map.pop(key, None)
                    continue
                topic_copy = dict(item)
                topic_copy["topic_key"] = key
                if not int(topic_copy.get("last_turn_index") or 0) and latest_batch_turn > 0:
                    topic_copy["last_turn_index"] = latest_batch_turn
                for list_field in _TOPIC_LIST_FIELDS:
                    raw_list = topic_copy.get(list_field)
                    if isinstance(raw_list, list) and len(raw_list) > MAX_ITEMS_PER_TOPIC_LIST:
                        topic_trimmed.add(f"topic.{list_field}")
                raw_decisions = topic_copy.get("decisions")
                if isinstance(raw_decisions, list) and len(raw_decisions) > MAX_DECISIONS_PER_TOPIC:
                    topic_trimmed.add("topic.decisions")
                topic_map[key] = topic_copy

            active_raw = str(raw_output.get("active_topic") or "").strip()
            active_key = (
                normalize_topic_key(active_raw)
                if active_raw
                else (
                    prior_checkpoint.active_topic
                    if prior_checkpoint.active_topic in topic_map
                    else (next(iter(topic_map.keys())) if topic_map else prior_checkpoint.active_topic)
                )
            )
            if len(topic_map) > MAX_TOPICS_PER_CHECKPOINT:
                topic_trimmed.add("topics")
                ordered_keys = sorted(
                    topic_map.keys(),
                    key=lambda k: (
                        k != active_key,
                        -int(topic_map[k].get("last_turn_index") or 0),
                        k,
                    ),
                )
                topic_map = {k: topic_map[k] for k in ordered_keys[:MAX_TOPICS_PER_CHECKPOINT]}

            cp = coerce_topic_checkpoint(
                {
                    "active_topic": active_key,
                    "topics": topic_map,
                    "citations": merged_citations,
                    "summary_markdown": summary_md,
                }
            )
            if not cp.summary_markdown:
                cp = cp.model_copy(update={"summary_markdown": render_topic_checkpoint_markdown(cp)})
            return cp, topic_trimmed

        # Model returned only flat synopsis lists: merge raw turns into existing topic state
        # and apply filled-in flat fields onto the active topic (or migrated 'general').
        merged_cp, heuristic_topic_trimmed = merge_topic_states_heuristic(
            prior_checkpoint,
            turns,
            saved_outputs=self.config.saved_outputs,
        )
        if had_persisted_topic_states:
            topic_trimmed |= set(heuristic_topic_trimmed or ())
        latest_batch_turn = max((int(t.get("turn_index") or 0) for t in turns), default=0)
        active_raw = str(raw_output.get("active_topic") or "").strip()
        merged_cp = apply_flat_synopsis_to_active_topic(
            merged_cp,
            capped_synopsis,
            preferred_active_topic=active_raw,
            fallback_summary_markdown=summary_md,
            last_turn_index=latest_batch_turn,
        )
        update_fields: dict[str, Any] = {
            "summary_markdown": summary_md or render_topic_checkpoint_markdown(merged_cp),
            "citations": TopicCheckpointCitations.model_validate(
                self._union_citations(merged_cp.citations, raw_citations)
            ),
        }
        return merged_cp.model_copy(update=update_fields), topic_trimmed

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
        had_persisted_topic_states: bool = False,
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
        raw_checkpoint, topic_trimmed = self._checkpoint_from_structured_output(
            raw_output=raw_synopsis,
            capped_synopsis=synopsis_only,
            prior_checkpoint=prior_checkpoint,
            turns=turns,
            had_persisted_topic_states=had_persisted_topic_states,
        )
        gate1 = verify_checkpoint_gate1(
            raw_checkpoint,
            turns=turns,
            prior_checkpoint=prior_checkpoint,
            valid_memory_ids=valid_memory_ids,
            from_llm=True,
            synopsis=synopsis_only,
            logger=self.logger,
        )
        if gate1.verified_synopsis is not None:
            synopsis_only = gate1.verified_synopsis
        # Always render summary_markdown deterministically from the merged, verified topic
        # checkpoint so untouched older topics remain visible in the prompt's epoch summary.
        canonical_markdown = render_topic_checkpoint_markdown(gate1.checkpoint).strip()
        if canonical_markdown:
            gate1 = Gate1VerificationResult(
                checkpoint=gate1.checkpoint.model_copy(
                    update={"summary_markdown": canonical_markdown}
                ),
                quality_degraded=gate1.quality_degraded,
                stripped_citations=gate1.stripped_citations,
                verified_decision_count=gate1.verified_decision_count,
                verified_artifact_count=gate1.verified_artifact_count,
                diagnostics=gate1.diagnostics,
                verified_synopsis=gate1.verified_synopsis,
            )
            synopsis_only["summary_markdown"] = canonical_markdown
        elif gate1.checkpoint.summary_markdown:
            synopsis_only["summary_markdown"] = gate1.checkpoint.summary_markdown

        return BatchCompactionOutcome(
            merged_synopsis=synopsis_only,
            trimmed_fields=existing_trimmed | llm_trimmed | rolling_trimmed | topic_trimmed,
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
        timeout_seconds: Optional[float] = None,
    ) -> tuple[StructuredConversationSynopsis, int]:
        base_model = self._warm_model_for_prefix(warm_prefix)
        if base_model is None:
            raise RuntimeError("LLM summarization model is not available.")

        cache_config = warm_compaction_cache_config(
            warm_prefix.get("cache_config"),
            model=base_model,
        )
        raw_sys_str = warm_prefix.get("system_prompt")
        raw_sys_blocks = warm_prefix.get("system_prompt_content")
        # Mirror Strands' split_system_prompt so both string-only providers (OpenAI)
        # and block-list providers (Anthropic, Bedrock, LiteLLM) receive the exact same
        # Layer-1 + Layer-2 system prompt as the live turn.
        if isinstance(raw_sys_blocks, list):
            sys_blocks: Optional[list[dict[str, Any]]] = deepcopy(raw_sys_blocks)
            if isinstance(raw_sys_str, str) and raw_sys_str:
                sys_str: Optional[str] = raw_sys_str
            else:
                text_parts = [
                    b["text"]
                    for b in sys_blocks
                    if isinstance(b, Mapping) and isinstance(b.get("text"), str)
                ]
                sys_str = "\n".join(text_parts) if text_parts else None
        elif isinstance(raw_sys_str, list):
            sys_blocks = deepcopy(raw_sys_str)
            text_parts = [
                b["text"]
                for b in sys_blocks
                if isinstance(b, Mapping) and isinstance(b.get("text"), str)
            ]
            sys_str = "\n".join(text_parts) if text_parts else None
        elif isinstance(raw_sys_str, str):
            sys_str = raw_sys_str
            sys_blocks = [{"text": raw_sys_str}]
        else:
            sys_str = None
            sys_blocks = None
        copied_tool_specs = (
            deepcopy(list(warm_prefix["tool_specs"]))
            if isinstance(warm_prefix.get("tool_specs"), list)
            else None
        )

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
        turn_indexes = [int(t.get("turn_index") or 0) for t in turns if t.get("turn_index") is not None]
        min_turn = min(turn_indexes) if turn_indexes else 1
        max_turn = max(turn_indexes) if turn_indexes else 1
        warm_prompt = (
            "COMPACTION REQUEST — DO NOT CALL ANY TOOL.\n"
            f"{LLM_COMPACTION_SYSTEM_PROMPT}\n"
            f"SCOPE: Summarize ONLY the listed batch turns (turns {min_turn} through {max_turn}). "
            f"Do NOT summarize, cite, or include facts from any newer turns after turn {max_turn} "
            "that appear in the conversation above; those newer turns remain raw in active history.\n"
            "Do NOT copy facts from system-context memory blocks into the epoch summary unless "
            "they were explicitly stated in the listed conversation batch turns.\n"
            "Return ONLY a single raw JSON object (no tool calls, no prose outside JSON) "
            "matching keys: goals, decisions, rationales, constraints, active_assumptions, "
            "important_facts, tool_results, artifacts, rejected_approaches, open_risks, "
            "open_questions, current_state, next_step_intent, summary_markdown, active_topic, "
            "topics, citations.\n\n"
            f"Authoritative turn references for this batch:\n{json.dumps(turn_refs, ensure_ascii=True, indent=2)}\n\n"
            f"Existing synopsis JSON:\n{json.dumps(bounded_existing, ensure_ascii=True, indent=2)}\n\n"
            f"Existing topic checkpoint JSON:\n{json.dumps(prior_checkpoint.model_dump(mode='json'), ensure_ascii=True, indent=2)}"
        )
        warm_messages = self._build_warm_prefix_messages(
            warm_prefix=warm_prefix,
            warm_prompt=warm_prompt,
        )
        warm_provider = normalize_model_provider(warm_prefix.get("provider"))
        warm_model_id = str(warm_prefix.get("model_id") or "").strip()
        return _run_coroutine_sync(
            _collect_warm_stream_json(
                model=base_model,
                messages=warm_messages,
                tool_specs=copied_tool_specs,
                system_prompt=sys_str,
                system_prompt_content=sys_blocks,
                timeout_seconds=timeout_seconds,
                provider=warm_provider,
                model_id=warm_model_id,
                cache_config=cache_config,
            )
        )

    def _run_cold_compaction(
        self,
        *,
        bounded_existing: Dict[str, Any],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
        timeout_seconds: Optional[float] = None,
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
        if timeout_seconds is not None and timeout_seconds > 0:
            async def _invoke_with_timeout() -> Any:
                return await asyncio.wait_for(
                    summarizer.invoke_async(
                        prompt,
                        structured_output_model=StructuredConversationSynopsis,
                    ),
                    timeout=timeout_seconds,
                )

            try:
                result = _run_coroutine_sync(_invoke_with_timeout())
            except (TimeoutError, asyncio.TimeoutError) as exc:
                raise TimeoutError(
                    f"Cold LLM compaction timed out after {timeout_seconds:.2f}s."
                ) from exc
        else:
            result = summarizer(prompt, structured_output_model=StructuredConversationSynopsis)
        structured_output = result.structured_output
        if structured_output is None:
            raise RuntimeError("LLM compactor did not return structured output.")
        return structured_output

    def _run_cold_compaction_with_transient_retry(
        self,
        *,
        bounded_existing: Dict[str, Any],
        prior_checkpoint: StructuredTopicCheckpoint,
        turns: List[Dict[str, Any]],
        remaining_timeout: Callable[[], Optional[float]],
    ) -> StructuredConversationSynopsis:
        rem_cold = remaining_timeout()
        if rem_cold is not None and rem_cold <= 0:
            raise TimeoutError("Compaction deadline expired before cold LLM attempt.")
        try:
            return self._run_cold_compaction(
                bounded_existing=bounded_existing,
                prior_checkpoint=prior_checkpoint,
                turns=turns,
                timeout_seconds=rem_cold,
            )
        except Exception as exc:
            if not _is_transient_cold_compaction_error(exc):
                raise
            rem_after = remaining_timeout()
            backoff = _cold_compaction_retry_backoff(rem_after)
            if backoff is None:
                raise
            classification = classify_provider_error(exc)
            self.logger.warning(
                "Cold LLM compaction hit a transient provider error; retrying once after %.2fs. "
                "event=cold_compaction_transient_retry backoff_seconds=%.2f "
                "overload=%s connectivity=%s status_code=%s error_type=%s error=%s",
                backoff,
                backoff,
                classification.overload,
                classification.connectivity,
                classification.status_code,
                type(exc).__name__,
                exc,
            )
            if backoff > 0:
                _sleep_for_retry(backoff)
            rem_retry = remaining_timeout()
            if rem_retry is not None and rem_retry <= 0:
                raise TimeoutError("Compaction deadline expired before cold LLM retry.") from exc
            return self._run_cold_compaction(
                bounded_existing=bounded_existing,
                prior_checkpoint=prior_checkpoint,
                turns=turns,
                timeout_seconds=rem_retry,
            )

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
        bounded_existing, existing_trimmed = normalize_synopsis_lists(
            previous_synopsis or {},
            max_entries=MAX_SYNOPSIS_LIST_ENTRIES,
        )
        if existing_trimmed:
            bounded_existing["summary_markdown"] = self._build_markdown_from_output(
                bounded_existing
            )

        # Share one monotonic deadline across warm and cold attempts so retries cannot double the wait.
        deadline = (
            time.monotonic() + float(timeout_seconds)
            if timeout_seconds is not None and float(timeout_seconds) > 0
            else None
        )

        def _remaining_timeout() -> Optional[float]:
            if deadline is None:
                return None
            return deadline - time.monotonic()

        had_persisted_topic_states = bool(
            isinstance(latest_epoch, Mapping)
            and isinstance(latest_epoch.get("topic_states"), Mapping)
            and bool(latest_epoch["topic_states"].get("topics"))
        )

        warm_attempted = False
        if self._is_warm_prefix_eligible(
            warm_prefix, turns=turns, latest_epoch=latest_epoch
        ):
            rem = _remaining_timeout()
            if rem is None or rem > 0:
                warm_attempted = True
                try:
                    assert warm_prefix is not None
                    structured_output, cache_read_tokens = self._run_warm_compaction(
                        bounded_existing=bounded_existing,
                        prior_checkpoint=prior_checkpoint,
                        turns=turns,
                        warm_prefix=warm_prefix,
                        timeout_seconds=rem,
                    )
                    return self._finalize_llm_structured_output(
                        structured_output=structured_output,
                        bounded_existing=bounded_existing,
                        existing_trimmed=existing_trimmed,
                        prior_checkpoint=prior_checkpoint,
                        turns=turns,
                        valid_memory_ids=valid_memory_ids,
                        warm_attempted=True,
                        warm_used=bool(cache_read_tokens > 0),
                        cache_read_tokens=cache_read_tokens,
                        had_persisted_topic_states=had_persisted_topic_states,
                    )
                except _WarmCompactionToolAttemptError as exc:
                    self.logger.warning(
                        "Warm compaction model attempted a tool call; falling back to cold LLM compaction. "
                        "event=warm_compaction_attempted_tool_call_fallback_cold error=%s",
                        exc,
                    )
                except _WarmCompactionTruncatedError as exc:
                    self.logger.warning(
                        "Warm compaction output reached max_tokens and was truncated; falling back to cold LLM compaction. "
                        "event=warm_compaction_truncated_max_tokens error=%s",
                        exc,
                    )
                except Exception as exc:
                    self.logger.warning(
                        "Prefix-matched warm compaction failed; falling back to cold LLM compaction. "
                        "event=warm_compaction_failed_fallback_cold error=%s",
                        exc,
                    )

        try:
            structured_output = self._run_cold_compaction_with_transient_retry(
                bounded_existing=bounded_existing,
                prior_checkpoint=prior_checkpoint,
                turns=turns,
                remaining_timeout=_remaining_timeout,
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
                had_persisted_topic_states=had_persisted_topic_states,
            )
        except Exception as exc:
            timed_out = isinstance(exc, (TimeoutError, asyncio.TimeoutError))
            self.logger.warning(
                "LLM-backed conversation compaction failed; falling back to heuristic checkpoint merge. "
                "event=llm_compaction_failed_fallback_heuristic timed_out=%s error=%s",
                timed_out,
                exc,
            )
            fallback = super()._compact_batch(
                previous_synopsis=previous_synopsis,
                prior_checkpoint=prior_checkpoint,
                turns=turns,
                warm_prefix=None,
                valid_memory_ids=valid_memory_ids,
                timeout_seconds=None,
                latest_epoch=latest_epoch,
            )
            degraded_gate1 = Gate1VerificationResult(
                checkpoint=fallback.gate1.checkpoint,
                quality_degraded=True,
                stripped_citations=fallback.gate1.stripped_citations,
                verified_decision_count=fallback.gate1.verified_decision_count,
                verified_artifact_count=fallback.gate1.verified_artifact_count,
                diagnostics={
                    **fallback.gate1.diagnostics,
                    "llm_fallback_to_heuristic": True,
                    "llm_fallback_timed_out": timed_out,
                },
                verified_synopsis=fallback.gate1.verified_synopsis,
            )
            return BatchCompactionOutcome(
                merged_synopsis=fallback.merged_synopsis,
                trimmed_fields=fallback.trimmed_fields,
                gate1=degraded_gate1,
                warm_compaction_attempted=warm_attempted,
                warm_compaction_used=False,
                warm_compaction_cache_read_tokens=0,
                extra_diagnostics={
                    "llm_fallback_to_heuristic": True,
                    "llm_fallback_timed_out": timed_out,
                },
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

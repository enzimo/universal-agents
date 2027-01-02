import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from default_values import CONVERSATION_COMPACTION_DEFAULTS, LLM_DEFAULTS
from custom_agents.conversation_store import ConversationStore
from custom_agents.saved_output_retention import SavedOutputRetention
from ua_kernel.ports.conversation import CompactionResult


@dataclass
class ConversationCompactionConfig:
    context_window_tokens: int = 128000
    trigger_ratio: float = CONVERSATION_COMPACTION_DEFAULTS.trigger_ratio.value
    target_ratio: float = CONVERSATION_COMPACTION_DEFAULTS.target_ratio.value
    min_recent_turns: int = CONVERSATION_COMPACTION_DEFAULTS.min_recent_turns.value
    max_recent_turns: Optional[int] = CONVERSATION_COMPACTION_DEFAULTS.max_recent_turns.value
    trigger_turn_count: Optional[int] = None
    trigger_message_count: Optional[int] = None
    workload_profile: str = CONVERSATION_COMPACTION_DEFAULTS.workload_profile.value
    max_active_history_tokens: Optional[int] = (
        CONVERSATION_COMPACTION_DEFAULTS.max_active_history_tokens.value
    )
    target_active_history_tokens: Optional[int] = (
        CONVERSATION_COMPACTION_DEFAULTS.target_active_history_tokens.value
    )
    target_recent_turns: Optional[int] = CONVERSATION_COMPACTION_DEFAULTS.target_recent_turns.value
    min_batch_turns: Optional[int] = CONVERSATION_COMPACTION_DEFAULTS.min_batch_turns.value
    warm_compaction_enabled: bool = CONVERSATION_COMPACTION_DEFAULTS.warm_compaction_enabled.value
    compaction_timeout_seconds: float = (
        CONVERSATION_COMPACTION_DEFAULTS.compaction_timeout_seconds.value
    )
    compaction_model_provider: Optional[str] = None
    compaction_model_id: Optional[str] = None
    default_model_provider: str = LLM_DEFAULTS.provider.value
    default_model_id: str = LLM_DEFAULTS.model_id.value
    temperature: float = LLM_DEFAULTS.temperature.value
    reasoning_effort: Optional[str] = LLM_DEFAULTS.reasoning_effort.value
    prompt_caching: Optional[Mapping[str, Any]] = None
    litellm_api_base: Optional[str] = None
    litellm_api_mode: str = LLM_DEFAULTS.litellm_api_mode.value
    openai_codex: Optional[Mapping[str, Any]] = None
    xai_oauth: Optional[Mapping[str, Any]] = None
    instance_root: Optional[str] = None
    workspace_dir: Optional[str] = None
    # Tells which offloaded outputs the retention deleted (custom_agents.saved_output_retention);
    # without it every artifact reference is shown as stored.
    saved_outputs: Optional[SavedOutputRetention] = None
    # Returns visible memory IDs (e.g. {"coremem:1", "usermem:2"}) for (team_id, owner_canonical_user_id).
    load_valid_memory_ids: Optional[Callable[[Optional[str], Optional[str]], Collection[str]]] = None
    # Called before batch compaction drops older turns so unreviewed turns are queued for MemReviewAgent.
    pre_compaction_review_hook: Optional[
        Callable[[ConversationStore, Mapping[str, Any], Sequence[Mapping[str, Any]]], Any]
    ] = None
    # Called after a context epoch commits so newly compacted turns are consolidated into the Dream topic graph.
    post_compaction_dream_hook: Optional[
        Callable[[ConversationStore, Mapping[str, Any], Sequence[Mapping[str, Any]], Mapping[str, Any]], Any]
    ] = None


class ConversationCompactor(ABC):
    compactor_type = "base"

    def __init__(
        self,
        config: ConversationCompactionConfig,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

    @abstractmethod
    def build_prompt_context(
        self,
        *,
        store: ConversationStore,
        conversation_id: str,
        latest_request_text: str,
        exclude_task_id: Optional[str] = None,
    ) -> str:
        pass

    @abstractmethod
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
        pass

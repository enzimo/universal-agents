from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Optional, Protocol

if TYPE_CHECKING:
    from strands.agent.conversation_manager.conversation_manager import ConversationManager
    from custom_agents.context_cache_diagnostics import ContextManifest

from ua_kernel.ports.conversation import CompactionResult
from custom_messages.contracts.envelope_v1 import ContentType
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta


class ContextBudgetExceededError(RuntimeError):
    """Raised when assembled model-visible context exceeds the hard input budget."""

    def __init__(
        self,
        message: str,
        *,
        estimated_tokens: int,
        hard_limit_tokens: int,
        max_context_tokens: Optional[int],
        reserved_output_tokens: int,
        source_lengths: list[dict[str, Any]],
    ) -> None:
        super().__init__(message)
        self.estimated_tokens = estimated_tokens
        self.hard_limit_tokens = hard_limit_tokens
        self.max_context_tokens = max_context_tokens
        self.reserved_output_tokens = reserved_output_tokens
        self.source_lengths = source_lengths


class ContextCompactionReason(StrEnum):
    PREFLIGHT_BUDGET = "preflight_budget"
    POST_TURN = "post_turn"
    MANUAL = "manual"
    OVERFLOW_RECOVERY = "overflow_recovery"


@dataclass
class ContextSection:
    name: str
    text: str
    priority: int
    pinned: bool = False
    source: str = ""
    char_count: int = 0
    estimated_tokens: int = 0
    plugin_id: Optional[str] = None
    scope_kind: Optional[str] = None
    degradable: bool = False
    warning: Optional[str] = None
    volatility: Literal["stable", "turn"] = "turn"


@dataclass
class AssembledContext:
    sections: list[ContextSection]
    prompt: str
    char_count: int
    estimated_tokens: int
    source_lengths: list[dict[str, Any]]
    warnings: list[dict[str, Any]] = field(default_factory=list)
    max_context_tokens: Optional[int] = None
    soft_limit_tokens: Optional[int] = None
    hard_limit_tokens: Optional[int] = None
    reserved_output_tokens: int = 0
    context_fill_ratio: Optional[float] = None
    context_epoch_id: Optional[str] = None
    recovery_attempt: int = 0
    degraded_sections: list[str] = field(default_factory=list)
    assembly_token: str = ""
    stable_prompt: str = ""
    dynamic_prompt: str = ""
    history_messages: list[dict[str, Any]] = field(default_factory=list)
    visible_history_task_ids: tuple[str, ...] = ()
    current_user_block: str = ""
    layer2_snapshot_sha256: Optional[str] = None
    layer2_snapshot_revision: Optional[int] = None
    layer2_delta_rev: int = 0
    layer2_deltas_text: str = ""
    working_brief_text: str = ""
    research_sources_brief_text: str = ""
    ambient_live_efforts_text: str = ""
    referenced_thread_cards_text: str = ""
    interaction_class: str = "human_lead"
    domain_profile: str = "chat"
    disable_cache_for_run: bool = False
    effective_conversation_id: Optional[str] = None
    manifest: Optional[ContextManifest] = None


@dataclass
class ContextAssemblyRequest:
    incoming_content: ContentType
    incoming_header: MessageHeader
    incoming_meta: MessageMeta
    # Original task metadata for verified identity checks. incoming_meta may be
    # sanitized for a plan-step or recovery prompt and must not select folders.
    identity_meta: MessageMeta
    # Trusted runtime task identity. Focused prompt copies use placeholder ids
    # and cannot select stored clarification records.
    execution_task_id: Optional[str]
    incoming_message_json: str
    isolated_recovery_task: bool = False
    plan_step_task: bool = False
    recovery_attempt: int = 0
    degraded_sections: tuple[str, ...] = ()
    provider_prompt_suffix: str = ""
    one_shot_flag: bool = False
    parent_interaction_class: Optional[str] = None
    ambiguity_route_result: Any = None
    direct_media_blocks: tuple[Mapping[str, Any], ...] = ()


@dataclass
class TurnFinalizationRequest:
    task_info: Any
    task_status: str
    strands_messages: list[dict[str, Any]]


class ContextEnginePlugin(Protocol):
    """Optional lifecycle hooks for context assembly plugins.

    Implementations may provide any subset of these methods. `DefaultContextEngine`
    checks for methods dynamically so plugins can stay small and focused.
    """

    def ingest(self, request: ContextAssemblyRequest) -> None:
        ...

    def assemble(
        self,
        request: ContextAssemblyRequest,
        assembly: AssembledContext,
    ) -> AssembledContext | None:
        ...

    def compact(
        self,
        reason: ContextCompactionReason,
        request: ContextAssemblyRequest | None = None,
    ) -> CompactionResult | None:
        ...

    def after_turn(self, request: TurnFinalizationRequest) -> None:
        ...

    def post_invocation(
        self,
        request: ContextAssemblyRequest,
        assembly: AssembledContext,
        **kwargs: Any,
    ) -> None:
        ...


class ContextEngine(Protocol):
    def assemble(self, request: ContextAssemblyRequest) -> AssembledContext:
        ...

    def compact(
        self,
        reason: ContextCompactionReason,
        request: ContextAssemblyRequest | None = None,
    ) -> CompactionResult | None:
        ...

    def after_turn(self, request: TurnFinalizationRequest) -> None:
        ...

    def post_invocation(
        self,
        request: ContextAssemblyRequest,
        assembly: AssembledContext,
        **kwargs: Any,
    ) -> None:
        ...

    def build_inner_loop_conversation_manager(self) -> ConversationManager | None:
        ...

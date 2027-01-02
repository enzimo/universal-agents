"""Explicit contracts for the LLM turn owner and composition adapters."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional, Protocol

from strands.agent.agent_result import AgentResult

from custom_agents._task_runtime_ports import (
    ObjectiveWorkSessionCoordinatorHandle,
    TaskOperationRuntimeHandle,
)
from custom_agents.model_failover_runtime import ModelFailoverOutcome
from custom_agents.structured_llm_messages import StructuredAgentTurnDecision
from storage.task_records import TaskInfo
from storage.task_runtime_state import TurnStartNotes
from access_catalog.tool_call_limits import ToolCallLimitExceeded
from ua_kernel.ports.tool_stop import ToolStopHandle
from custom_messages.contracts.envelope_v1 import (
    CommsMessage,
    ContentType,
    MessageEnvelope,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import (
    Task,
    TaskHistoryEntry,
    TaskQuery,
    TaskSteering,
)
from custom_messages.enums import (
    RecoverablePauseTrigger,
    TaskActivityStage,
    TaskActivityType,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
)


@dataclass(frozen=True, slots=True)
class TurnRuntimeSettings:
    """Values captured by the composition root; contains no runtime host."""

    context_engine: Dict[str, Any]
    debug: Dict[str, Any]
    id: str
    inner_loop_context: Dict[str, Any]
    instance_config_path: Optional[str]
    litellm_api_base: Optional[str]
    litellm_api_mode: str
    llm_override_path: Optional[str]
    model_id: str
    model_provider: str
    name: str
    named_agent_type: Optional[str]
    otel_enable_traces: bool
    otel_enabled: bool
    reasoning_effort: Optional[str]
    reasoning_summary: Optional[str]
    stream: Optional[bool]
    supports_image_input: Optional[bool]
    system_prompt: str
    team_id: Optional[str]
    workspace_dir: Optional[str]
    instance_root: Optional[str]
    # TeamArchitect gets the full turn answer; specialists get the one without
    # credential-form and signup actions (structured_llm_messages.ModelWorkerTurnDecision).
    is_team_lead: bool
    # Waits one task may start before it is stopped (task_wait_limit.MAX_WAITS_PER_TASK);
    # None (test doubles) checks nothing.
    max_waits_per_task: Optional[int] = None
    blob_store: Optional[Any] = None


class ClearActiveExecutionContextOperation(Protocol):
    def __call__(self) -> None: ...


class CreateContextEngineOperation(Protocol):
    def __call__(self) -> None: ...


class ExecuteTurnDecisionOutboxOperation(Protocol):
    async def __call__(
        self,
        *,
        decision: StructuredAgentTurnDecision,
        incoming_content: ContentType,
        incoming_header: MessageHeader,
        incoming_meta: MessageMeta,
        structured_output_details: Optional[Dict[str, Any]] = ...,
        start_notes: Optional[TurnStartNotes] = ...,
    ) -> ContentType: ...


class FriendlyBudgetReasonOperation(Protocol):
    def __call__(
        self,
        *,
        trigger: RecoverablePauseTrigger,
        msg_content: ContentType,
        limit_error: Optional[ToolCallLimitExceeded] = ...,
        detail: Optional[str] = ...,
    ) -> str: ...


class HistoryTaskIdForContentOperation(Protocol):
    def __call__(self, msg_content: ContentType) -> Optional[str]: ...


class MaxUserGuidedPausesPerTaskOperation(Protocol):
    def __call__(self) -> int: ...


class RaiseIfStopRequestedOperation(Protocol):
    def __call__(self, task_id: Optional[str]) -> None: ...


class RecordModelInvocationSuccessOperation(Protocol):
    def __call__(self, *, task_id: Optional[str]) -> None: ...


class RecordToolCallLimitExceededOperation(Protocol):
    async def __call__(
        self, *, msg_content: ContentType, limit_error: ToolCallLimitExceeded
    ) -> None: ...


class RecordToolResultBudgetEventsOperation(Protocol):
    async def __call__(
        self, *, msg_content: ContentType, result: AgentResult
    ) -> None: ...


class RefreshSkillsPluginsOperation(Protocol):
    def __call__(self, force: bool = ...) -> None: ...


class ResetLlmConversationOperation(Protocol):
    def __call__(self) -> None: ...


class ResolvedMaxToolCallsPerTaskOperation(Protocol):
    def __call__(self) -> Optional[int]: ...


class RuntimeBudgetPolicyModeOperation(Protocol):
    def __call__(self) -> str: ...


class RuntimeBudgetTriggerEnabledOperation(Protocol):
    def __call__(self, trigger: RecoverablePauseTrigger) -> bool: ...


class SendPausedSubtaskResponseOperation(Protocol):
    async def __call__(
        self,
        *,
        task_request: Task,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
        error_message: str,
        trigger: RecoverablePauseTrigger,
    ) -> Task: ...


class HandleDelegatedProviderLimitOperation(Protocol):
    """Wait out a provider limit on a delegated task (custom_agents.provider_limits); always raises."""

    async def __call__(self, *, task_info: Any, error: BaseException) -> None: ...


class SendRuntimePauseQueryOperation(Protocol):
    async def __call__(
        self,
        *,
        task_info: TaskInfo,
        trigger: RecoverablePauseTrigger,
        friendly_reason: str,
        base_tool_call_limit: Optional[int] = ...,
        affected_subtask_id: Optional[str] = ...,
        affected_agent_id: Optional[str] = ...,
        affected_named_agent_type: Optional[str] = ...,
    ) -> TaskQuery: ...


class SetActiveExecutionContextOperation(Protocol):
    """Mark the current task as the running turn; returns the turn's new ToolStop."""

    def __call__(self, task_id: Optional[str]) -> ToolStopHandle: ...


class SelectTurnModelOperation(Protocol):
    """Choose the model for the turn of ``task_id``: a person's own one or the agent's (``person_model_runtime``).

    The return value (the chosen person's model, if any) is not used by the turn.
    """

    def __call__(self, task_id: Optional[str]) -> object: ...


class PrepareObjectiveWorkCompletionOperation(Protocol):
    def __call__(
        self, task: Task, meta: MessageMeta, session: Any,
    ) -> StructuredAgentTurnDecision: ...


class TurnDecisionFromCommsMessageOperation(Protocol):
    def __call__(self, comms_message: CommsMessage) -> StructuredAgentTurnDecision: ...


class TurnDecisionFromStructuredOutputOperation(Protocol):
    def __call__(
        self, structured_output: Any
    ) -> Optional[StructuredAgentTurnDecision]: ...


class AppendHistoryEntryOperation(Protocol):
    def __call__(
        self,
        task_id: str,
        summary: str,
        *,
        source: TaskHistorySource = ...,
        entry_type: TaskHistoryType = ...,
        importance: TaskHistoryImportance = ...,
        timestamp: Optional[str] = ...,
        agent_name: Optional[str] = ...,
        agent_id: Optional[str] = ...,
        related_task_id: Optional[str] = ...,
        plan_step_id: Optional[str] = ...,
        tracks_to_plan: Optional[bool] = ...,
        details: Optional[Dict[str, Any]] = ...,
    ) -> Optional[TaskHistoryEntry]: ...


class ReadPartialToolCallLimitOperation(Protocol):
    def __call__(self, task_id: Optional[str]) -> Optional[int]: ...


class ConsumePendingProactiveGuidanceMessageOperation(Protocol):
    async def __call__(self, task_id: Optional[str]) -> str: ...


class ReadRuntimeResumeDirectiveOperation(Protocol):
    def __call__(self, task_id: Optional[str]) -> Optional[str]: ...


class ReleaseTurnStartNotesOperation(Protocol):
    def __call__(self, notes: TurnStartNotes) -> None: ...


class RecordTurnWorkOperation(Protocol):
    def __call__(
        self,
        task_id: str,
        details: Dict[str, Any],
        *,
        agent_name: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Optional[TaskHistoryEntry]: ...


class CountStartedWaitsOperation(Protocol):
    def __call__(self, task_id: str) -> int: ...


class CountRecoverablePausesOperation(Protocol):
    def __call__(self, task_id: str) -> int: ...


class EmitActivityEventOperation(Protocol):
    def __call__(
        self,
        *,
        activity_type: TaskActivityType,
        stage: TaskActivityStage,
        summary: str,
        detail: Optional[str] = ...,
        task_id: Optional[str] = ...,
        parent_task_id: Optional[str] = ...,
        top_level_task_id: Optional[str] = ...,
        objective_id: Optional[str] = ...,
        objective_title: Optional[str] = ...,
        meta: Optional[MessageMeta] = ...,
        user_visible: bool = ...,
        details: Optional[Dict[str, Any]] = ...,
        created_at: Optional[str] = ...,
    ) -> None: ...


class EnsureFreshStrandsAgentForNewTurnOperation(Protocol):
    def __call__(self, *, task_id: Optional[str]) -> bool: ...


class GetTaskInfoOperation(Protocol):
    def __call__(self, task_id: str) -> Optional[TaskInfo]: ...


class HandleProviderFailureOperation(Protocol):
    def __call__(
        self,
        *,
        error: BaseException,
        task_id: Optional[str],
        tool_calls_started: bool,
        tried_candidates: Optional[Collection[str]] = ...,
    ) -> Optional[ModelFailoverOutcome]: ...


class IsIsolatedRecoveryTaskOperation(Protocol):
    def __call__(self, task_id: str) -> bool: ...


class IsPlanStepTaskOperation(Protocol):
    def __call__(self, task_id: str) -> bool: ...


class RefreshPersistentLlmOverrideOperation(Protocol):
    def __call__(self) -> None: ...


class RefreshRuntimeLlmSelectionOperation(Protocol):
    def __call__(self) -> None: ...


class RequeueTaskAfterFailoverOperation(Protocol):
    async def __call__(
        self,
        *,
        task_id: Optional[str],
        outcome: ModelFailoverOutcome,
        error: BaseException,
    ) -> bool: ...


class SendInterruptRequestForResultOperation(Protocol):
    async def __call__(
        self,
        *,
        result: Any,
        task: Task,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
        invoke_kwargs: Dict[str, Any],
        callback_handler: Callable[..., None],
        full_prompt: str,
        start_notes: Optional[TurnStartNotes] = ...,
    ) -> TaskSteering: ...


class ShouldNotifyUserOperation(Protocol):
    def __call__(self) -> bool: ...


class SummarizeTaskHistoryMarkdownOperation(Protocol):
    def __call__(
        self,
        task_id: str,
        task_query_list: Optional[list[TaskQuery]] = ...,
        *,
        max_history_entries: int = ...,
        include_system: bool = ...,
        include_agent: bool = ...,
        include_execution_digest: bool = ...,
    ) -> str: ...


def _noop_steering_turn_mark(_task_id: Optional[str]) -> None:
    return None


def _noop_steering_hold_timed_out(_task_id: Optional[str]) -> bool:
    return False


async def _noop_async_optional_context(task_id: Optional[str]) -> Optional[str]:
    _ = task_id
    return None


class BuildTurnContextOperation(Protocol):
    async def __call__(self, task_id: Optional[str]) -> Optional[str]: ...


async def _noop_wait_for_steering_hold(
    task_id: Optional[str], *, poll_stop: Optional[Callable[[], bool]] = None
) -> str:
    _ = (task_id, poll_stop)
    return "clear"


async def _noop_refresh_shared_work_count(_meta: Any, _task_id: Optional[str] = None) -> Any:
    return None


class ResolveAmbiguityRouteOperation(Protocol):
    async def __call__(self, request: Any) -> Any: ...


async def _noop_resolve_ambiguity_route(_request: Any) -> Any:
    return None


def _noop_telemetry_emit(_record: Dict[str, Any]) -> None:
    return None


def _noop_telemetry_context(**_kwargs: Any) -> Any:
    return None


class WaitForSteeringHoldBeforeCommitOperation(Protocol):
    async def __call__(
        self,
        task_id: Optional[str],
        *,
        poll_stop: Optional[Callable[[], bool]] = ...,
    ) -> str: ...


@dataclass(frozen=True, slots=True)
class TurnRuntimeEffects:
    clear_active_execution_context: ClearActiveExecutionContextOperation
    create_context_engine: CreateContextEngineOperation
    execute_turn_decision_outbox: ExecuteTurnDecisionOutboxOperation
    prepare_objective_work_completion: PrepareObjectiveWorkCompletionOperation
    friendly_budget_reason: FriendlyBudgetReasonOperation
    history_task_id_for_content: HistoryTaskIdForContentOperation
    max_user_guided_pauses_per_task: MaxUserGuidedPausesPerTaskOperation
    raise_if_stop_requested: RaiseIfStopRequestedOperation
    record_model_invocation_success: RecordModelInvocationSuccessOperation
    record_tool_call_limit_exceeded: RecordToolCallLimitExceededOperation
    record_tool_result_budget_events: RecordToolResultBudgetEventsOperation
    refresh_skills_plugins: RefreshSkillsPluginsOperation
    reset_llm_conversation: ResetLlmConversationOperation
    resolved_max_tool_calls_per_task: ResolvedMaxToolCallsPerTaskOperation
    runtime_budget_policy_mode: RuntimeBudgetPolicyModeOperation
    runtime_budget_trigger_enabled: RuntimeBudgetTriggerEnabledOperation
    send_paused_subtask_response: SendPausedSubtaskResponseOperation
    handle_delegated_provider_limit: HandleDelegatedProviderLimitOperation
    send_runtime_pause_query: SendRuntimePauseQueryOperation
    set_active_execution_context: SetActiveExecutionContextOperation
    select_turn_model: SelectTurnModelOperation
    turn_decision_from_comms_message: TurnDecisionFromCommsMessageOperation
    turn_decision_from_structured_output: TurnDecisionFromStructuredOutputOperation
    consume_pending_proactive_guidance_message: (
        ConsumePendingProactiveGuidanceMessageOperation
    )
    emit_activity_event: EmitActivityEventOperation
    ensure_fresh_strands_agent_for_new_turn: EnsureFreshStrandsAgentForNewTurnOperation
    handle_provider_failure: HandleProviderFailureOperation
    refresh_persistent_llm_override: RefreshPersistentLlmOverrideOperation
    refresh_runtime_llm_selection: RefreshRuntimeLlmSelectionOperation
    requeue_task_after_failover: RequeueTaskAfterFailoverOperation
    send_interrupt_request_for_result: SendInterruptRequestForResultOperation
    should_notify_user: ShouldNotifyUserOperation
    transform_result: Callable[[ContentType, AgentResult], AgentResult]
    publish: PublishTurnMessage
    mark_steering_turn_active: Callable[[Optional[str]], None] = _noop_steering_turn_mark
    mark_steering_turn_ended: Callable[[Optional[str]], None] = _noop_steering_turn_mark
    is_steering_hold_timed_out_locally: Callable[[Optional[str]], bool] = (
        _noop_steering_hold_timed_out
    )
    wait_for_steering_hold_before_commit: WaitForSteeringHoldBeforeCommitOperation = (
        _noop_wait_for_steering_hold
    )
    build_lead_steering_context: BuildTurnContextOperation = (
        _noop_async_optional_context
    )
    build_worker_intent_context: BuildTurnContextOperation = (
        _noop_async_optional_context
    )
    refresh_shared_work_count: Callable[[Any, Optional[str]], Awaitable[Any]] = (
        _noop_refresh_shared_work_count
    )
    resolve_ambiguity_route: ResolveAmbiguityRouteOperation = (
        _noop_resolve_ambiguity_route
    )
    emit_telemetry_turn: Callable[[Dict[str, Any]], None] = _noop_telemetry_emit
    resolve_telemetry_context: Callable[..., Any] = _noop_telemetry_context
    telemetry_capture_settings: Any = None


class PublishTurnMessage(Protocol):
    # Returns the stream sequence when the message was stored durably.
    async def __call__(self, *, message: MessageEnvelope, routing_key: str) -> Optional[int]: ...


@dataclass(frozen=True, slots=True)
class TurnTaskOperations:
    runtime: TaskOperationRuntimeHandle
    append_history_entry: AppendHistoryEntryOperation
    # Read at turn start; released once the turn's decision is recorded (TurnStartNotes).
    read_partial_tool_call_limit: ReadPartialToolCallLimitOperation
    read_runtime_resume_directive: ReadRuntimeResumeDirectiveOperation
    release_turn_start_notes: ReleaseTurnStartNotesOperation
    # Saves what a turn did when its task stays open (custom_agents.turn_work_notes).
    record_turn_work: RecordTurnWorkOperation
    count_started_waits: CountStartedWaitsOperation
    count_recoverable_pauses: CountRecoverablePausesOperation
    get_task_info: GetTaskInfoOperation
    is_isolated_recovery_task: IsIsolatedRecoveryTaskOperation
    is_plan_step_task: IsPlanStepTaskOperation
    summarize_task_history_markdown: SummarizeTaskHistoryMarkdownOperation
    objective_work_coordinator: ObjectiveWorkSessionCoordinatorHandle | None

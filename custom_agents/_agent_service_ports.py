"""Cohesive DP9c port Protocols for DP5, DP2t, and DP9s agent runtime services (CP6d).

Lives at DP9c (below every consumer DP in ``custom_agents``, above ``ua_kernel``,
``custom_messages``, ``storage``, and ``runtime_settings``) so every method carries
its real contract/config/storage return type with zero ``Any`` return erasure.
"""

from __future__ import annotations

import logging
from collections.abc import Coroutine, Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Any, Optional, Protocol, TypeVar

if TYPE_CHECKING:
    from strands.agent.conversation_manager.conversation_manager import ConversationManager

from custom_messages.contracts.model_keys_v1 import SavedEndpointsV1
from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.tool_catalog_view import ToolCatalogView
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from ua_kernel.agent_roles import AgentContext, AgentPendingWorkHost
from ua_kernel.ports.agent_tools_runtime import WorkspaceArtifactStorageHandle
from ua_kernel.ports.turn_context import TaskWork
from ua_kernel.telemetry_context import TelemetryContext

_T = TypeVar("_T")


class DefaultToolsCatalogPort(Protocol):
    """Port implemented by ``access_catalog.default_tools`` (DP5) for built-in default tool catalog reads."""

    def builtin_tool_catalog(self) -> ToolCatalogView: ...

    def default_tool_ids(self, agent_type: str, default_tools: Iterable[str], catalog: ToolCatalogView) -> set[str]: ...

    def default_tool_labels(self, default_tools: Iterable[str]) -> list[str]: ...


class ToolFunctionsCatalogPort(Protocol):
    """Port implemented by ``access_catalog.tool_functions`` (DP5) for tool-to-function expansion."""

    def functions_of_tool_sets(self, catalog: ToolCatalogView, tool_set_ids: Iterable[str]) -> set[str]: ...

    def functions_of_tools(
        self,
        catalog: ToolCatalogView,
        tool_ids: Iterable[str],
        *,
        broker_enabled: bool | None = None,
    ) -> set[str]: ...


class RuntimeAccessHandle(Protocol):
    """Narrow handle over ``custom_agents.access_runtime.RuntimeAccess``."""

    @property
    def service(self) -> Any: ...

    @property
    def schedule_runs(self) -> Any: ...


class VerifiedSenderAccessPort(Protocol):
    """Port implemented by ``custom_agents.access_runtime`` (DP5) for sender access/identity lookups."""

    def runtime_access(self, agent: Any) -> RuntimeAccessHandle: ...

    def verified_meta_person_id(
        self,
        agent: Any,
        meta: Any,
        *,
        valid_at: Any = None,
        reached_at: Any = None,
    ) -> str | None: ...

    def task_lock_for(self, agent: Any, task_id: str) -> AbstractAsyncContextManager[Any]: ...


class TelemetryCaptureSettingsHandle(Protocol):
    """Read-only view of ``custom_agents.telemetry_capture.TelemetryCaptureSettings``."""

    @property
    def preview_max_chars(self) -> int: ...

    @property
    def debug_preview_enabled(self) -> bool: ...

    @property
    def debug_preview_max_chars(self) -> int: ...


class ToolTelemetryCapturePort(Protocol):
    """Port implemented by ``custom_agents.telemetry_capture`` (DP2t) for tool-call telemetry emission."""

    def compute_input_fingerprint(self, tool_name: str, tool_input: Any) -> str: ...

    def emit_tool_action_safe(
        self,
        agent: Any,
        *,
        action_id: str,
        tool_name: str,
        phase: str,
        raw_tool_use_id: Optional[str] = None,
        tool_input: Any = None,
        tool_output: Any = None,
        precomputed_input: Any = None,
        precomputed_output: Any = None,
        input_fingerprint: Optional[str] = None,
        task_id: Optional[str] = None,
        telemetry_ctx: Optional[TelemetryContext] = None,
        catalog_tool_id: Optional[str] = None,
        operation_name: Optional[str] = None,
        status: Optional[str] = None,
        duration_ms: Optional[int | float] = None,
        error_kind: Optional[str] = None,
        denial_reason: Optional[str] = None,
        attempt_number: Optional[int] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None: ...

    def get_agent_capture_settings(self, agent: Any) -> TelemetryCaptureSettingsHandle: ...

    def prepare_preview(
        self,
        raw: Any,
        *,
        capture_settings: Any = None,
    ) -> Any: ...

    def resolve_telemetry_context(
        self,
        agent: Any,
        *,
        task_id: Optional[str] = None,
        msg_meta: Any = None,
        msg_content: Any = None,
        objective_id: Optional[str] = None,
        task_info: Any = None,
    ) -> TelemetryContext: ...


class McpHostingAdminFactoryPort(Protocol):
    """Port implemented by ``custom_agents.providers.mcp_hosting`` (DP2t) for MCP hosting admin construction."""

    def create_mcp_hosting_admin(self, config: Any) -> Any: ...


class ModelEndpointsQueryPort(Protocol):
    """Port implemented by ``custom_agents.model_keys`` (DP2t) for saved team model endpoints."""

    def saved_team_endpoints(self) -> SavedEndpointsV1: ...


class PersonModelBundleHandle(Protocol):
    """Narrow handle over ``custom_agents.person_model_runtime.PersonModelBundle``."""

    @property
    def person_id(self) -> str: ...

    @property
    def profile(self) -> PersonModelProfileV1: ...

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> Any: ...

    @property
    def context_window_tokens(self) -> int: ...


class PersonModelBundlePort(Protocol):
    """Port implemented by ``custom_agents.person_model_runtime`` (DP2t) for active personal-model bundles."""

    def active_bundle(self, agent: Any) -> PersonModelBundleHandle | None: ...

    def model_without_cache_config(self, model: Any) -> Any: ...

    def team_system1_allowed(
        self,
        agent: Any,
        person_id: Optional[str] = None,
        *,
        key_context: Optional[Mapping[str, Any]] = None,
        system1_provider: Optional[str] = None,
        litellm_api_base: Optional[str] = None,
        allow_ownerless_system_work: bool = False,
        broker_timeout_seconds: Optional[float] = None,
    ) -> bool: ...


class TurnLoopDispatchPort(Protocol):
    """Port implemented by ``custom_agents.turn_registry`` (DP2t) for turn-loop dispatch and liveness."""

    def run_on_turn_loop(
        self,
        agent: AgentPendingWorkHost,
        coroutine: Coroutine[Any, Any, _T],
        *,
        name: str,
    ) -> _T: ...

    def turn_has_ended(
        self,
        agent: AgentContext | AgentPendingWorkHost,
        work: TaskWork | None,
    ) -> bool: ...


class GeneratedAgentProvisioningPort(Protocol):
    """Port implemented by ``custom_agents.generated_agent_runtime`` (DP9s) for generated-agent hydration."""

    def apply_generated_agent_provisioning(self, agent_config: dict[str, Any]) -> dict[str, Any]: ...


class InternalImprovementSchedulePort(Protocol):
    """Port implemented by ``custom_agents.internal_improvement_runtime`` (DP9s) for improvement schedules."""

    def build_internal_improvement_schedule(self, agent: Any) -> Optional[ScheduledMessage]: ...

    def prepare_internal_improvement_schedule_for_manager(
        self,
        agent: Any,
        scheduled_message: ScheduledMessage,
    ) -> Optional[ScheduledMessage]: ...


class LLMProfileHandle(Protocol):
    """Structural view of ``custom_agents.model_runtime_profile.RuntimeLLMProfile``."""

    @property
    def provider(self) -> str: ...

    @property
    def model_id(self) -> str: ...


class ModelOverrideApplierPort(Protocol):
    """Port implemented by ``custom_agents.runtime_settings_llm`` (DP9s) for model-override lookup and errors."""

    def agent_type_profile(
        self,
        agent: Any,
        config: Any,
        payload: Mapping[str, Any],
        agent_type: str | None,
    ) -> LLMProfileHandle: ...

    def safe_model_error(self, exc: Exception) -> str: ...


class WorkerLimitsQueryPort(Protocol):
    """Port implemented by ``custom_agents.agent_instantiation_service`` (DP9s) for worker-limit settings."""

    def current_worker_limits(self, agent: Any) -> ScheduleWorkersConfig: ...


class FilteredToolResultContextPort(Protocol):
    """Port implemented by ``custom_agents.filtered_tool_result_context`` (DP7a) for inner-loop context filtering."""

    def merge_inner_loop_context_config(self, config: Optional[dict[str, Any]]) -> dict[str, Any]: ...

    def create_filtered_tool_result_manager(
        self,
        *,
        config: Optional[dict[str, Any]] = None,
        storage: WorkspaceArtifactStorageHandle,
        logger_: Optional[logging.Logger] = None,
        model: Any = None,
        workload_profile: str = "chat",
    ) -> ConversationManager | None: ...


__all__ = [
    "DefaultToolsCatalogPort",
    "FilteredToolResultContextPort",
    "GeneratedAgentProvisioningPort",
    "InternalImprovementSchedulePort",
    "LLMProfileHandle",
    "McpHostingAdminFactoryPort",
    "ModelEndpointsQueryPort",
    "ModelOverrideApplierPort",
    "PersonModelBundleHandle",
    "PersonModelBundlePort",
    "RuntimeAccessHandle",
    "TelemetryCaptureSettingsHandle",
    "ToolFunctionsCatalogPort",
    "ToolTelemetryCapturePort",
    "TurnLoopDispatchPort",
    "VerifiedSenderAccessPort",
    "WorkerLimitsQueryPort",
]

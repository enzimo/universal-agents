"""DPc lazy-delegating singleton adapters for CP6d DP5/DP2t/DP9s/DP3 ports."""

from __future__ import annotations

import logging
from collections.abc import Coroutine, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional, TypeVar, Union

from access_catalog.skill_manifest import SkillScanResult
from access_control._ports import PEOPLE_DIRECTORY_LOOKUP_PORT, SKILL_ACQUISITION_PORT
from access_control.people_directory import PeopleDirectory
from custom_agents._agent_service_ports import (
    LLMProfileHandle,
    PersonModelBundleHandle,
    RuntimeAccessHandle,
    TelemetryCaptureSettingsHandle,
)
from custom_agents._coordination_ports import (
    HeartbeatStoreHandle,
    PoolLimitHandle,
    WorkLedgerHandle,
)
from custom_agents._ports import (
    AGENT_LIVENESS_PORT,
    AGENT_REQUESTS_PORT,
    CUSTODY_LOSS_PORT,
    DELEGATED_WORK_RUNTIME_PORT,
    DELEGATION_PROBE_PORT,
    GENERATED_AGENT_PROVISIONING_PORT,
    HEARTBEAT_STORE_PORT,
    INTERNAL_IMPROVEMENT_SCHEDULE_PORT,
    MCP_HOSTING_ADMIN_FACTORY_PORT,
    MODEL_ENDPOINTS_QUERY_PORT,
    MODEL_OVERRIDE_APPLIER_PORT,
    PERSON_MODEL_BUNDLE_PORT,
    POOL_INTAKE_COOLDOWN_PORT,
    PROTOCOL1_CONTROL_WORK_PORT,
    PROTOCOL1_DELEGATION_PORT,
    PROTOCOL1_ROUTING_PORT,
    PROTOCOL1_WORK_PORT,
    RUNTIME_RECOVERY_PORT,
    SUBTASK_WATCHDOG_RUNTIME_PORT,
    TASK_CUSTODY_PORT,
    TASK_RESUME_RUNTIME_PORT,
    TASK_STEERING_STATE_PORT,
    TOOL_FUNCTIONS_CATALOG_PORT,
    TOOL_TELEMETRY_CAPTURE_PORT,
    TURN_LOOP_DISPATCH_PORT,
    VERIFIED_SENDER_ACCESS_PORT,
    WORK_LEDGER_FACTORY_PORT,
    WORKER_LIMITS_QUERY_PORT,
    WORKER_MEDIATION_PORT,
    WORKER_POOL_LIMITS_PORT,
    WORKER_STEERING_HOLD_PORT,
    WORKING_REQUESTS_PORT,
)
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.model_keys_v1 import SavedEndpointsV1
from custom_messages.contracts.routing_v1 import ManagerEscalationContext
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.tool_catalog_view import ToolCatalogView
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from runtime_settings.worker_pools import WorkerPoolsConfig
from storage.config import StorageSettings
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.team_custody_repository import TeamCustodyRepository
from storage.worker_pool_repository import WorkerPoolRepository
from ua_kernel.agent_request_errors import AskBlocked, SessionlessAgent
from ua_kernel.agent_roles import AgentContext, AgentPendingWorkHost
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.turn_context import TaskWork
from ua_kernel.telemetry_context import TelemetryContext

_T = TypeVar("_T")


class _ToolFunctionsCatalogAdapter:
    def functions_of_tool_sets(
        self, catalog: ToolCatalogView, tool_set_ids: Iterable[str]
    ) -> set[str]:
        from access_catalog.tool_functions import functions_of_tool_sets

        return functions_of_tool_sets(catalog, tool_set_ids)

    def functions_of_tools(
        self,
        catalog: ToolCatalogView,
        tool_ids: Iterable[str],
        *,
        broker_enabled: bool | None = None,
    ) -> set[str]:
        from access_catalog.tool_functions import functions_of_tools

        optional_kwargs: dict[str, Any] = {}
        if broker_enabled is not None:
            optional_kwargs["broker_enabled"] = broker_enabled
        return functions_of_tools(catalog, tool_ids, **optional_kwargs)


class _VerifiedSenderAccessAdapter:
    def runtime_access(self, agent: Any) -> RuntimeAccessHandle:
        from custom_agents.access_runtime import runtime_access

        return runtime_access(agent)

    def verified_meta_person_id(
        self,
        agent: Any,
        meta: Any,
        *,
        valid_at: Any = None,
        reached_at: Any = None,
    ) -> str | None:
        from custom_agents.access_runtime import verified_meta_person_id

        optional_kwargs: dict[str, Any] = {}
        if valid_at is not None:
            optional_kwargs["valid_at"] = valid_at
        if reached_at is not None:
            optional_kwargs["reached_at"] = reached_at
        return verified_meta_person_id(agent, meta, **optional_kwargs)

    def task_lock_for(self, agent: Any, task_id: str) -> AbstractAsyncContextManager[Any]:
        from custom_agents.access_request_runtime import task_lock_for

        return task_lock_for(agent, task_id)


class _ToolTelemetryCaptureAdapter:
    def compute_input_fingerprint(self, tool_name: str, tool_input: Any) -> str:
        from custom_agents.telemetry_capture import compute_input_fingerprint

        return compute_input_fingerprint(tool_name, tool_input)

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
    ) -> None:
        from custom_agents.telemetry_capture import emit_tool_action_safe

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("raw_tool_use_id", raw_tool_use_id),
                ("tool_input", tool_input),
                ("tool_output", tool_output),
                ("precomputed_input", precomputed_input),
                ("precomputed_output", precomputed_output),
                ("input_fingerprint", input_fingerprint),
                ("task_id", task_id),
                ("telemetry_ctx", telemetry_ctx),
                ("catalog_tool_id", catalog_tool_id),
                ("operation_name", operation_name),
                ("status", status),
                ("duration_ms", duration_ms),
                ("error_kind", error_kind),
                ("denial_reason", denial_reason),
                ("attempt_number", attempt_number),
                ("metadata", metadata),
            )
            if v is not None
        }
        emit_tool_action_safe(
            agent,
            action_id=action_id,
            tool_name=tool_name,
            phase=phase,
            **optional_kwargs,
        )

    def get_agent_capture_settings(self, agent: Any) -> TelemetryCaptureSettingsHandle:
        from custom_agents.telemetry_capture import get_agent_capture_settings

        return get_agent_capture_settings(agent)

    def prepare_preview(
        self,
        raw: Any,
        *,
        capture_settings: Any = None,
    ) -> Any:
        from custom_agents.telemetry_capture import prepare_preview

        optional_kwargs: dict[str, Any] = {}
        if capture_settings is not None:
            optional_kwargs["capture_settings"] = capture_settings
        return prepare_preview(raw, **optional_kwargs)

    def resolve_telemetry_context(
        self,
        agent: Any,
        *,
        task_id: Optional[str] = None,
        msg_meta: Any = None,
        msg_content: Any = None,
        objective_id: Optional[str] = None,
        task_info: Any = None,
    ) -> TelemetryContext:
        from custom_agents.telemetry_capture import resolve_telemetry_context

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("task_id", task_id),
                ("msg_meta", msg_meta),
                ("msg_content", msg_content),
                ("objective_id", objective_id),
                ("task_info", task_info),
            )
            if v is not None
        }
        return resolve_telemetry_context(agent, **optional_kwargs)


class _McpHostingAdminFactoryAdapter:
    def create_mcp_hosting_admin(self, config: Any) -> Any:
        from custom_agents.providers.mcp_hosting import MCPHostingAdministration

        return MCPHostingAdministration(config)


class _PeopleDirectoryLookupAdapter:
    def people_directory(self, agent: Any) -> PeopleDirectory:
        from custom_agents.task_context_runtime import people_directory

        return people_directory(agent)


class _ModelEndpointsQueryAdapter:
    def saved_team_endpoints(self) -> SavedEndpointsV1:
        from custom_agents.model_keys import saved_team_endpoints

        return saved_team_endpoints()


class _PersonModelBundleAdapter:
    def active_bundle(self, agent: Any) -> PersonModelBundleHandle | None:
        from custom_agents.person_model_runtime import active_bundle

        return active_bundle(agent)


class _TurnLoopDispatchAdapter:
    def run_on_turn_loop(
        self,
        agent: AgentPendingWorkHost,
        coroutine: Coroutine[Any, Any, _T],
        *,
        name: str,
    ) -> _T:
        from custom_agents.turn_registry import run_on_turn_loop

        return run_on_turn_loop(agent, coroutine, name=name)

    def turn_has_ended(
        self,
        agent: AgentContext | AgentPendingWorkHost,
        work: TaskWork | None,
    ) -> bool:
        from custom_agents.turn_registry import turn_has_ended

        return turn_has_ended(agent, work)


class _GeneratedAgentProvisioningAdapter:
    def apply_generated_agent_provisioning(self, agent_config: dict[str, Any]) -> dict[str, Any]:
        from custom_agents.generated_agent_runtime import apply_generated_agent_provisioning

        return apply_generated_agent_provisioning(agent_config)


class _InternalImprovementScheduleAdapter:
    def build_internal_improvement_schedule(self, agent: Any) -> Optional[ScheduledMessage]:
        from custom_agents.internal_improvement_runtime import build_internal_improvement_schedule

        return build_internal_improvement_schedule(agent)

    def prepare_internal_improvement_schedule_for_manager(
        self,
        agent: Any,
        scheduled_message: ScheduledMessage,
    ) -> Optional[ScheduledMessage]:
        from custom_agents.internal_improvement_runtime import (
            prepare_internal_improvement_schedule_for_manager,
        )

        return prepare_internal_improvement_schedule_for_manager(agent, scheduled_message)


class _ModelOverrideApplierAdapter:
    def agent_type_profile(
        self,
        agent: Any,
        config: Any,
        payload: Mapping[str, Any],
        agent_type: str | None,
    ) -> LLMProfileHandle:
        from custom_agents.runtime_settings_llm import RuntimeLLMOverrideApplier

        return RuntimeLLMOverrideApplier(agent).agent_type_profile(config, payload, agent_type or "")

    def safe_model_error(self, exc: Exception) -> str:
        from custom_agents.runtime_settings_llm import safe_model_error

        return safe_model_error(exc)


class _WorkerLimitsQueryAdapter:
    def current_worker_limits(self, agent: Any) -> ScheduleWorkersConfig:
        from custom_agents.agent_instantiation_service import current_worker_limits

        return current_worker_limits(agent)


class _AgentRequestsAdapter:
    def process_host(self) -> Optional[Any]:
        from custom_agents.agent_requests import process_host

        return process_host()

    def agent_blob_store(
        self,
        agent: Any,
        *,
        host: Any = None,
        timeout: Optional[float] = None,
    ) -> Optional[Any]:
        from custom_agents.agent_requests import agent_blob_store

        optional_kwargs: dict[str, Any] = {}
        if host is not None:
            optional_kwargs["host"] = host
        if timeout is not None:
            optional_kwargs["timeout"] = timeout
        return agent_blob_store(agent, **optional_kwargs)

    def draw_launch_agent_id(self, team_id: str, *, prefix: Optional[str] = None) -> str:
        from custom_agents.agent_requests import draw_launch_agent_id

        optional_kwargs: dict[str, Any] = {}
        if prefix is not None:
            optional_kwargs["prefix"] = prefix
        return draw_launch_agent_id(team_id, **optional_kwargs)

    def team_view(self) -> Optional[Any]:
        from custom_agents.agent_requests import team_view

        return team_view()

    async def agents_without_session(self) -> list[SessionlessAgent]:
        from custom_agents.agent_requests import agents_without_session

        return await agents_without_session()

    async def ask_agent(
        self,
        agent: Any,
        kind: str,
        body: Mapping[str, Any],
        target_agent: str,
        *,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        from custom_agents.agent_requests import ask_agent

        optional_kwargs: dict[str, Any] = {}
        if timeout is not None:
            optional_kwargs["timeout"] = timeout
        return await ask_agent(agent, kind, body, target_agent, **optional_kwargs)

    async def ask_each(
        self,
        agent: Any,
        kind: str,
        body: Mapping[str, Any],
        targets: Iterable[str],
        *,
        timeout: float,
    ) -> dict[str, Union[dict[str, Any], Exception]]:
        from custom_agents.agent_requests import ask_each

        return await ask_each(agent, kind, body, targets, timeout=timeout)

    def cannot_ask(self, agent: Any, *, need_view: bool) -> Optional[AskBlocked]:
        from custom_agents.agent_requests import cannot_ask

        return cannot_ask(agent, need_view=need_view)


class _Protocol1ControlWorkAdapter:
    def pending_takeover_from_holder(
        self,
        agent: Any,
        task_id: str,
        *,
        include_adopted: Optional[bool] = None,
        task_info: Any = None,
    ) -> Optional[str]:
        from custom_agents.protocol1_control_work import pending_takeover_from_holder

        optional_kwargs: dict[str, Any] = {}
        if include_adopted is not None:
            optional_kwargs["include_adopted"] = include_adopted
        if task_info is not None:
            optional_kwargs["task_info"] = task_info
        return pending_takeover_from_holder(agent, task_id, **optional_kwargs)

    def get_team_custody_repository(self, agent: Any) -> Optional[TeamCustodyRepository]:
        from custom_agents.protocol1_control_work import get_team_custody_repository

        return get_team_custody_repository(agent)


class _TaskCustodyAdapter:
    def authoritatively_holds_custody(self, agent: Any, task_id: str) -> bool:
        from custom_agents.task_custody import authoritatively_holds_custody

        return authoritatively_holds_custody(agent, task_id)

    def holds_task_custody(self, agent: Any, task_id: str) -> bool:
        from custom_agents.task_custody import holds_task_custody

        return holds_task_custody(agent, task_id)

    def load_archived_task_custody_row(self, agent: Any, task_id: str) -> tuple[Any, bool]:
        from custom_agents.task_custody import load_archived_task_custody_row

        return load_archived_task_custody_row(agent, task_id)


class _WorkerSteeringHoldAdapter:
    def record_post_access_tool_begin(
        self,
        agent: Any,
        *,
        task_id: Optional[str],
        call_key: str,
        tool_name: str,
        arguments: Optional[Mapping[str, Any]] = None,
        selected_tool: Any = None,
    ) -> bool:
        from custom_agents.worker_steering_hold import record_post_access_tool_begin

        optional_kwargs: dict[str, Any] = {}
        if arguments is not None:
            optional_kwargs["arguments"] = arguments
        if selected_tool is not None:
            optional_kwargs["selected_tool"] = selected_tool
        return record_post_access_tool_begin(
            agent,
            task_id=task_id,
            call_key=call_key,
            tool_name=tool_name,
            **optional_kwargs,
        )

    def record_post_access_tool_end(
        self,
        agent: Any,
        *,
        task_id: Optional[str],
        call_key: str,
        succeeded: Optional[bool] = None,
        cancelled: Optional[bool] = None,
    ) -> None:
        from custom_agents.worker_steering_hold import record_post_access_tool_end

        optional_kwargs: dict[str, Any] = {}
        if succeeded is not None:
            optional_kwargs["succeeded"] = succeeded
        if cancelled is not None:
            optional_kwargs["cancelled"] = cancelled
        record_post_access_tool_end(
            agent,
            task_id=task_id,
            call_key=call_key,
            **optional_kwargs,
        )


class _WorkerPoolLimitsAdapter:
    def team_limit(
        self,
        agent: Any,
        settings: WorkerPoolsConfig,
        *,
        now: Optional[datetime] = None,
    ) -> PoolLimitHandle:
        from custom_agents.worker_pool_limits import team_limit

        optional_kwargs: dict[str, Any] = {}
        if now is not None:
            optional_kwargs["now"] = now
        return team_limit(agent, settings, **optional_kwargs)

    def type_limit(
        self,
        agent: Any,
        agent_type: str,
        settings: WorkerPoolsConfig,
        *,
        now: Optional[datetime] = None,
    ) -> PoolLimitHandle:
        from custom_agents.worker_pool_limits import type_limit

        optional_kwargs: dict[str, Any] = {}
        if now is not None:
            optional_kwargs["now"] = now
        return type_limit(agent, agent_type, settings, **optional_kwargs)

    def worker_pool_repository(self, agent: Any) -> WorkerPoolRepository:
        from custom_agents.worker_pool_limits import worker_pool_repository

        return worker_pool_repository(agent)


class _PoolIntakeCooldownAdapter:
    def provider_cooldown_active(self, agent: Any) -> bool:
        from custom_agents.pool_intake import provider_cooldown_active

        return provider_cooldown_active(agent)


class _WorkLedgerFactoryAdapter:
    def create_work_ledger(
        self,
        *,
        repository: Any,
        team_id: str,
        owner_agent_id: str,
        logger: Optional[logging.Logger] = None,
    ) -> WorkLedgerHandle:
        from custom_agents.work_ledger import WorkLedger

        optional_kwargs: dict[str, Any] = {}
        if logger is not None:
            optional_kwargs["logger"] = logger
        return WorkLedger(
            repository=repository,
            team_id=team_id,
            owner_agent_id=owner_agent_id,
            **optional_kwargs,
        )


class _DelegatedWorkRuntimeAdapter:
    async def stop_delegated_task(
        self,
        agent: Any,
        *,
        parent_task_id: str,
        subtask_info: Any,
        reason: str,
    ) -> bool:
        from custom_agents.delegated_work_runtime import stop_delegated_task

        return await stop_delegated_task(
            agent,
            parent_task_id=parent_task_id,
            subtask_info=subtask_info,
            reason=reason,
        )

    def delegated_tasks(self, agent: Any) -> DelegatedTaskRepository:
        from custom_agents.delegated_work_runtime import delegated_tasks

        return delegated_tasks(agent)

    async def send_worker_stop(
        self,
        agent: Any,
        *,
        worker_agent_id: Optional[str],
        task_id: str,
        reason: str,
        stop_id: Optional[str] = None,
        cascade_to_subtasks: Optional[bool] = None,
    ) -> None:
        from custom_agents.delegated_work_runtime import send_worker_stop

        optional_kwargs: dict[str, Any] = {}
        if stop_id is not None:
            optional_kwargs["stop_id"] = stop_id
        if cascade_to_subtasks is not None:
            optional_kwargs["cascade_to_subtasks"] = cascade_to_subtasks
        await send_worker_stop(
            agent,
            worker_agent_id=worker_agent_id,
            task_id=task_id,
            reason=reason,
            **optional_kwargs,
        )


class _Protocol1WorkAdapter:
    async def send_agent_outbound(
        self,
        agent: Any,
        *,
        message: Any,
        routing_key: Optional[str] = None,
        ttl_seconds: Optional[float] = None,
        for_administrators: Optional[bool] = None,
        custody_token: Optional[int] = None,
        deadline_at: Optional[datetime | str] = None,
        deadline_rule: Optional[str] = None,
        expected_offline_until: Optional[datetime | str] = None,
    ) -> Optional[int]:
        from custom_agents.protocol1_work import send_agent_outbound

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("routing_key", routing_key),
                ("ttl_seconds", ttl_seconds),
                ("for_administrators", for_administrators),
                ("custody_token", custody_token),
                ("deadline_at", deadline_at),
                ("deadline_rule", deadline_rule),
                ("expected_offline_until", expected_offline_until),
            )
            if v is not None
        }
        return await send_agent_outbound(agent, message=message, **optional_kwargs)


class _TaskSteeringStateAdapter:
    async def discard_task_steering_state(
        self,
        agent: Any,
        *,
        task_id: str,
        reason: str,
    ) -> bool:
        from custom_agents.task_steering_runtime import discard_task_steering_state

        return await discard_task_steering_state(agent, task_id=task_id, reason=reason)


class _DelegationProbeAdapter:
    async def probe_live_named_agent_type(
        self,
        agent: Any,
        named_agent_type: Optional[str],
        target_agent_name: Optional[str] = None,
    ) -> Optional[AgentStatus]:
        from custom_agents.delegation_runtime import probe_live_named_agent_type

        return await probe_live_named_agent_type(agent, named_agent_type, target_agent_name)


class _HeartbeatStoreAdapter:
    def create_heartbeat_store(
        self,
        *,
        db_path: Optional[str] = None,
        logger_: Optional[logging.Logger] = None,
        storage_settings: Optional[StorageSettings] = None,
    ) -> HeartbeatStoreHandle:
        from custom_agents.heartbeat_store import HeartbeatStore

        optional_kwargs: dict[str, Any] = {}
        if db_path is not None:
            optional_kwargs["db_path"] = db_path
        if logger_ is not None:
            optional_kwargs["logger_"] = logger_
        if storage_settings is not None:
            optional_kwargs["storage_settings"] = storage_settings
        return HeartbeatStore(**optional_kwargs)

    def extract_active_heartbeat_tasks(self, content: str) -> list[str]:
        from custom_agents.heartbeat_store import extract_active_heartbeat_tasks

        return extract_active_heartbeat_tasks(content)


class _WorkerMediationAdapter:
    def render_worker_need_context(
        self,
        escalation: Any,
        *,
        ledger: Any = None,
        root_task_id: Optional[str] = None,
    ) -> list[str]:
        from custom_agents.worker_mediation import render_worker_need_context

        optional_kwargs: dict[str, Any] = {}
        if ledger is not None:
            optional_kwargs["ledger"] = ledger
        if root_task_id is not None:
            optional_kwargs["root_task_id"] = root_task_id
        return render_worker_need_context(escalation, **optional_kwargs)

    def resolve_forwarded_subtask_answer(
        self,
        agent: Any,
        *,
        subtask_label: str,
        current_task_id: Optional[str] = None,
        note: Optional[str] = None,
    ) -> tuple[Any, str]:
        from custom_agents.worker_mediation import resolve_forwarded_subtask_answer

        optional_kwargs: dict[str, Any] = {}
        if current_task_id is not None:
            optional_kwargs["current_task_id"] = current_task_id
        if note is not None:
            optional_kwargs["note"] = note
        return resolve_forwarded_subtask_answer(agent, subtask_label=subtask_label, **optional_kwargs)


class _AgentLivenessAdapter:
    def lookup_owner_status(self, agent: Any, owner_agent_id: str) -> Optional[AgentStatus]:
        from custom_agents.agent_liveness import lookup_owner_status

        return lookup_owner_status(agent, owner_agent_id)

    def owner_gone_after(self, agent: Any) -> timedelta:
        from custom_agents.agent_liveness import owner_gone_after

        return owner_gone_after(agent)


class _Protocol1DelegationAdapter:
    def build_escalation_task_question_body(
        self,
        *,
        question_id: str,
        task_id: str,
        text: str,
        escalation: ManagerEscalationContext,
        sequence: Optional[int] = None,
    ) -> dict[str, Any]:
        from custom_agents.protocol1_delegation import build_escalation_task_question_body

        optional_kwargs: dict[str, Any] = {}
        if sequence is not None:
            optional_kwargs["sequence"] = sequence
        return build_escalation_task_question_body(
            question_id=question_id,
            task_id=task_id,
            text=text,
            escalation=escalation,
            **optional_kwargs,
        )


class _CustodyLossAdapter:
    def custody_moved(self, agent: Any, task_id: str, error: BaseException) -> bool:
        from custom_agents.custody_loss import custody_moved

        return custody_moved(agent, task_id, error)


class _WorkingRequestsAdapter:
    def turn_request_id(self, agent: Any, task_id: str | None) -> str | None:
        from custom_agents.working_requests import turn_request_id

        return turn_request_id(agent, task_id)


class _Protocol1RoutingAdapter:
    def render_topology_contact_paragraph(
        self,
        agent_role: str,
        *,
        topology: Optional[str] = None,
        allowed_topologies: Optional[Sequence[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> str:
        from custom_agents.protocol1_routing import render_topology_contact_paragraph

        optional_kwargs: dict[str, Any] = {}
        if topology is not None:
            optional_kwargs["topology"] = topology
        if allowed_topologies is not None:
            optional_kwargs["allowed_topologies"] = allowed_topologies
        if logger is not None:
            optional_kwargs["logger"] = logger
        return render_topology_contact_paragraph(agent_role, **optional_kwargs)


class _SubtaskWatchdogRuntimeAdapter:
    def resolve_cutoff_waiting_settings(self, agent: Any) -> tuple[int, int, str]:
        from custom_agents.subtask_watchdog_runtime import resolve_cutoff_waiting_settings

        return resolve_cutoff_waiting_settings(agent)

    async def fail_subtask_and_reconcile_parent(
        self,
        agent: Any,
        *,
        parent_task_id: str,
        subtask_info: Any,
        error_message: str,
        resume_parent: Optional[bool] = None,
        synthetic_context: Optional[str] = None,
        from_runtime_mailbox: Optional[bool] = None,
        runtime_event_id: Optional[str] = None,
    ) -> None:
        from custom_agents.subtask_watchdog_runtime import fail_subtask_and_reconcile_parent

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("resume_parent", resume_parent),
                ("synthetic_context", synthetic_context),
                ("from_runtime_mailbox", from_runtime_mailbox),
                ("runtime_event_id", runtime_event_id),
            )
            if v is not None
        }
        await fail_subtask_and_reconcile_parent(
            agent,
            parent_task_id=parent_task_id,
            subtask_info=subtask_info,
            error_message=error_message,
            **optional_kwargs,
        )

    async def prepare_local_task_finalization_before_dispatch(
        self,
        agent: Any,
        *,
        incoming_task: Task,
        outgoing_task: Task,
    ) -> bool:
        from custom_agents.subtask_watchdog_runtime import (
            prepare_local_task_finalization_before_dispatch,
        )

        return await prepare_local_task_finalization_before_dispatch(
            agent,
            incoming_task=incoming_task,
            outgoing_task=outgoing_task,
        )

    async def complete_local_task_finalization_after_dispatch(
        self,
        agent: Any,
        *,
        task_id: str,
        after_action_report_sent: Optional[bool] = None,
    ) -> bool:
        from custom_agents.subtask_watchdog_runtime import (
            complete_local_task_finalization_after_dispatch,
        )

        optional_kwargs: dict[str, Any] = {}
        if after_action_report_sent is not None:
            optional_kwargs["after_action_report_sent"] = after_action_report_sent
        return await complete_local_task_finalization_after_dispatch(
            agent,
            task_id=task_id,
            **optional_kwargs,
        )


class _TaskResumeRuntimeAdapter:
    async def resume_task_with_directive(
        self,
        agent: Any,
        parent_task_info: Any,
        directive: str,
    ) -> None:
        from custom_agents import task_resume_runtime

        await task_resume_runtime.resume_task_with_directive(agent, parent_task_info, directive)


class _RuntimeRecoveryAdapter:
    async def fail_recovered_executing_task(
        self,
        agent: Any,
        task_info: Any,
        *,
        now_ts: str,
        reason: str,
        snapshot_age_seconds: Optional[float],
    ) -> None:
        from custom_agents.runtime_recovery import fail_recovered_executing_task

        await fail_recovered_executing_task(
            agent,
            task_info,
            now_ts=now_ts,
            reason=reason,
            snapshot_age_seconds=snapshot_age_seconds,
        )


_TOOL_FUNCTIONS_CATALOG_ADAPTER = _ToolFunctionsCatalogAdapter()
_VERIFIED_SENDER_ACCESS_ADAPTER = _VerifiedSenderAccessAdapter()
_TOOL_TELEMETRY_CAPTURE_ADAPTER = _ToolTelemetryCaptureAdapter()
_MCP_HOSTING_ADMIN_FACTORY_ADAPTER = _McpHostingAdminFactoryAdapter()
_PEOPLE_DIRECTORY_LOOKUP_ADAPTER = _PeopleDirectoryLookupAdapter()
_MODEL_ENDPOINTS_QUERY_ADAPTER = _ModelEndpointsQueryAdapter()
_PERSON_MODEL_BUNDLE_ADAPTER = _PersonModelBundleAdapter()
_TURN_LOOP_DISPATCH_ADAPTER = _TurnLoopDispatchAdapter()
_GENERATED_AGENT_PROVISIONING_ADAPTER = _GeneratedAgentProvisioningAdapter()
_INTERNAL_IMPROVEMENT_SCHEDULE_ADAPTER = _InternalImprovementScheduleAdapter()
_MODEL_OVERRIDE_APPLIER_ADAPTER = _ModelOverrideApplierAdapter()
_WORKER_LIMITS_QUERY_ADAPTER = _WorkerLimitsQueryAdapter()
_AGENT_REQUESTS_ADAPTER = _AgentRequestsAdapter()
_PROTOCOL1_CONTROL_WORK_ADAPTER = _Protocol1ControlWorkAdapter()
_TASK_CUSTODY_ADAPTER = _TaskCustodyAdapter()
_WORKER_STEERING_HOLD_ADAPTER = _WorkerSteeringHoldAdapter()
_WORKER_POOL_LIMITS_ADAPTER = _WorkerPoolLimitsAdapter()
_POOL_INTAKE_COOLDOWN_ADAPTER = _PoolIntakeCooldownAdapter()
_WORK_LEDGER_FACTORY_ADAPTER = _WorkLedgerFactoryAdapter()
_DELEGATED_WORK_RUNTIME_ADAPTER = _DelegatedWorkRuntimeAdapter()
_PROTOCOL1_WORK_ADAPTER = _Protocol1WorkAdapter()
_TASK_STEERING_STATE_ADAPTER = _TaskSteeringStateAdapter()
_DELEGATION_PROBE_ADAPTER = _DelegationProbeAdapter()
_HEARTBEAT_STORE_ADAPTER = _HeartbeatStoreAdapter()
_WORKER_MEDIATION_ADAPTER = _WorkerMediationAdapter()
class _SkillAcquisitionAdapter:
    def clone_public_github_repository(
        self,
        repository_url: str,
        destination: Path,
        *,
        timeout_seconds: int | None = None,
        max_repository_bytes: int | None = None,
    ) -> str:
        from custom_agents import skill_repository

        kwargs: dict[str, Any] = {}
        if timeout_seconds is not None:
            kwargs["timeout_seconds"] = timeout_seconds
        if max_repository_bytes is not None:
            kwargs["max_repository_bytes"] = max_repository_bytes
        return skill_repository.clone_public_github_repository(
            repository_url, destination, **kwargs
        )

    def scan_skill_with_skillspector(
        self,
        skill_root: Path,
        *,
        scanner_executable: str,
        safe_max_score: int | None = None,
        timeout_seconds: int | None = None,
        max_output_bytes: int | None = None,
    ) -> SkillScanResult:
        from custom_agents import skill_repository

        kwargs: dict[str, Any] = {}
        if safe_max_score is not None:
            kwargs["safe_max_score"] = safe_max_score
        if timeout_seconds is not None:
            kwargs["timeout_seconds"] = timeout_seconds
        if max_output_bytes is not None:
            kwargs["max_output_bytes"] = max_output_bytes
        return skill_repository.scan_skill_with_skillspector(
            skill_root,
            scanner_executable=scanner_executable,
            **kwargs,
        )


_SKILL_ACQUISITION_ADAPTER = _SkillAcquisitionAdapter()
_AGENT_LIVENESS_ADAPTER = _AgentLivenessAdapter()
_PROTOCOL1_DELEGATION_ADAPTER = _Protocol1DelegationAdapter()
_CUSTODY_LOSS_ADAPTER = _CustodyLossAdapter()
_WORKING_REQUESTS_ADAPTER = _WorkingRequestsAdapter()
_PROTOCOL1_ROUTING_ADAPTER = _Protocol1RoutingAdapter()
_SUBTASK_WATCHDOG_RUNTIME_ADAPTER = _SubtaskWatchdogRuntimeAdapter()
_TASK_RESUME_RUNTIME_ADAPTER = _TaskResumeRuntimeAdapter()
_RUNTIME_RECOVERY_ADAPTER = _RuntimeRecoveryAdapter()

AGENT_COORDINATION_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    TOOL_FUNCTIONS_CATALOG_PORT,
    VERIFIED_SENDER_ACCESS_PORT,
    TOOL_TELEMETRY_CAPTURE_PORT,
    MCP_HOSTING_ADMIN_FACTORY_PORT,
    PEOPLE_DIRECTORY_LOOKUP_PORT,
    SKILL_ACQUISITION_PORT,
    MODEL_ENDPOINTS_QUERY_PORT,
    PERSON_MODEL_BUNDLE_PORT,
    TURN_LOOP_DISPATCH_PORT,
    GENERATED_AGENT_PROVISIONING_PORT,
    INTERNAL_IMPROVEMENT_SCHEDULE_PORT,
    MODEL_OVERRIDE_APPLIER_PORT,
    WORKER_LIMITS_QUERY_PORT,
    AGENT_REQUESTS_PORT,
    PROTOCOL1_CONTROL_WORK_PORT,
    TASK_CUSTODY_PORT,
    WORKER_STEERING_HOLD_PORT,
    WORKER_POOL_LIMITS_PORT,
    POOL_INTAKE_COOLDOWN_PORT,
    WORK_LEDGER_FACTORY_PORT,
    DELEGATED_WORK_RUNTIME_PORT,
    PROTOCOL1_WORK_PORT,
    TASK_STEERING_STATE_PORT,
    DELEGATION_PROBE_PORT,
    HEARTBEAT_STORE_PORT,
    WORKER_MEDIATION_PORT,
    AGENT_LIVENESS_PORT,
    PROTOCOL1_DELEGATION_PORT,
    CUSTODY_LOSS_PORT,
    WORKING_REQUESTS_PORT,
    PROTOCOL1_ROUTING_PORT,
    SUBTASK_WATCHDOG_RUNTIME_PORT,
    TASK_RESUME_RUNTIME_PORT,
    RUNTIME_RECOVERY_PORT,
)


def wire_agent_coordination_ports() -> None:
    """Bind all CP6d DP5/DP2t/DP9s/DP3 agent service & coordination PortSlots."""
    TOOL_FUNCTIONS_CATALOG_PORT.bind(_TOOL_FUNCTIONS_CATALOG_ADAPTER)
    VERIFIED_SENDER_ACCESS_PORT.bind(_VERIFIED_SENDER_ACCESS_ADAPTER)
    TOOL_TELEMETRY_CAPTURE_PORT.bind(_TOOL_TELEMETRY_CAPTURE_ADAPTER)
    MCP_HOSTING_ADMIN_FACTORY_PORT.bind(_MCP_HOSTING_ADMIN_FACTORY_ADAPTER)
    PEOPLE_DIRECTORY_LOOKUP_PORT.bind(_PEOPLE_DIRECTORY_LOOKUP_ADAPTER)
    SKILL_ACQUISITION_PORT.bind(_SKILL_ACQUISITION_ADAPTER)
    from custom_agents.access_runtime import ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR
    from runtime_hosting.turn_context import turn_scoped

    turn_scoped(ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR, ())
    MODEL_ENDPOINTS_QUERY_PORT.bind(_MODEL_ENDPOINTS_QUERY_ADAPTER)
    PERSON_MODEL_BUNDLE_PORT.bind(_PERSON_MODEL_BUNDLE_ADAPTER)
    TURN_LOOP_DISPATCH_PORT.bind(_TURN_LOOP_DISPATCH_ADAPTER)
    GENERATED_AGENT_PROVISIONING_PORT.bind(_GENERATED_AGENT_PROVISIONING_ADAPTER)
    INTERNAL_IMPROVEMENT_SCHEDULE_PORT.bind(_INTERNAL_IMPROVEMENT_SCHEDULE_ADAPTER)
    MODEL_OVERRIDE_APPLIER_PORT.bind(_MODEL_OVERRIDE_APPLIER_ADAPTER)
    WORKER_LIMITS_QUERY_PORT.bind(_WORKER_LIMITS_QUERY_ADAPTER)
    AGENT_REQUESTS_PORT.bind(_AGENT_REQUESTS_ADAPTER)
    PROTOCOL1_CONTROL_WORK_PORT.bind(_PROTOCOL1_CONTROL_WORK_ADAPTER)
    TASK_CUSTODY_PORT.bind(_TASK_CUSTODY_ADAPTER)
    WORKER_STEERING_HOLD_PORT.bind(_WORKER_STEERING_HOLD_ADAPTER)
    WORKER_POOL_LIMITS_PORT.bind(_WORKER_POOL_LIMITS_ADAPTER)
    POOL_INTAKE_COOLDOWN_PORT.bind(_POOL_INTAKE_COOLDOWN_ADAPTER)
    WORK_LEDGER_FACTORY_PORT.bind(_WORK_LEDGER_FACTORY_ADAPTER)
    DELEGATED_WORK_RUNTIME_PORT.bind(_DELEGATED_WORK_RUNTIME_ADAPTER)
    PROTOCOL1_WORK_PORT.bind(_PROTOCOL1_WORK_ADAPTER)
    TASK_STEERING_STATE_PORT.bind(_TASK_STEERING_STATE_ADAPTER)
    DELEGATION_PROBE_PORT.bind(_DELEGATION_PROBE_ADAPTER)
    HEARTBEAT_STORE_PORT.bind(_HEARTBEAT_STORE_ADAPTER)
    WORKER_MEDIATION_PORT.bind(_WORKER_MEDIATION_ADAPTER)
    AGENT_LIVENESS_PORT.bind(_AGENT_LIVENESS_ADAPTER)
    PROTOCOL1_DELEGATION_PORT.bind(_PROTOCOL1_DELEGATION_ADAPTER)
    CUSTODY_LOSS_PORT.bind(_CUSTODY_LOSS_ADAPTER)
    WORKING_REQUESTS_PORT.bind(_WORKING_REQUESTS_ADAPTER)
    PROTOCOL1_ROUTING_PORT.bind(_PROTOCOL1_ROUTING_ADAPTER)
    SUBTASK_WATCHDOG_RUNTIME_PORT.bind(_SUBTASK_WATCHDOG_RUNTIME_ADAPTER)
    TASK_RESUME_RUNTIME_PORT.bind(_TASK_RESUME_RUNTIME_ADAPTER)
    RUNTIME_RECOVERY_PORT.bind(_RUNTIME_RECOVERY_ADAPTER)


__all__ = [
    "AGENT_COORDINATION_PORT_SLOTS",
    "wire_agent_coordination_ports",
]

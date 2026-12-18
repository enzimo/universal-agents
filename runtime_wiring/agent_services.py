"""DPc lazy-delegating singleton adapters for cohesive DP6, DP8, and DP12 agent service ports (CP6a, C48-C50)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from access_control._ports import (
    HISTORY_CLEANUP_PORT,
    RUNTIME_RESTART_SERVICE_PORT,
    RUNTIME_SETTINGS_SERVICE_PORT,
)
from access_control.change_service_ports import ChangeServiceHandle
from custom_agents._ports import (
    BROKER_CREDENTIAL_METADATA_PORT,
    CONTEXT_DUMP_MAINTENANCE_PORT,
    CONVERSATION_ATTACHMENTS_PORT,
    CONVERSATION_FINALIZE_PORT,
    RUNTIME_TRACING_PORT,
    TEAM_VIEW_READER_FACTORY_PORT,
    TURN_CALLBACK_FACTORY_PORT,
)
from ua_kernel.credential_scopes import CredentialOwnerScope
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.conversation import (
    CompactionResult,
    LocatedUploadProtocol,
    UnavailableUpload,
    UploadFolderProtocol,
)
from ua_kernel.ports.observation import (
    ContextDumpPruneResultProtocol,
    StrandsCallbackHandler,
    TeamViewReaderHandle,
)


class _BrokerCredentialMetadataAdapter:
    """Lazy-delegating DPc adapter for ``BrokerCredentialMetadataPort`` (DP6 ``secure_tool_broker.credential_catalog``)."""

    def read_credential_metadata_readonly(
        self,
        credential_key: str,
        *,
        scope: CredentialOwnerScope,
        fallback_db_path: Path | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        from secure_tool_broker.credential_catalog import read_credential_metadata_readonly

        return read_credential_metadata_readonly(
            credential_key,
            scope=scope,
            fallback_db_path=fallback_db_path,
            now=now,
        )


class _RuntimeTracingAdapter:
    """Lazy-delegating DPc adapter for ``RuntimeTracingPort`` (DP12 ``custom_agents.otel_runtime``)."""

    def current_trace_context(self) -> tuple[str | None, str | None]:
        from custom_agents.otel_runtime import current_trace_context

        return current_trace_context()

    def start_runtime_span(
        self,
        name: str,
        *,
        enabled: bool,
        attributes: dict[str, Any] | None = None,
    ) -> AbstractContextManager[None]:
        from custom_agents.otel_runtime import start_runtime_span

        return start_runtime_span(name, enabled=enabled, attributes=attributes)


class _ContextDumpMaintenanceAdapter:
    """Lazy-delegating DPc adapter for ``ContextDumpMaintenancePort`` (DP12 ``custom_agents.context_debug_dump``)."""

    def merge_context_debug_dump_config(self, value: Any) -> dict[str, Any]:
        from custom_agents.context_debug_dump import merge_context_debug_dump_config

        return merge_context_debug_dump_config(value)

    def prune_context_dumps(
        self,
        output_dir: Path,
        *,
        retention_days: int | None = None,
        now: float | None = None,
        logger: logging.Logger | None = None,
    ) -> ContextDumpPruneResultProtocol:
        from custom_agents.context_debug_dump import prune_context_dumps

        kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("retention_days", retention_days),
                ("now", now),
                ("logger", logger),
            )
            if v is not None
        }
        return prune_context_dumps(output_dir, **kwargs)


class _TurnCallbackFactoryAdapter:
    """Lazy-delegating DPc adapter for ``TurnCallbackFactoryPort`` (DP12 ``custom_agents.activity_callbacks``)."""

    def create_activity_phase_handler(
        self,
        *,
        emit_activity: Callable[..., None],
        task_id: str | None,
        resolve_name: Any = None,
        is_team_lead: bool = False,
        thinking_debounce_seconds: float | None = None,
        thinking_max_chars: int | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> StrandsCallbackHandler:
        from custom_agents.activity_callbacks import ActivityPhaseCallbackHandler

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("thinking_debounce_seconds", thinking_debounce_seconds),
                ("thinking_max_chars", thinking_max_chars),
                ("monotonic", monotonic),
            )
            if v is not None
        }
        return ActivityPhaseCallbackHandler(
            emit_activity=emit_activity,
            task_id=task_id,
            resolve_name=resolve_name,
            is_team_lead=is_team_lead,
            **optional_kwargs,
        )

    def create_terminal_reasoning_handler(
        self,
        *,
        stream: TextIO | None = None,
        label: str | None = None,
    ) -> StrandsCallbackHandler:
        from custom_agents.activity_callbacks import TerminalReasoningCallbackHandler

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (("stream", stream), ("label", label))
            if v is not None
        }
        return TerminalReasoningCallbackHandler(**optional_kwargs)

    def create_terminal_reasoning_diagnostics_handler(
        self,
        *,
        logger: Any,
        agent_id: str,
        task_id: str | None,
    ) -> StrandsCallbackHandler:
        from custom_agents.activity_callbacks import TerminalReasoningDiagnosticsCallbackHandler

        return TerminalReasoningDiagnosticsCallbackHandler(
            logger=logger,
            agent_id=agent_id,
            task_id=task_id,
        )


class _TeamViewReaderFactoryAdapter:
    """Lazy-delegating DPc adapter for ``TeamViewReaderFactoryPort`` (DP12 ``custom_agents.team_view_reader``)."""

    def create_team_view_reader(
        self,
        team: str,
        *,
        records_fn: Callable[[], Any] | None = None,
        trust_fn: Callable[[], Any] | None = None,
        fetch_trust_fn: Callable[[bytes], Awaitable[bool]] | None = None,
        clock: Callable[[], datetime] | None = None,
        max_inactive_sequences: int | None = None,
        max_cursors: int | None = None,
        liveness_interval_seconds: float | None = None,
        logger: logging.Logger | None = None,
    ) -> TeamViewReaderHandle:
        from custom_agents.team_view_reader import TeamViewReader

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("records_fn", records_fn),
                ("trust_fn", trust_fn),
                ("fetch_trust_fn", fetch_trust_fn),
                ("clock", clock),
                ("max_inactive_sequences", max_inactive_sequences),
                ("max_cursors", max_cursors),
                ("liveness_interval_seconds", liveness_interval_seconds),
                ("logger", logger),
            )
            if v is not None
        }
        return TeamViewReader(team, **optional_kwargs)


class _ConversationAttachmentsAdapter:
    """Lazy-delegating DPc adapter for ``ConversationAttachmentsPort`` (DP8 ``custom_agents.conversation_attachments``)."""

    def task_attachments_inventory(
        self,
        task_manager: Any,
        task_info: Any,
        conversation_store: Any,
        *,
        is_team_lead: bool,
        exclude_ids: Iterable[str] = (),
    ) -> str:
        from custom_agents.conversation_attachments import TaskAttachments, inventory_text

        return inventory_text(
            TaskAttachments.for_task(
                task_manager,
                task_info,
                conversation_store,
                is_team_lead=is_team_lead,
            ),
            exclude_ids=exclude_ids,
        )

    def locate_upload(
        self,
        attachment: Any,
        upload_folder: UploadFolderProtocol | None = None,
        *,
        task_id: str,
        conversation_id: str | None,
        blob_store: Any = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> LocatedUploadProtocol | UnavailableUpload:
        from custom_agents.conversation_attachments import UploadFolder, locate_upload

        resolved_folder = (
            upload_folder if isinstance(upload_folder, UploadFolder) or upload_folder is None else UploadFolder(upload_folder.path)
        )
        return locate_upload(
            attachment,
            resolved_folder,
            task_id=task_id,
            conversation_id=conversation_id,
            blob_store=blob_store,
            loop=loop,
        )

    def resolve_agent_blob_store(
        self,
        agent: Any,
    ) -> tuple[Any | None, asyncio.AbstractEventLoop | None]:
        from custom_agents.conversation_attachments import resolve_agent_blob_store

        return resolve_agent_blob_store(agent)


class _ConversationFinalizeAdapter:
    """Lazy-delegating DPc adapter for ``ConversationFinalizePort`` (DP8 ``custom_agents.conversation_runtime``)."""

    def maybe_notify_conversation_summary_trimmed(
        self,
        *,
        conversation_store: Any,
        conversation_id: str | None,
        compaction_result: CompactionResult,
        task_id: str | None,
        parent_task_id: str | None,
        msg_meta: Any,
        msg_header: Any,
        agent_id: str,
        agent_name: str | None,
        publish: Callable[..., Awaitable[Any]] | None,
        operations_runtime: Any = None,
        logger: logging.Logger | None = None,
    ) -> Awaitable[bool]:
        from custom_agents.conversation_runtime import maybe_notify_conversation_summary_trimmed

        optional_kwargs: dict[str, Any] = {
            k: v
            for k, v in (
                ("operations_runtime", operations_runtime),
                ("logger", logger),
            )
            if v is not None
        }
        return maybe_notify_conversation_summary_trimmed(
            conversation_store=conversation_store,
            conversation_id=conversation_id,
            compaction_result=compaction_result,
            task_id=task_id,
            parent_task_id=parent_task_id,
            msg_meta=msg_meta,
            msg_header=msg_header,
            agent_id=agent_id,
            agent_name=agent_name,
            publish=publish,
            **optional_kwargs,
        )

    def finalize_conversation_turn(
        self,
        *,
        conversation_store: Any,
        conversation_compactor: Any,
        conversation_artifact_offloader: Any,
        strands_messages: list[dict[str, Any]],
        task_manager: Any,
        task_info: Any,
        task_status: str,
        logger: logging.Logger,
        agent_id: str,
        team_id: str | None,
        named_agent_type: str | None,
        summary_generator: Any = None,
        publish: Callable[..., Awaitable[Any]] | None = None,
        agent_name: str | None = None,
    ) -> Awaitable[None]:
        from custom_agents.conversation_runtime import finalize_conversation_turn

        return finalize_conversation_turn(
            conversation_store=conversation_store,
            conversation_compactor=conversation_compactor,
            conversation_artifact_offloader=conversation_artifact_offloader,
            strands_messages=strands_messages,
            task_manager=task_manager,
            task_info=task_info,
            task_status=task_status,
            logger=logger,
            agent_id=agent_id,
            team_id=team_id,
            named_agent_type=named_agent_type,
            summary_generator=summary_generator,
            publish=publish,
            agent_name=agent_name,
        )


class _HistoryCleanupAdapter:
    """Lazy-delegating DPc adapter for ``HistoryCleanupPort`` (DP8 ``custom_agents.history_cleanup``)."""

    def create_history_cleanup_service(self, agent: Any) -> ChangeServiceHandle:
        from custom_agents.history_cleanup import HistoryCleanupService

        return HistoryCleanupService(agent)


class _RuntimeRestartServiceAdapter:
    """Lazy-delegating DPc adapter for ``RuntimeRestartServicePort`` (DP9s ``custom_agents.runtime_restart_service``)."""

    def create_runtime_restart_service(self, agent: Any) -> ChangeServiceHandle:
        from custom_agents.runtime_restart_service import RuntimeRestartService

        return RuntimeRestartService(agent)


class _RuntimeSettingsServiceAdapter:
    """Lazy-delegating DPc adapter for ``RuntimeSettingsServicePort`` (DP9s ``custom_agents.runtime_settings_service``)."""

    def create_runtime_settings_service(self, agent: Any) -> ChangeServiceHandle:
        from custom_agents.runtime_settings_service import RuntimeSettingsService

        return RuntimeSettingsService(agent)


_BROKER_CREDENTIAL_METADATA_ADAPTER = _BrokerCredentialMetadataAdapter()
_RUNTIME_TRACING_ADAPTER = _RuntimeTracingAdapter()
_CONTEXT_DUMP_MAINTENANCE_ADAPTER = _ContextDumpMaintenanceAdapter()
_TURN_CALLBACK_FACTORY_ADAPTER = _TurnCallbackFactoryAdapter()
_TEAM_VIEW_READER_FACTORY_ADAPTER = _TeamViewReaderFactoryAdapter()
_CONVERSATION_ATTACHMENTS_ADAPTER = _ConversationAttachmentsAdapter()
_CONVERSATION_FINALIZE_ADAPTER = _ConversationFinalizeAdapter()
_HISTORY_CLEANUP_ADAPTER = _HistoryCleanupAdapter()
_RUNTIME_RESTART_SERVICE_ADAPTER = _RuntimeRestartServiceAdapter()
_RUNTIME_SETTINGS_SERVICE_ADAPTER = _RuntimeSettingsServiceAdapter()

AGENT_SERVICES_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    BROKER_CREDENTIAL_METADATA_PORT,
    RUNTIME_TRACING_PORT,
    CONTEXT_DUMP_MAINTENANCE_PORT,
    TURN_CALLBACK_FACTORY_PORT,
    TEAM_VIEW_READER_FACTORY_PORT,
    CONVERSATION_ATTACHMENTS_PORT,
    CONVERSATION_FINALIZE_PORT,
    HISTORY_CLEANUP_PORT,
    RUNTIME_RESTART_SERVICE_PORT,
    RUNTIME_SETTINGS_SERVICE_PORT,
)


def wire_agent_services_ports() -> None:
    """Bind all cohesive DP6, DP8, DP9s, and DP12 agent-service PortSlots with stable singletons."""
    BROKER_CREDENTIAL_METADATA_PORT.bind(_BROKER_CREDENTIAL_METADATA_ADAPTER)
    RUNTIME_TRACING_PORT.bind(_RUNTIME_TRACING_ADAPTER)
    CONTEXT_DUMP_MAINTENANCE_PORT.bind(_CONTEXT_DUMP_MAINTENANCE_ADAPTER)
    TURN_CALLBACK_FACTORY_PORT.bind(_TURN_CALLBACK_FACTORY_ADAPTER)
    TEAM_VIEW_READER_FACTORY_PORT.bind(_TEAM_VIEW_READER_FACTORY_ADAPTER)
    CONVERSATION_ATTACHMENTS_PORT.bind(_CONVERSATION_ATTACHMENTS_ADAPTER)
    CONVERSATION_FINALIZE_PORT.bind(_CONVERSATION_FINALIZE_ADAPTER)
    HISTORY_CLEANUP_PORT.bind(_HISTORY_CLEANUP_ADAPTER)
    RUNTIME_RESTART_SERVICE_PORT.bind(_RUNTIME_RESTART_SERVICE_ADAPTER)
    RUNTIME_SETTINGS_SERVICE_PORT.bind(_RUNTIME_SETTINGS_SERVICE_ADAPTER)


__all__ = [
    "AGENT_SERVICES_PORT_SLOTS",
    "wire_agent_services_ports",
]

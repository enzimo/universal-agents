"""DPc lazy-delegating singleton adapters for DP6, DP8, and DP12 agent service ports (CP6a)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from custom_agents._ports import (
    BROKER_CREDENTIAL_METADATA_PORT,
    CONVERSATION_TURN_PORT,
    OBSERVATION_TELEMETRY_PORT,
)
from ua_kernel.credential_scopes import CredentialOwnerScope
from ua_kernel.port_slot import PortSlot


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


class _ObservationTelemetryAdapter:
    """Lazy-delegating DPc adapter for ``ObservationTelemetryPort`` (DP12 observation/telemetry modules)."""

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

    def merge_context_debug_dump_config(self, value: Any) -> dict[str, Any]:
        from custom_agents.context_debug_dump import merge_context_debug_dump_config

        return merge_context_debug_dump_config(value)

    def prune_context_dumps(
        self,
        output_dir: Path,
        *,
        retention_days: int = 14,
        now: float | None = None,
        logger: logging.Logger | None = None,
    ) -> Any:
        from custom_agents.context_debug_dump import prune_context_dumps

        return prune_context_dumps(
            output_dir,
            retention_days=retention_days,
            now=now,
            logger=logger,
        )

    def create_team_view_reader(
        self,
        team: str,
        *,
        records_fn: Callable[[], Any] | None = None,
        trust_fn: Callable[[], Any] | None = None,
        fetch_trust_fn: Callable[[bytes], Awaitable[bool]] | None = None,
        clock: Callable[[], datetime] | None = None,
        max_inactive_sequences: int = 10_000,
        max_cursors: int = 2_048,
        liveness_interval_seconds: float = 5.0,
        logger: logging.Logger | None = None,
    ) -> Any:
        from custom_agents.team_view_reader import TeamViewReader

        kwargs: dict[str, Any] = {
            "records_fn": records_fn,
            "trust_fn": trust_fn,
            "fetch_trust_fn": fetch_trust_fn,
            "max_inactive_sequences": max_inactive_sequences,
            "max_cursors": max_cursors,
            "liveness_interval_seconds": liveness_interval_seconds,
        }
        if clock is not None:
            kwargs["clock"] = clock
        if logger is not None:
            kwargs["logger"] = logger
        return TeamViewReader(team, **kwargs)

    def create_activity_phase_handler(
        self,
        *,
        emit_activity: Callable[..., None],
        task_id: str | None,
        resolve_name: Any = None,
        is_team_lead: bool = False,
        thinking_debounce_seconds: float = 1.5,
        thinking_max_chars: int = 180,
        monotonic: Callable[[], float] | None = None,
    ) -> Any:
        from custom_agents.activity_callbacks import ActivityPhaseCallbackHandler

        kwargs: dict[str, Any] = {
            "emit_activity": emit_activity,
            "task_id": task_id,
            "resolve_name": resolve_name,
            "is_team_lead": is_team_lead,
            "thinking_debounce_seconds": thinking_debounce_seconds,
            "thinking_max_chars": thinking_max_chars,
        }
        if monotonic is not None:
            kwargs["monotonic"] = monotonic
        return ActivityPhaseCallbackHandler(**kwargs)

    def create_terminal_reasoning_handler(
        self,
        *,
        stream: TextIO | None = None,
        label: str = "[provider reasoning] ",
    ) -> Any:
        from custom_agents.activity_callbacks import TerminalReasoningCallbackHandler

        return TerminalReasoningCallbackHandler(stream=stream, label=label)

    def create_terminal_reasoning_diagnostics_handler(
        self,
        *,
        logger: Any,
        agent_id: str,
        task_id: str | None,
    ) -> Any:
        from custom_agents.activity_callbacks import TerminalReasoningDiagnosticsCallbackHandler

        return TerminalReasoningDiagnosticsCallbackHandler(
            logger=logger,
            agent_id=agent_id,
            task_id=task_id,
        )


class _ConversationTurnAdapter:
    """Lazy-delegating DPc adapter for ``ConversationTurnPort`` (DP8 conversation modules)."""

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
        upload_folder: Any = None,
        *,
        task_id: str,
        conversation_id: str | None,
        blob_store: Any = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> Any:
        from custom_agents.conversation_attachments import locate_upload

        return locate_upload(
            attachment,
            upload_folder,
            task_id=task_id,
            conversation_id=conversation_id,
            blob_store=blob_store,
            loop=loop,
        )

    def is_unavailable_upload(self, located: Any) -> bool:
        from custom_agents.conversation_attachments import UnavailableUpload

        return isinstance(located, UnavailableUpload)

    def resolve_agent_blob_store(
        self,
        agent: Any,
    ) -> tuple[Any | None, asyncio.AbstractEventLoop | None]:
        from custom_agents.conversation_attachments import resolve_agent_blob_store

        return resolve_agent_blob_store(agent)

    def maybe_notify_conversation_summary_trimmed(
        self,
        *,
        conversation_store: Any,
        conversation_id: str | None,
        compaction_result: Any,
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

        kwargs: dict[str, Any] = {
            "conversation_store": conversation_store,
            "conversation_id": conversation_id,
            "compaction_result": compaction_result,
            "task_id": task_id,
            "parent_task_id": parent_task_id,
            "msg_meta": msg_meta,
            "msg_header": msg_header,
            "agent_id": agent_id,
            "agent_name": agent_name,
            "publish": publish,
            "operations_runtime": operations_runtime,
        }
        if logger is not None:
            kwargs["logger"] = logger
        return maybe_notify_conversation_summary_trimmed(**kwargs)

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

    def create_history_cleanup_service(self, agent: Any) -> Any:
        from custom_agents.history_cleanup import HistoryCleanupService

        return HistoryCleanupService(agent)


_BROKER_CREDENTIAL_METADATA_ADAPTER = _BrokerCredentialMetadataAdapter()
_OBSERVATION_TELEMETRY_ADAPTER = _ObservationTelemetryAdapter()
_CONVERSATION_TURN_ADAPTER = _ConversationTurnAdapter()

AGENT_SERVICES_PORT_SLOTS: tuple[PortSlot[Any], ...] = (
    BROKER_CREDENTIAL_METADATA_PORT,
    OBSERVATION_TELEMETRY_PORT,
    CONVERSATION_TURN_PORT,
)


def wire_agent_services_ports() -> None:
    """Bind all DP6, DP8, and DP12 agent-service PortSlots with stable singletons (CP6a)."""
    BROKER_CREDENTIAL_METADATA_PORT.bind(_BROKER_CREDENTIAL_METADATA_ADAPTER)
    OBSERVATION_TELEMETRY_PORT.bind(_OBSERVATION_TELEMETRY_ADAPTER)
    CONVERSATION_TURN_PORT.bind(_CONVERSATION_TURN_ADAPTER)


__all__ = [
    "AGENT_SERVICES_PORT_SLOTS",
    "wire_agent_services_ports",
]

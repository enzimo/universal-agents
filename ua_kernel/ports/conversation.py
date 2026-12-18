"""Cohesive cross-layer port Protocols for conversation attachments, turn finalization, and history cleanup (C48, C49)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, TypeGuard

CONVERSATION_ATTACHMENTS_SECTION = "conversation_attachments"


@dataclass
class CompactionResult:
    compacted: bool
    token_estimate: int
    prompt_context: str
    context_epoch_id: Optional[str] = None
    through_turn_index: Optional[int] = None
    preserved_suffix_start_turn: Optional[int] = None
    summary_trimmed: bool = False
    summary_trim_already_warned: bool = False


class UploadFolderProtocol(Protocol):
    """Host upload folder handle (``custom_agents.conversation_attachments.UploadFolder``)."""

    @property
    def path(self) -> Path: ...


class LocatedUploadProtocol(Protocol):
    """Verified upload reference returned by ``ConversationAttachmentsPort.locate_upload``."""

    @property
    def path(self) -> Path: ...

    @property
    def size_bytes(self) -> int: ...

    async def read_bytes_async(self, *, max_bytes: int) -> bytes: ...


class UnavailableUploadProtocol(Protocol):
    """Refusal descriptor returned by ``ConversationAttachmentsPort.locate_upload`` when an upload is unavailable."""

    @property
    def reason(self) -> str: ...

    @property
    def message(self) -> str: ...


class HistoryCleanupServiceHandle(Protocol):
    """Staged history clean-up service handle (``custom_agents.history_cleanup.HistoryCleanupService``)."""

    def describe(self, change_id: str) -> Any: ...

    def apply(self, change_id: str, approval: Any) -> dict[str, Any]: ...


class ConversationAttachmentsPort(Protocol):
    """Port implemented by ``custom_agents.conversation_attachments`` (DP8) for attachment inventories and blob reads."""

    def task_attachments_inventory(
        self,
        task_manager: Any,
        task_info: Any,
        conversation_store: Any,
        *,
        is_team_lead: bool,
        exclude_ids: Iterable[str] = (),
    ) -> str: ...

    def locate_upload(
        self,
        attachment: Any,
        upload_folder: UploadFolderProtocol | None = None,
        *,
        task_id: str,
        conversation_id: str | None,
        blob_store: Any = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> LocatedUploadProtocol | UnavailableUploadProtocol: ...

    def is_unavailable_upload(self, located: object) -> TypeGuard[UnavailableUploadProtocol]: ...

    def resolve_agent_blob_store(
        self,
        agent: Any,
    ) -> tuple[Any | None, asyncio.AbstractEventLoop | None]: ...


class ConversationFinalizePort(Protocol):
    """Port implemented by ``custom_agents.conversation_runtime`` (DP8) for turn finalization and summary notices."""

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
    ) -> Awaitable[bool]: ...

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
    ) -> Awaitable[None]: ...


class HistoryCleanupPort(Protocol):
    """Port implemented by ``custom_agents.history_cleanup`` (DP8) for change-approval clean-up execution."""

    def create_history_cleanup_service(self, agent: Any) -> HistoryCleanupServiceHandle: ...


__all__ = [
    "CONVERSATION_ATTACHMENTS_SECTION",
    "CompactionResult",
    "ConversationAttachmentsPort",
    "ConversationFinalizePort",
    "HistoryCleanupPort",
    "HistoryCleanupServiceHandle",
    "LocatedUploadProtocol",
    "UnavailableUploadProtocol",
    "UploadFolderProtocol",
]

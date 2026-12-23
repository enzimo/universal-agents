"""Cohesive cross-layer port Protocols for conversation attachments, turn finalization, and history cleanup (C48, C49)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

CONVERSATION_ATTACHMENTS_SECTION = "conversation_attachments"
MAX_SYNOPSIS_LIST_ENTRIES = 40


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
    quality_degraded: bool = False
    topic_count: int = 0
    compacted_turn_count: int = 0
    warm_compaction_attempted: bool = False
    warm_compaction_cache_read_tokens: int = 0
    warm_compaction_used: bool = False
    layer2_rebaked: bool = False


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


@dataclass(frozen=True)
class UnavailableUpload:
    """Why an upload cannot be read here (``UPLOAD_*``), with a plain explanation for the model."""

    reason: str
    message: str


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
    ) -> LocatedUploadProtocol | UnavailableUpload: ...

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
        agent: Any,
        summary_generator: Any = None,
        publish: Callable[..., Awaitable[Any]] | None = None,
        agent_name: str | None = None,
    ) -> Awaitable[None]: ...


__all__ = [
    "CONVERSATION_ATTACHMENTS_SECTION",
    "MAX_SYNOPSIS_LIST_ENTRIES",
    "CompactionResult",
    "ConversationAttachmentsPort",
    "ConversationFinalizePort",
    "LocatedUploadProtocol",
    "UnavailableUpload",
    "UploadFolderProtocol",
]

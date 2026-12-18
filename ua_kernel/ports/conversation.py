"""Cross-layer DTO, constant, and port Protocol for DP8 conversation compaction, attachments, and cleanup (CP6a)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

CONVERSATION_ATTACHMENTS_SECTION = "conversation_attachments"


@dataclass
class CompactionResult:
    compacted: bool
    token_estimate: int
    prompt_context: str
    context_epoch_id: str | None = None
    through_turn_index: int | None = None
    preserved_suffix_start_turn: int | None = None
    summary_trimmed: bool = False
    summary_trim_already_warned: bool = False


class ConversationTurnPort(Protocol):
    """Port implemented by DP8 conversation modules (``conversation_attachments``, ``conversation_runtime``, ``history_cleanup``)."""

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
        upload_folder: Any = None,
        *,
        task_id: str,
        conversation_id: str | None,
        blob_store: Any = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> Any: ...

    def is_unavailable_upload(self, located: Any) -> bool: ...

    def resolve_agent_blob_store(
        self,
        agent: Any,
    ) -> tuple[Any | None, asyncio.AbstractEventLoop | None]: ...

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

    def create_history_cleanup_service(self, agent: Any) -> Any: ...


__all__ = [
    "CONVERSATION_ATTACHMENTS_SECTION",
    "CompactionResult",
    "ConversationTurnPort",
]

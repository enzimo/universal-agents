"""Narrow cross-layer port Protocols and constants for saved Ask conversation page deletion."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any, Optional, Protocol

SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP = "history_cleanup"
SAVED_ASK_DELETE_REASON_PERSON_REMOVAL = "person_removal"
SAVED_ASK_PERMANENT_DELETE_REASONS: frozenset[str] = frozenset(
    {SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP, SAVED_ASK_DELETE_REASON_PERSON_REMOVAL}
)


class DeletedSavedAskPagesProtocol(Protocol):
    """Structural view of ``custom_messages.records.knowledge.DeletedSavedAskPages``."""

    @property
    def pages_deleted(self) -> int: ...

    @property
    def revisions_deleted(self) -> int: ...

    @property
    def notes_deleted(self) -> int: ...

    @property
    def links_deleted(self) -> int: ...

    @property
    def redirects_deleted(self) -> int: ...

    @property
    def events_deleted(self) -> int: ...

    @property
    def page_ids(self) -> tuple[str, ...]: ...

    @property
    def slugs(self) -> tuple[str, ...]: ...


class SavedAskPageDeleterHandle(Protocol):
    """Narrow handle over ``knowledge_base.service.KnowledgeService`` for permanent saved-Ask deletion."""

    def permanently_delete_saved_ask_pages(
        self,
        *,
        team_id: str,
        owner_person_id: str,
        reason: str,
        page_ids: Optional[Sequence[str]] = None,
    ) -> DeletedSavedAskPagesProtocol: ...


class SavedAskPageDeleterFactoryPort(Protocol):
    """Port implemented by ``knowledge_base.service`` (DP8) to open a ``SavedAskPageDeleterHandle`` when knowledge tables exist."""

    def create_saved_ask_page_deleter(
        self,
        storage: Any,
        *,
        clock: Callable[[], datetime],
    ) -> Optional[SavedAskPageDeleterHandle]: ...


__all__ = [
    "DeletedSavedAskPagesProtocol",
    "SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP",
    "SAVED_ASK_DELETE_REASON_PERSON_REMOVAL",
    "SAVED_ASK_PERMANENT_DELETE_REASONS",
    "SavedAskPageDeleterFactoryPort",
    "SavedAskPageDeleterHandle",
]

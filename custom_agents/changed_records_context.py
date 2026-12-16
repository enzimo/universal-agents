"""Turn-start changed-record context line (R1d, coordination plan §7.10).

Before each model turn for an open request, queries ``storage.change_ledger.unnoticed_changes``
for records this request has already changed or seen a conflict brief for that another
counted writer subsequently modified. Renders one bounded, sanitized line and returns a
commit callback that advances ``change_reviews.noticed_position`` once assembly succeeds
so each change is announced at most once (while provider-overflow retries reuse the cached
line in ``DefaultContextEngine``).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from custom_agents.change_writers import verified_work_for_meta
from custom_messages.enums import ChangeRecordKind
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger import (
    UnnoticedChange,
    advance_noticed_positions,
    unnoticed_changes,
)
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres
from storage.read_only import repositories_are_read_only
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite

logger = logging.getLogger(__name__)

MAX_CHANGED_RECORDS_SHOWN = 8
_MAX_LABEL_CHARS = 80
_CONTROL_WS_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f]+")

_KIND_LABELS: dict[ChangeRecordKind, str] = {
    ChangeRecordKind.KNOWLEDGE_PAGE: "knowledge page",
    ChangeRecordKind.MEMORY_FACT: "memory fact",
    ChangeRecordKind.SCHEDULE: "schedule",
    ChangeRecordKind.OBJECTIVE: "Objective",
    ChangeRecordKind.HEARTBEAT_ITEM: "heartbeat item",
    ChangeRecordKind.FILE: "file",
}


@dataclass(frozen=True)
class ChangedRecordsContext:
    """Rendered R1d turn-start line plus its post-assembly cursor commit callback."""

    text: str = ""
    commit: Optional[Callable[[], None]] = None


_SENSITIVE_CONTENT = SensitiveContentRules()


def _sanitize_label(raw: str) -> str:
    cleaned = _CONTROL_WS_RE.sub(" ", str(raw or "")).strip()
    if _SENSITIVE_CONTENT.scan(cleaned).is_blocked:
        return "record"
    # Neutralize quote/markdown header characters so untrusted labels cannot inject prompt sections.
    cleaned = cleaned.replace('"', "'").replace("#", "")
    if len(cleaned) > _MAX_LABEL_CHARS:
        cleaned = f"{cleaned[: _MAX_LABEL_CHARS - 1]}…"
    return cleaned or "record"


def render_changed_records_line(items: list[UnnoticedChange]) -> str:
    """Format unnoticed changes as a single bounded, plain-language prompt line."""

    if not items:
        return ""
    parts: list[str] = []
    for item in items[:MAX_CHANGED_RECORDS_SHOWN]:
        kind_text = _KIND_LABELS.get(item.record.kind, item.record.kind.value)
        label = _sanitize_label(item.record_label or item.record.key)
        writer_text = _CONTROL_WS_RE.sub(" ", str(item.writer_label or "another writer")).strip()
        parts.append(f'{kind_text} "{label}" ({writer_text})')
    return (
        "Changed since your last step: "
        + "; ".join(parts)
        + ". Re-read any record you still plan to change."
    )


def _dialect_for(settings: StorageSettings) -> SqlDialect:
    return POSTGRES if settings.backend == STORAGE_BACKEND_POSTGRES else SQLITE


def _connect(settings: StorageSettings) -> Any:
    if settings.backend == STORAGE_BACKEND_POSTGRES and settings.postgres_dsn:
        return connect_postgres(settings.postgres_dsn)
    if settings.backend == STORAGE_BACKEND_SQLITE and settings.sqlite_path:
        return connect_sqlite(settings.sqlite_path, logger=logger)
    return None


def build_changed_records_context(
    *,
    storage_settings: Optional[StorageSettings],
    team_id: str,
    request_id: str,
    person_id: str,
    limit: int = MAX_CHANGED_RECORDS_SHOWN,
) -> ChangedRecordsContext:
    """Query unnoticed changes for one open request and build its R1d line + commit callback."""

    if not storage_settings or not team_id or not request_id:
        return ChangedRecordsContext()
    if storage_settings.backend not in (STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES):
        return ChangedRecordsContext()
    if storage_settings.backend == STORAGE_BACKEND_SQLITE and not storage_settings.sqlite_path:
        return ChangedRecordsContext()
    if storage_settings.backend == STORAGE_BACKEND_POSTGRES and not storage_settings.postgres_dsn:
        return ChangedRecordsContext()

    dialect = _dialect_for(storage_settings)
    try:
        with _connect(storage_settings) as conn:
            items = unnoticed_changes(
                conn,
                dialect,
                team_id=team_id,
                request_id=request_id,
                person_id=person_id,
                limit=limit,
            )
    except Exception as exc:
        # Fresh stores that have never created change_ledger tables have no unnoticed changes.
        if "no such table" in str(exc).lower() or "does not exist" in str(exc).lower():
            return ChangedRecordsContext()
        logger.warning(
            "Could not inspect changed records for turn-start context. "
            "event=changed_records_context_read_failed team_id=%s request_id=%s",
            team_id,
            request_id,
            exc_info=True,
        )
        return ChangedRecordsContext()

    if not items:
        return ChangedRecordsContext()

    text = render_changed_records_line(items)
    positions = {item.record: item.latest_position for item in items}

    def _commit() -> None:
        if repositories_are_read_only():
            return
        try:
            with _connect(storage_settings) as conn:
                conn.begin_write()
                advance_noticed_positions(
                    conn,
                    dialect,
                    team_id=team_id,
                    request_id=request_id,
                    person_id=person_id,
                    positions=positions,
                    now=datetime.now(timezone.utc),
                )
                conn.commit()
        except Exception:
            logger.warning(
                "Could not advance noticed positions after turn-start context assembly. "
                "event=changed_records_context_commit_failed team_id=%s request_id=%s",
                team_id,
                request_id,
                exc_info=True,
            )

    return ChangedRecordsContext(text=text, commit=_commit)


def build_changed_records_context_for_agent(agent: Any, meta: Any) -> ChangedRecordsContext:
    """Build the R1d turn-start context line for ``agent``'s turn described by ``meta``."""

    if agent is None or meta is None:
        return ChangedRecordsContext()
    work = verified_work_for_meta(agent, meta)
    if not work.conflict_checks or not work.request_id:
        return ChangedRecordsContext()
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    tm = getattr(agent, "task_manager", None)
    settings = getattr(tm, "storage_settings", None)
    if not team_id or not isinstance(settings, StorageSettings):
        return ChangedRecordsContext()
    return build_changed_records_context(
        storage_settings=settings,
        team_id=team_id,
        request_id=work.request_id,
        person_id=work.person_id,
    )


__all__ = [
    "ChangedRecordsContext",
    "MAX_CHANGED_RECORDS_SHOWN",
    "build_changed_records_context",
    "build_changed_records_context_for_agent",
    "render_changed_records_line",
]

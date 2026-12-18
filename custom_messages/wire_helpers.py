"""Shared wire-formatting and contract-pattern helpers (DT layer)."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Optional

from custom_messages.contracts.task_v1 import Task, TaskQuery

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.ids import AGENT_TYPE
from custom_messages.wire.values import parse_timestamp
from custom_messages.wire_text import (
    AGENT_ID_RE,
    DEFAULT_MESSAGE_MAX_CHARS,
    short_text,
    utc,
)

AGENT_TYPE_RE = re.compile(rf"\A[A-Za-z0-9][A-Za-z0-9_-]{{0,{AGENT_TYPE.cap - 1}}}\Z")
RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")

DEFAULT_EMPTY_MESSAGE_FALLBACK = "Request could not be completed."


def message_reply(outcome: str, message: str, **extra: Any) -> dict[str, Any]:
    """Build a standard contract reply carrying ``outcome``, bounded non-empty ``message``, and extra fields."""

    reply: dict[str, Any] = {
        "outcome": outcome,
        "message": short_text(
            message,
            max_len=DEFAULT_MESSAGE_MAX_CHARS,
            fallback=DEFAULT_EMPTY_MESSAGE_FALLBACK,
        ),
    }
    reply.update(extra)
    return reply


def valid_record_id(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and RECORD_ID_RE.fullmatch(text) else None


def valid_agent_id(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and AGENT_ID_RE.fullmatch(text) else None


def valid_agent_type(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and AGENT_TYPE_RE.fullmatch(text) else None


def record_busy_reply(details: Mapping[str, Any], message: str) -> Optional[dict[str, Any]]:
    """Build a schema-valid ``record_busy`` reply from ``ChangeRefused.details``, or ``None`` if ``retry_at`` is invalid."""

    raw_retry = details.get("retry_at")
    if isinstance(raw_retry, datetime):
        retry_at = format_timestamp(utc(raw_retry))
    elif isinstance(raw_retry, str) and raw_retry.strip():
        try:
            retry_at = format_timestamp(utc(parse_timestamp(raw_retry.strip())))
        except (TypeError, ValueError):
            return None
    else:
        return None
    reply: dict[str, Any] = {
        "outcome": "record_busy",
        "retry_at": retry_at,
        "message": short_text(message, max_len=DEFAULT_MESSAGE_MAX_CHARS, fallback="That record is currently claimed."),
    }
    claim = details.get("claim")
    if isinstance(claim, dict):
        reply["claim"] = claim
    return reply


def task_response_root_task_id(
    resolve_root: Callable[[Optional[str]], Optional[str]], task: Task
) -> Optional[str]:
    """Resolve the root task id for a completed/failed task response."""

    return resolve_root(task.parent_task_id or task.task_id)


def task_query_response_root_task_id(
    resolve_root: Callable[[Optional[str]], Optional[str]], query: TaskQuery
) -> Optional[str]:
    """Resolve the root task id for a task-query response."""

    return resolve_root(query.parent_task_id)


__all__ = [
    "AGENT_TYPE_RE",
    "DEFAULT_EMPTY_MESSAGE_FALLBACK",
    "RECORD_ID_RE",
    "message_reply",
    "record_busy_reply",
    "task_query_response_root_task_id",
    "task_response_root_task_id",
    "valid_agent_id",
    "valid_agent_type",
    "valid_record_id",
]

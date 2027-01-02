"""Pure attachment-path parsing helpers shared across gateway, agent, and tool checks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from custom_messages.contracts.delivery_v1 import UserNotificationAttachment


def coerce_attachment_items(raw_attachments: Any) -> tuple[list[Any], str | None]:
    """Normalize ``notify_user`` attachment inputs into raw items or a parse error."""
    if raw_attachments in (None, "", []):
        return [], None
    if isinstance(raw_attachments, str):
        rendered = raw_attachments.strip()
        if not rendered:
            return [], None
        if rendered.startswith("[") or rendered.startswith("{"):
            try:
                decoded = json.loads(rendered)
            except (ValueError, RecursionError) as exc:
                # Also an integer of more than 4,300 digits (a plain ValueError) and deep nesting.
                return [], f"attachments must be a list, path string, or JSON object/list: {exc}"
            raw_attachments = decoded
        else:
            return [rendered], None
    if isinstance(raw_attachments, UserNotificationAttachment):
        return [raw_attachments], None
    if isinstance(raw_attachments, Mapping):
        return [dict(raw_attachments)], None
    if isinstance(raw_attachments, (list, tuple)):
        return list(raw_attachments), None
    return [], "attachments must be a list of attachment objects or path strings."


def extract_attachment_paths(raw_attachments: Any) -> tuple[list[tuple[int, str]], str | None]:
    """Extract ``(index, raw_path)`` entries from ``notify_user`` attachment input, or a parse error.

    Shared by ``custom_tools.providers.communication._precheck_attachment_access``
    and ``custom_agents.call_access_checks._plan_notify_user`` so both parse
    string, JSON-string, mapping, ``UserNotificationAttachment``, and sparse
    list inputs identically.
    """
    items, coerce_error = coerce_attachment_items(raw_attachments)
    if coerce_error:
        return [], coerce_error
    paths: list[tuple[int, str]] = []
    for index, raw in enumerate(items):
        payload = raw.model_dump() if isinstance(raw, UserNotificationAttachment) else raw
        if isinstance(payload, str):
            payload = {"path": payload}
        if not isinstance(payload, Mapping):
            continue
        raw_path = str(payload.get("path") or "").strip()
        if not raw_path:
            continue
        paths.append((index, raw_path))
    return paths, None


__all__ = ["coerce_attachment_items", "extract_attachment_paths"]

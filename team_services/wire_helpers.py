"""Shared coordination wire-formatting helpers for ``team_services`` (``shared_work`` and ``tasks``)."""

from __future__ import annotations

from typing import Any

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire_text import short_text, utc
from storage.coordination_check_queries import (
    DEFAULT_COORDINATION_REASON,
    DEFAULT_COORDINATION_TITLE,
)


def coordination_claim_wire(claim: Any) -> dict[str, Any]:
    """Build the frozen ``common.$defs.coordination_claim`` wire dict shared by ``shared_work`` and ``tasks.inventory`` (C34)."""

    from storage.coordination_repository import MAX_RESOURCES_PER_CALL, parse_utc

    return {
        "claim_id": str(claim.claim_id),
        "resources": list(claim.resources)[:MAX_RESOURCES_PER_CALL],
        "ends_at": format_timestamp(utc(parse_utc(claim.ends_at_utc))),
        "extensions_left": int(claim.extensions_left),
        "reason": short_text(claim.reason, max_len=500, fallback=DEFAULT_COORDINATION_REASON),
    }


def coordination_wait_target_wire(wait: Any, *, title: str = "") -> dict[str, Any]:
    """Build the frozen ``common.$defs.coordination_wait_target`` wire dict shared by ``shared_work`` and ``tasks.inventory`` (C34)."""

    if wait.target_type == "request":
        return {
            "type": "request",
            "root_task_id": str(wait.target_root_task_id or wait.target_request_id),
            "title": short_text(title, max_len=200, fallback=DEFAULT_COORDINATION_TITLE),
        }
    return {"type": "resource", "resource": str(wait.resource_key)}


__all__ = [
    "coordination_claim_wire",
    "coordination_wait_target_wire",
]

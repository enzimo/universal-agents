"""Shared helpers for locating the active task's signed protocol 1 authority token (F2, C35).

Callers that act at ``svc.team`` on behalf of the active turn (``lead_request_controls``,
``schedule_install_client``, ``shared_work``) all read the signed ``AuthorityToken`` from
``meta.gateway_context.task_context`` (populated by ``decode_task_request_envelope`` for both
root tasks and delegated subtasks). Never harvest stored tokens for other tasks.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Optional

from custom_agents._ports import TURN_CONTEXT_PORT

_LOGGER = logging.getLogger(__name__)


def extract_authority_token_from_meta(
    meta: Any,
    *,
    allow_schedule_permit: bool = False,
) -> Optional[dict[str, Any]]:
    """Extract a protocol 1 authority token dict from ``meta.gateway_context``, or None."""

    gateway_context = getattr(meta, "gateway_context", None)
    if gateway_context is None:
        return None
    token = getattr(gateway_context, "task_context", None)
    if token is None and allow_schedule_permit:
        schedule_run = getattr(gateway_context, "schedule_run", None)
        token = getattr(schedule_run, "permit", None) if schedule_run is not None else None
    if token is None:
        return None
    if hasattr(token, "model_dump"):
        return dict(token.model_dump(mode="json", exclude_none=True))
    if isinstance(token, Mapping):
        return dict(token)
    raise PermissionError("Current task authority token has an unsupported format.")


def active_bound_root_task_id(agent: Any) -> Optional[str]:
    """Return the root task ID for the active bound turn, or None when no task is bound."""

    current = TURN_CONTEXT_PORT.require().bound_task_id()
    if not current:
        return None
    tm = getattr(agent, "task_manager", None)
    if tm is not None:
        ops_coord = getattr(tm, "runtime_operations_coordinator", None)
        if ops_coord is None:
            _LOGGER.warning(
                "TaskManager is missing runtime_operations_coordinator while resolving bound root_task_id; using bound_task_id. "
                "event=task_authority_missing_runtime_operations_coordinator task_id=%s",
                current,
            )
        else:
            try:
                candidate = ops_coord.resolve_root_task_id(current)
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()
            except Exception as exc:
                _LOGGER.warning(
                    "Failed to resolve root_task_id for active bound turn; using bound_task_id. "
                    "event=task_authority_root_resolve_failed task_id=%s error=%s",
                    current,
                    exc,
                )
    return str(current).strip() or None


def match_root_task_authority(
    candidate: Any,
    *,
    expected_root_task_id: str,
) -> Optional[Mapping[str, Any]]:
    """Return ``candidate`` iff it is a mapping bound to ``root_task`` == ``expected_root_task_id``."""

    if not isinstance(candidate, Mapping):
        return None
    bound_to = candidate.get("bound_to")
    if (
        isinstance(bound_to, Mapping)
        and bound_to.get("type") == "root_task"
        and str(bound_to.get("id") or "").strip() == expected_root_task_id
    ):
        return candidate
    return None


def resolve_active_root_task_authority(
    agent: Any,
    *,
    root_task_id: Optional[str] = None,
    explicit_authority: Optional[Mapping[str, Any]] = None,
) -> Mapping[str, Any]:
    """Locate the signed ``root_task`` authority token for the active bound turn (F2, C35).

    Accepts ONLY ``explicit_authority`` or the active bound turn's own ``task_context``
    from ``active_task_context(agent)`` whose ``bound_to`` matches ``root_task_id`` (or the
    bound task's root task ID when ``root_task_id`` is omitted). Never harvests stored tokens
    for other tasks from ``task_manager.get_task_info(other_id)``.
    """

    expected_root = (str(root_task_id or "").strip()) or active_bound_root_task_id(agent)
    if not expected_root:
        raise PermissionError("No active task is bound to this call.")

    matched = match_root_task_authority(explicit_authority, expected_root_task_id=expected_root)
    if matched is not None:
        return matched

    _active_tid, active_meta = TURN_CONTEXT_PORT.require().active_task_context(agent)
    token = extract_authority_token_from_meta(active_meta, allow_schedule_permit=False)
    matched = match_root_task_authority(token, expected_root_task_id=expected_root)
    if matched is not None:
        return matched
    raise PermissionError(
        f"No signed root_task authority token bound to {expected_root!r} is available for this active turn."
    )


__all__ = [
    "active_bound_root_task_id",
    "extract_authority_token_from_meta",
    "match_root_task_authority",
    "resolve_active_root_task_authority",
]

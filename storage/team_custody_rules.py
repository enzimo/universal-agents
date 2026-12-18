"""Pure fail-closed archive-time task-custody cleanup rules (DS)."""

from __future__ import annotations

from typing import Any, Optional

from storage.team_custody_repository import STATE_CLAIMED, TERMINAL_CUSTODY_STATES

# Archive-time cleanup modes shared between task_custody and access_runtime.
ARCHIVE_CLEANUP_NONE = "none"
ARCHIVE_CLEANUP_TASK_ENDED = "task_ended"
ARCHIVE_CLEANUP_TASK_MOVED = "task_moved"

CUSTODY_WINDOW_EXPIRED_HOLD_NOTE = (
    "This host's custody window has expired while cut off. Outward and irreversible "
    "actions are held until reconnection confirms custody; local workspace work may continue."
)


def archived_task_request_cleanup_mode(
    row: Any,
    *,
    archiving_agent_id: Optional[str],
    requester_agent_id: Optional[str],
    custody_lookup_failed: bool = False,
) -> str:
    """How archive-time cleanup and finished-task recovery may withdraw one waiting request (or setup run).

    Shared by ``_clean_up_archived_task`` and ``withdraw_requests_of_finished_tasks``
    so both paths enforce one fail-closed custody rule for own and foreign waits alike:

    - ``ARCHIVE_CLEANUP_NONE``: leave untouched (custody lookup failed, missing
      requester, foreign request with no custody row, or a live non-terminal
      unstopped task held by another agent / queued / handed back — even for
      a stale predecessor's own request that the live holder may adopt).
    - ``ARCHIVE_CLEANUP_TASK_ENDED``: withdraw with task-ended wording when
      ``row.stop_requested`` is True, ``row.state`` is in
      ``TERMINAL_CUSTODY_STATES``, ``row`` is ``STATE_CLAIMED`` by
      ``archiving_agent_id`` for its own request, or ``row is None`` (local
      non-Protocol-1 task) for the archiving agent's own request.
    - ``ARCHIVE_CLEANUP_TASK_MOVED``: withdraw with non-blocking
      ``CUSTODY_MOVE_WITHDRAWAL_REASON`` when ``archiving_agent_id`` holds
      ``STATE_CLAIMED`` without ``stop_requested`` and a predecessor's foreign
      request is still waiting (so parent workflow steps are not poisoned).
    """

    if custody_lookup_failed or not requester_agent_id:
        return ARCHIVE_CLEANUP_NONE
    is_own = bool(archiving_agent_id) and requester_agent_id == archiving_agent_id
    if row is None:
        return ARCHIVE_CLEANUP_TASK_ENDED if is_own else ARCHIVE_CLEANUP_NONE
    if bool(row.stop_requested) or row.state in TERMINAL_CUSTODY_STATES:
        return ARCHIVE_CLEANUP_TASK_ENDED
    if row.state == STATE_CLAIMED and bool(archiving_agent_id) and row.holder_agent_id == archiving_agent_id:
        return ARCHIVE_CLEANUP_TASK_ENDED if is_own else ARCHIVE_CLEANUP_TASK_MOVED
    return ARCHIVE_CLEANUP_NONE


def valid_custody_token(task_info: Any) -> int | None:
    """Return a positive integer Protocol 1 custody token from ``task_info``, or ``None``."""

    raw = getattr(task_info, "custody_token", None)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return raw
    return None


def derive_protocol1_custody_confirmation_from_row(
    info: Any,
    custody_row: Any,
) -> tuple[int, int, dict[str, Any]]:
    """Derive ``(custody_token, sequence, custody_window)`` from a held-by-self ``team_services_task_custody`` row."""

    info_token = int(getattr(info, "custody_token", 0) or 0)
    info_seq = int(getattr(info, "custody_sequence", 0) or 0)
    row_token = max(1, int(getattr(custody_row, "custody_token", 0) or info_token or 1))
    row_seq = max(info_seq + 1, int(getattr(custody_row, "custody_sequence", 0) or 0))
    row_window = dict(
        getattr(custody_row, "custody_window", None)
        or getattr(info, "custody_window", None)
        or {}
    )
    return row_token, row_seq, row_window


__all__ = [
    "ARCHIVE_CLEANUP_NONE",
    "ARCHIVE_CLEANUP_TASK_ENDED",
    "ARCHIVE_CLEANUP_TASK_MOVED",
    "CUSTODY_WINDOW_EXPIRED_HOLD_NOTE",
    "archived_task_request_cleanup_mode",
    "derive_protocol1_custody_confirmation_from_row",
    "valid_custody_token",
]

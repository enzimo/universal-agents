"""Plain words for the outcome of a person's Objective control.

The team services answer ``objectives.{pause,resume,stop,abandon,delete}``
with a structured protocol 1 reply (``outcome``, ``status``, ``incomplete``,
``current_status``, ``message``). Chat replies (``operational_control``) and
the Web Objectives page (``website_services``) word those outcomes here so
people see plain English instead of internal codes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

from custom_messages.contracts.control_v1 import (
    OBJECTIVE_PART_HEARTBEAT,
    OBJECTIVE_PART_POLICY,
    OBJECTIVE_PART_RECORD,
    OBJECTIVE_PART_SCHEDULE,
    OBJECTIVE_PART_TASK,
)
from custom_messages.enums import ObjectiveStatus

OBJECTIVE_ACTIONS = frozenset({"pause", "resume", "stop", "abandon", "delete"})

_DONE_WORDS = {
    "pause": "paused",
    "resume": "resumed",
    "stop": "stopped",
    "abandon": "abandoned",
    "delete": "deleted",
}
_PART_WORDS = {
    OBJECTIVE_PART_SCHEDULE: "schedule {id}",
    OBJECTIVE_PART_HEARTBEAT: "heartbeat item {id}",
    OBJECTIVE_PART_POLICY: "work-session setting {id}",
    OBJECTIVE_PART_TASK: "task {id} (its stop was not confirmed)",
    OBJECTIVE_PART_RECORD: "recording which links it changed",
}


def objective_status_words(status: str) -> str:
    """A stored status as people read it ("deleting" reads "being deleted")."""

    return "being deleted" if status == ObjectiveStatus.DELETING.value else status


def _normalize_action(action: str) -> str:
    normalized = str(action or "").strip().lower()
    if normalized.endswith("_objective"):
        normalized = normalized.removesuffix("_objective")
    return normalized


def _format_incomplete_parts(incomplete: Sequence[Mapping[str, Any]]) -> str:
    words: list[str] = []
    for item in incomplete:
        part = str(item.get("part") or "").strip()
        item_id = str(item.get("id") or "").strip()
        words.append(_PART_WORDS.get(part, part + " {id}").format(id=item_id).strip())
    return ", ".join(words)


def _retry_hint(action: str, objective_id: str, *, for_web: bool) -> str:
    """How to repeat the control, on the surface the person used.

    The Web page offers Delete while an Objective is being deleted, but no
    Pause or Abandon button for a paused or abandoned one, so those retries go
    through chat.
    """

    command = f"/{action} objective {objective_id}"
    if not for_web:
        return f"Send {command} again to retry."
    if action == "delete":
        return "Choose Delete again to retry."
    return f"In chat, send {command} to retry."


def objective_control_text(
    action: str,
    objective_id: str,
    reply: Mapping[str, Any],
    *,
    for_web: bool = False,
) -> Optional[str]:
    """One plain sentence for an ``objectives.*`` reply, or None when ``action`` is unknown.

    ``for_web`` words the next step for the Web Objectives page instead of chat.
    """

    normalized_action = _normalize_action(action)
    clean_id = str(objective_id or "").strip()
    if normalized_action not in OBJECTIVE_ACTIONS or not clean_id:
        return None

    outcome = str(reply.get("outcome") or "").strip()
    look_again = "Refresh the page" if for_web else "Check /objectives"

    if outcome == "ok":
        incomplete = [
            item for item in (reply.get("incomplete") or ()) if isinstance(item, Mapping)
        ]
        if incomplete:
            parts = _format_incomplete_parts(incomplete)
            hint = _retry_hint(normalized_action, clean_id, for_web=for_web)
            if normalized_action == "delete":
                return (
                    f"Objective {clean_id} is still being deleted; these did not finish: "
                    f"{parts}. {hint}"
                )
            return f"Not every part finished: {parts}. {hint}"
        status = str(reply.get("status") or "").strip()
        if normalized_action == "delete" and status == ObjectiveStatus.DELETED.value:
            return f"Objective {clean_id} was deleted."
        if status:
            return f"Objective {clean_id} is now {objective_status_words(status)}."
        return None

    if outcome == "action_unavailable":
        current_status = str(reply.get("current_status") or "").strip()
        if current_status == ObjectiveStatus.DELETED.value:
            return f"Objective {clean_id} was already deleted."
        return (
            f"Objective {clean_id} is {objective_status_words(current_status)}, so it can't be "
            f"{_DONE_WORDS[normalized_action]}. Nothing was changed."
        )
    if outcome == "changed_since_read":
        return (
            f"Objective {clean_id} has changed since the version this request was based "
            f"on, so nothing was done. {look_again} and try again."
        )
    if outcome == "not_found":
        return f"No Objective {clean_id} was found for you, so nothing was done."
    if outcome == "not_allowed":
        return f"Objective {clean_id} belongs to someone else, so you can't change it."
    if outcome == "runtime_error":
        return (
            f"The change to Objective {clean_id} could not be saved. Try again later; if it "
            "keeps failing, tell an administrator."
        )
    return None


__all__ = ["OBJECTIVE_ACTIONS", "objective_control_text", "objective_status_words"]

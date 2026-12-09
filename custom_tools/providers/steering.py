"""TeamLead Strands tools for intent-driven steering (``fn:steering``: ``decide_steering``, ``set_intent``).

Classified in ``ua_definitions/access/tools/functions.yaml`` under ``fn:steering``
(``tool_sets: [team_lead_runtime]``, level ``write``). Only the team lead may call these
tools, and every call is authenticated by the active request's signed ``root_task``
authority token via ``custom_agents.lead_steering_controls``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from strands import tool

from custom_tools.provider_contract import ToolProvider
from custom_tools.runtime_context import get_agent_ref

logger = logging.getLogger(__name__)


@tool
async def decide_steering(
    person_steering_id: str,
    decision_type: str,
    actions: Optional[list[dict[str, Any]]] = None,
    until: Optional[str] = None,
    note: Optional[str] = None,
    root_task_id: Optional[str] = None,
) -> str:
    """Resolve an open steering hold session for your active request (TeamLead only).

    Args:
        person_steering_id: The steering session ID shown in the Priority Steering Review context.
        decision_type: Either ``"decided"`` (dispatch per-subtask actions covering every held subtask)
            or ``"extend_hold"`` (extend the hold timer once while you gather more context).
        actions: Required when ``decision_type="decided"``. List of objects
            ``{"task_id": "<S1 or subtask id>", "action": {...}}`` where ``action`` is one of:
            ``{"type": "guidance", "text": "..."}``,
            ``{"type": "person_as_is"}``,
            ``{"type": "release"}``, or
            ``{"type": "stop", "reason": "..."}``.
        until: Required when ``decision_type="extend_hold"``. ISO-8601 UTC timestamp for the new hold deadline.
        note: Optional short summary note recorded with the decision.
        root_task_id: Optional root task label or ID (defaults to the active request).
    """

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"outcome": "error", "message": "No active agent runtime is bound."})
    try:
        normalized_type = str(decision_type or "").strip().lower()
        decision: dict[str, Any]
        if normalized_type == "decided":
            decision = {"type": "decided", "actions": list(actions or [])}
            if note and str(note).strip():
                decision["note"] = str(note).strip()
        elif normalized_type == "extend_hold":
            decision = {"type": "extend_hold", "until": str(until or "").strip()}
        else:
            return json.dumps(
                {
                    "outcome": "invalid_input",
                    "message": "decision_type must be 'decided' or 'extend_hold'.",
                }
            )
        from custom_agents.lead_steering_controls import decide_steering_session

        reply = await decide_steering_session(
            agent,
            person_steering_id=person_steering_id,
            decision=decision,
            root_task_id=root_task_id,
        )
        return json.dumps(reply, default=str)
    except (ValueError, PermissionError) as exc:
        return json.dumps({"outcome": "refused", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "decide_steering failed. event=decide_steering_tool_failed person_steering_id=%s error=%s",
            person_steering_id,
            exc,
        )
        return json.dumps({"outcome": "error", "message": str(exc)})


@tool
async def set_intent(
    seen_version: int,
    text: str,
    root_task_id: Optional[str] = None,
) -> str:
    """Update the shared request intent record for your active request (TeamLead only).

    Uses optimistic concurrency: pass ``seen_version`` from the current request intent.
    If another update happened first, returns ``outcome="changed_since_read"`` with the
    latest ``current_version`` so you can re-read and retry cleanly.

    Args:
        seen_version: The current intent version you read (0 if never updated yet).
        text: Concise updated statement of the request's overall intent (max 2000 characters).
        root_task_id: Optional root task label or ID (defaults to the active request).
    """

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"outcome": "error", "message": "No active agent runtime is bound."})
    try:
        from custom_agents.lead_steering_controls import set_request_intent

        reply = await set_request_intent(
            agent,
            seen_version=seen_version,
            text=text,
            root_task_id=root_task_id,
        )
        return json.dumps(reply, default=str)
    except (ValueError, PermissionError) as exc:
        return json.dumps({"outcome": "refused", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "set_intent failed. event=set_intent_tool_failed seen_version=%s error=%s",
            seen_version,
            exc,
        )
        return json.dumps({"outcome": "error", "message": str(exc)})


PROVIDER = ToolProvider(name="steering", tools=(decide_steering, set_intent))

__all__ = ["PROVIDER", "decide_steering", "set_intent"]

"""TeamLead Strands tools for task custody and late work (``fn:custody``: ``reassign_subtask_custody``, ``decide_late_work``).

Classified in ``ua_definitions/access/tools/functions.yaml`` under ``fn:custody``
(``tool_sets: [team_lead_runtime]``, level ``write``). Only the team lead may call these
tools, and every ``svc.team`` call is authenticated by the active request's signed
``root_task`` authority token via ``custom_agents.protocol1_late_work``.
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
async def reassign_subtask_custody(
    subtask_id: str,
    to_agent: Optional[str] = None,
    to_pool: Optional[str] = None,
    use_latest_checkpoint: bool = True,
    from_checkpoint: Optional[dict[str, Any]] = None,
    seen_custody_token: Optional[int] = None,
    root_task_id: Optional[str] = None,
) -> str:
    """Reassign a cut-off or overdue subtask to another agent or worker pool (TeamLead only).

    Args:
        subtask_id: Short subtask label (e.g. ``"S1"``) or subtask ID.
        to_agent: Target agent ID to take over custody directly (mutually exclusive with ``to_pool``).
        to_pool: Target worker pool type name to re-queue custody for (mutually exclusive with ``to_agent``).
        use_latest_checkpoint: When True and ``from_checkpoint`` is omitted, attach the latest
            checkpoint blob reference recorded on the subtask stand-in (if any).
        from_checkpoint: Optional explicit ``BlobRef`` dict to pass as ``decision.from_checkpoint``.
        seen_custody_token: Optional current ``custody_token`` (inferred from the stand-in when omitted).
        root_task_id: Optional root task label or ID (defaults to the active request).
    """

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"outcome": "error", "message": "No active agent runtime is bound."})
    try:
        from custom_agents.protocol1_late_work import reassign_subtask_custody_control

        reply = await reassign_subtask_custody_control(
            agent,
            subtask_ref=subtask_id,
            to_agent=to_agent,
            to_pool=to_pool,
            from_checkpoint=from_checkpoint,
            use_latest_checkpoint=use_latest_checkpoint,
            seen_custody_token=seen_custody_token,
            root_task_id=root_task_id,
        )
        return json.dumps(reply, default=str)
    except (ValueError, PermissionError) as exc:
        return json.dumps({"outcome": "refused", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "reassign_subtask_custody failed. event=reassign_subtask_custody_tool_failed "
            "subtask_id=%s error=%s",
            subtask_id,
            exc,
        )
        return json.dumps({"outcome": "error", "message": str(exc)})


@tool
async def decide_late_work(
    subtask_id: str,
    late_message_id: str,
    action: str,
    stop_current: bool = True,
    note: Optional[str] = None,
    seen_custody_token: Optional[int] = None,
    root_task_id: Optional[str] = None,
) -> str:
    """Adopt, merge, or drop late work received from a former holder of a subtask (TeamLead only).

    Args:
        subtask_id: Short subtask label (e.g. ``"S1"``) or subtask ID.
        late_message_id: Primary ``message_id`` of the late work entry shown on the stand-in.
        action: One of ``"adopt"`` (calls ``custody.decide(adopt_late_work)`` on ``svc.team`` to
            adopt the former holder's ``task.result``), ``"merge"`` (mark merged into current work
            locally), or ``"drop"`` (discard locally). Former-holder ``task.report`` entries cannot
            be adopted and must use ``"merge"`` or ``"drop"``.
        stop_current: When ``action="adopt"``, whether to stop the current holder as well (default True).
        note: Optional short rationale recorded on the stand-in.
        seen_custody_token: Optional current ``custody_token`` (inferred from the stand-in when omitted).
        root_task_id: Optional root task label or ID (defaults to the active request).
    """

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"outcome": "error", "message": "No active agent runtime is bound."})
    try:
        from custom_agents.protocol1_late_work import decide_late_work_control

        reply = await decide_late_work_control(
            agent,
            subtask_ref=subtask_id,
            late_message_id=late_message_id,
            action=action,
            stop_current=stop_current,
            note=note,
            seen_custody_token=seen_custody_token,
            root_task_id=root_task_id,
        )
        return json.dumps(reply, default=str)
    except (ValueError, PermissionError) as exc:
        return json.dumps({"outcome": "refused", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "decide_late_work failed. event=decide_late_work_tool_failed "
            "subtask_id=%s late_message_id=%s action=%s error=%s",
            subtask_id,
            late_message_id,
            action,
            exc,
        )
        return json.dumps({"outcome": "error", "message": str(exc)})


PROVIDER = ToolProvider(name="custody", tools=(reassign_subtask_custody, decide_late_work))

__all__ = ["PROVIDER", "decide_late_work", "reassign_subtask_custody"]

"""Single ``shared_work`` Strands tool for cross-request coordination (``fn:shared_work``, A3).

Classified in ``ua_definitions/access/tools/functions.yaml`` under ``fn:shared_work``
(``tool_sets: [agent_runtime, standard]``, ``pauses_task_values: [wait]``). Every agent role
holds it by default and it grants no underlying file/record/account access.

Calls ``svc.team`` ``shared_work.{list,check,claim,extend,release,note,wait}`` authenticated by
the active bound task's signed ``root_task`` authority token
(``custom_agents.task_authority.resolve_active_root_task_authority``), repeating write
operations with the same ``request_id`` on transient failures.

When ``action == "wait"`` succeeds at ``svc.team``, pauses the active turn with a local
Strands interrupt (``SHARED_WORK_WAIT_KIND``) handled by ``custom_agents.shared_work_runtime``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from typing import Any, Optional

from strands import tool
from strands.interrupt import InterruptException
from strands.types.tools import ToolContext

from custom_agents.agent_requests import ask_team
from custom_agents.shared_work_context import (
    clamp_extensions_left,
    record_claim_lifecycle,
    record_coordination_note_left,
    record_coordination_wait_refused,
)
from custom_agents.shared_work_keys import resolve_resource_key
from custom_agents.shared_work_runtime import (
    clear_wait_pausing,
    find_started_shared_work_wait,
    format_wait_ended_tool_result,
    mark_wait_pausing,
    wait_ended_already_recorded,
    wait_target_summary,
)
from ua_kernel.shared_work_text import SHARED_WORK_WAIT_KIND, sanitize_shared_work_reply
from custom_agents.task_authority import resolve_active_root_task_authority
from custom_agents.task_human_interaction_blockers import get_human_interaction_blocker
from runtime_settings.task_blocker_rules import is_shared_work_wait_blocker
from ua_kernel.provider_contract import ToolProvider
from custom_tools.runtime_context import bound_task_id, get_agent_ref
from id_generation import new_id
from storage.coordination_repository import MAX_RESOURCES_PER_CALL

logger = logging.getLogger(__name__)

_VALID_ACTIONS = frozenset({"list", "check", "claim", "extend", "release", "note", "wait"})
_WRITE_ACTIONS = frozenset({"claim", "extend", "release", "note", "wait"})
_TRANSIENT_RETRY_OUTCOMES = frozenset({"runtime_error", "retry_later"})
_MAX_WRITE_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 0.25


def _wait_interrupt_reason(
    *,
    wait_id: str,
    ends_by: str,
    target: Mapping[str, Any],
    call_id: str,
    tool_use_id: str,
) -> dict[str, Any]:
    return {
        "kind": SHARED_WORK_WAIT_KIND,
        "wait_id": wait_id,
        "ends_by": ends_by,
        "on": dict(target),
        "call_id": call_id,
        "tool_use_id": tool_use_id,
        "summary": wait_target_summary(target),
    }


def _extract_tool_use_and_call_id(agent: Any, tool_context: Optional[ToolContext]) -> tuple[str, str]:
    """Stable call id (step tracking_id + block position + toolUseId) via ``step_tool_call_id`` (C38)."""

    if tool_context is None:
        return "", ""
    tool_use = getattr(tool_context, "tool_use", None)
    tool_use_id = str(tool_use.get("toolUseId") or "").strip() if isinstance(tool_use, Mapping) else ""
    if not tool_use_id:
        return "", ""
    from custom_agents.access_runtime import step_tool_call_id

    resolved = step_tool_call_id(
        agent,
        getattr(tool_context, "agent", None),
        tool_use_id,
        tool_name="shared_work",
        tool_use=tool_use,
        invocation_state=getattr(tool_context, "invocation_state", None),
    )
    return tool_use_id, (resolved or tool_use_id)


def _strands_has_wait_interrupt_response(tool_context: Optional[ToolContext], wait_id: str) -> bool:
    """True if Strands' live ``_interrupt_state`` holds an interrupt response for ``wait_id`` (C38)."""

    if tool_context is None or not wait_id:
        return False
    strands_agent = getattr(tool_context, "agent", None)
    state = getattr(strands_agent, "_interrupt_state", None)
    interrupts = getattr(state, "interrupts", None)
    if not isinstance(interrupts, Mapping):
        return False
    for interrupt in interrupts.values():
        if getattr(interrupt, "name", None) != SHARED_WORK_WAIT_KIND:
            continue
        if getattr(interrupt, "response", None) is None:
            continue
        reason = getattr(interrupt, "reason", None)
        if isinstance(reason, Mapping) and str(reason.get("wait_id") or "") == wait_id:
            return True
    return False


async def call_shared_work_service(
    agent: Any,
    *,
    action: str,
    body: dict[str, Any],
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Call ``svc.team`` ``shared_work.<action>``, retrying write ops with the same ``request_id`` on transient errors."""

    kind = f"shared_work.{action}"
    authority = resolve_active_root_task_authority(agent)
    attempts = _MAX_WRITE_ATTEMPTS if action in _WRITE_ACTIONS else 1
    last_error: Optional[Exception] = None
    last_reply: Optional[dict[str, Any]] = None

    for attempt in range(attempts):
        try:
            reply = await ask_team(agent, kind, body, authority=authority, timeout=timeout)
            reply_dict = (
                dict(reply) if isinstance(reply, Mapping) else {"outcome": "runtime_error", "message": "Invalid reply."}
            )
            last_reply = reply_dict
            if (
                action in _WRITE_ACTIONS
                and reply_dict.get("outcome") in _TRANSIENT_RETRY_OUTCOMES
                and attempt + 1 < attempts
            ):
                await asyncio.sleep(_RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            return reply_dict
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(_RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            raise

    if last_reply is not None:
        return last_reply
    assert last_error is not None
    raise last_error


def _resolve_resource_list(resources: Optional[list[dict[str, str]]], *, agent: Any) -> list[str]:
    if not isinstance(resources, list) or not (1 <= len(resources) <= MAX_RESOURCES_PER_CALL):
        raise ValueError(f"resources must contain 1 to {MAX_RESOURCES_PER_CALL} items.")
    resolved: list[str] = []
    seen: set[str] = set()
    for item in resources:
        key = resolve_resource_key(item, agent=agent)
        if key in seen:
            raise ValueError(f"Duplicate resource {key!r}.")
        seen.add(key)
        resolved.append(key)
    return resolved


async def _maybe_resume_existing_wait(
    agent: Any,
    *,
    task_id: str,
    tool_context: Optional[ToolContext],
) -> Optional[str]:
    """If Strands is replaying a paused ``shared_work(action='wait')`` call, take the stored answer without re-calling svc.team."""

    if tool_context is None or not callable(getattr(tool_context, "interrupt", None)):
        return None
    tool_use_id, call_id = _extract_tool_use_and_call_id(agent, tool_context)
    if not call_id:
        return None
    manager = getattr(agent, "task_manager", None)
    if manager is None or not hasattr(manager, "get_task_info"):
        return None
    ops_runtime = getattr(manager, "operations_runtime", None)
    if ops_runtime is not None and hasattr(ops_runtime, "run"):
        task_info = await ops_runtime.run(manager.get_task_info, task_id)
        current_blocker = await ops_runtime.run(get_human_interaction_blocker, manager, task_id)
    else:
        task_info = manager.get_task_info(task_id)
        current_blocker = get_human_interaction_blocker(manager, task_id)
    started = find_started_shared_work_wait(task_info, call_id)
    if started is None:
        return None
    wait_id = str(started.get("wait_id") or "")
    # C38 second guard: only take the replay branch if Strands carries a live interrupt response
    # for this wait, OR this wait is still active/unended (never reuse an already-ended wait
    # from a previous step even if toolUseId collided).
    has_live_response = _strands_has_wait_interrupt_response(tool_context, wait_id)
    still_active = (not wait_ended_already_recorded(task_info, wait_id)) or is_shared_work_wait_blocker(
        current_blocker, wait_id
    )
    if not (has_live_response or still_active):
        return None
    target_raw = started.get("on")
    target = target_raw if isinstance(target_raw, Mapping) else {}
    response = tool_context.interrupt(
        SHARED_WORK_WAIT_KIND,
        reason=_wait_interrupt_reason(
            wait_id=wait_id,
            ends_by=str(started.get("ends_by") or ""),
            target=target,
            call_id=call_id,
            tool_use_id=tool_use_id,
        ),
    )
    return json.dumps(format_wait_ended_tool_result(response, wait_id=wait_id), default=str)


@tool(context=True)
async def shared_work(
    action: str,
    resources: Optional[list[dict[str, str]]] = None,
    resource: Optional[dict[str, str]] = None,
    reason: Optional[str] = None,
    claim_id: Optional[str] = None,
    text: Optional[str] = None,
    root_task_id: Optional[str] = None,
    offset: int = 0,
    limit: int = 16,
    tool_context: Optional[ToolContext] = None,
) -> str:
    """Coordinate shared files, folders, records, and accounts across concurrent requests.

    Args:
        action: One of ``list``, ``check``, ``claim``, ``extend``, ``release``, ``note``, ``wait``.
        resources: For ``check``/``claim``: 1-8 resource objects (same shapes as ``resource``).
        resource: For ``note`` or resource ``wait``: one resource object:
            ``{type:'file', path}``, ``{type:'folder', path}``,
            ``{type:'knowledge_page', space:'team'|'personal', page}``,
            ``{type:'memory_fact', bank:'coremem'|'usermem', memory_id}``,
            ``{type:'schedule', schedule_id}``, ``{type:'objective', objective_id}``,
            ``{type:'heartbeat_item', heartbeat_item_id}``,
            ``{type:'account', tool, owner:'team'|'person'}``, or ``{key:'<canonical key>'}``.
        reason: For ``claim`` or resource ``wait``: short planned-change summary (1-500 chars).
        claim_id: For ``extend``/``release``: claim id from ``claim`` or ``list``.
        text: For ``note``: short handoff note (1-500 chars) left on ``resource``.
        root_task_id: For request ``wait``: another of the person's running root task ids from ``list``.
        offset: For ``list``: pagination offset (default 0).
        limit: For ``list``: page size 1-64 (default 16).
    """

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"outcome": "error", "message": "No active agent runtime is bound."})

    act = str(action or "").strip().lower()
    if act not in _VALID_ACTIONS:
        return json.dumps(
            {
                "outcome": "invalid_request",
                "message": f"Unknown shared_work action {action!r}. Use list, check, claim, extend, release, note, or wait.",
            }
        )

    task_id = str(bound_task_id() or "").strip()
    if not task_id:
        return json.dumps({"outcome": "error", "message": "No active task id is bound to this call."})

    try:
        # On Strands interrupt replay for action="wait", return the stored resume answer directly.
        if act == "wait":
            resumed_json = await _maybe_resume_existing_wait(agent, task_id=task_id, tool_context=tool_context)
            if resumed_json is not None:
                return resumed_json

        body: dict[str, Any] = {"task_id": task_id}
        if act == "list":
            body["offset"] = max(0, int(offset))
            body["limit"] = max(1, min(64, int(limit)))
        elif act == "check":
            body["resources"] = _resolve_resource_list(resources, agent=agent)
        elif act == "claim":
            body["request_id"] = new_id("sw_clm")
            body["resources"] = _resolve_resource_list(resources, agent=agent)
            clean_reason = str(reason or "").strip()
            if not clean_reason or len(clean_reason) > 500:
                raise ValueError("claim requires a reason of 1 to 500 characters.")
            body["reason"] = clean_reason
        elif act == "extend":
            clean_cid = str(claim_id or "").strip()
            if not clean_cid:
                raise ValueError("extend requires claim_id.")
            body["request_id"] = new_id("sw_ext")
            body["claim_id"] = clean_cid
        elif act == "release":
            clean_cid = str(claim_id or "").strip()
            if not clean_cid:
                raise ValueError("release requires claim_id.")
            body["request_id"] = new_id("sw_rel")
            body["claim_id"] = clean_cid
        elif act == "note":
            if resource is None:
                raise ValueError("note requires resource.")
            clean_text = str(text or "").strip()
            if not clean_text or len(clean_text) > 500:
                raise ValueError("note requires text of 1 to 500 characters.")
            body["request_id"] = new_id("sw_note")
            body["resource"] = resolve_resource_key(resource, agent=agent)
            body["text"] = clean_text
        elif act == "wait":
            body["request_id"] = new_id("sw_wait")
            clean_root = str(root_task_id or "").strip()
            if resource is not None and clean_root:
                raise ValueError("wait accepts either resource or root_task_id, not both.")
            if resource is not None:
                clean_reason = str(reason or "").strip()
                if not clean_reason or len(clean_reason) > 500:
                    raise ValueError("Waiting on a resource requires a reason of 1 to 500 characters.")
                body["on"] = {
                    "type": "resource",
                    "resource": resolve_resource_key(resource, agent=agent),
                    "reason": clean_reason,
                }
            elif clean_root:
                body["on"] = {"type": "request", "root_task_id": clean_root}
            else:
                raise ValueError("wait requires either resource (with reason) or root_task_id.")

        reply = await call_shared_work_service(agent, action=act, body=body)
        if act == "claim" and reply.get("outcome") == "ok":
            claim_obj = reply.get("claim") if isinstance(reply.get("claim"), Mapping) else None
            if claim_obj is not None and claim_obj.get("claim_id"):
                await record_claim_lifecycle(
                    agent,
                    task_id=task_id,
                    action="claim",
                    claim_id=str(claim_obj["claim_id"]),
                    resources=list(claim_obj.get("resources") or body.get("resources") or ()),
                    ends_at_iso=str(claim_obj.get("ends_at") or ""),
                    extensions_left=clamp_extensions_left(claim_obj.get("extensions_left")),
                )
        elif act == "extend" and reply.get("outcome") == "ok":
            claim_obj = reply.get("claim") if isinstance(reply.get("claim"), Mapping) else None
            if claim_obj is not None and claim_obj.get("claim_id"):
                raw_left = claim_obj.get("extensions_left")
                await record_claim_lifecycle(
                    agent,
                    task_id=task_id,
                    action="extend",
                    claim_id=str(claim_obj["claim_id"]),
                    resources=list(claim_obj.get("resources") or ()),
                    ends_at_iso=str(claim_obj.get("ends_at") or ""),
                    extensions_left=(
                        clamp_extensions_left(raw_left)
                        if isinstance(raw_left, int) and not isinstance(raw_left, bool)
                        else None
                    ),
                )
        elif act == "release" and reply.get("outcome") == "ok":
            await record_claim_lifecycle(
                agent,
                task_id=task_id,
                action="release",
                claim_id=str(body.get("claim_id") or ""),
            )
        elif act == "note" and reply.get("outcome") == "ok":
            await record_coordination_note_left(
                agent,
                task_id=task_id,
                resource=str(body.get("resource") or ""),
            )
        elif act == "wait" and reply.get("outcome") in ("would_loop", "holds_claim"):
            refusal_reason = (
                "holds_claim"
                if reply.get("outcome") == "holds_claim"
                else str(reply.get("reason") or "")
            )
            await record_coordination_wait_refused(
                agent,
                task_id=task_id,
                target=body["on"],
                reason=refusal_reason,
            )
        if act == "wait" and reply.get("outcome") == "ok":
            if tool_context is not None and callable(getattr(tool_context, "interrupt", None)):
                tool_use_id, call_id = _extract_tool_use_and_call_id(agent, tool_context)
                wait_id = str(reply.get("wait_id") or "")
                mark_wait_pausing(agent, task_id, wait_id)
                try:
                    response = tool_context.interrupt(
                        SHARED_WORK_WAIT_KIND,
                        reason=_wait_interrupt_reason(
                            wait_id=wait_id,
                            ends_by=str(reply.get("ends_by") or ""),
                            target=body["on"],
                            call_id=call_id,
                            tool_use_id=tool_use_id,
                        ),
                    )
                except InterruptException:
                    raise
                except Exception:
                    clear_wait_pausing(agent, task_id, wait_id)
                    raise
                clear_wait_pausing(agent, task_id, wait_id)
                formatted = format_wait_ended_tool_result(response, wait_id=wait_id)
                if (
                    formatted.get("why") == "claim_granted"
                    and not formatted.get("claim_already_expired")
                    and isinstance(formatted.get("claim"), Mapping)
                    and formatted["claim"].get("claim_id")
                ):
                    granted = formatted["claim"]
                    await record_claim_lifecycle(
                        agent,
                        task_id=task_id,
                        action="grant",
                        claim_id=str(granted["claim_id"]),
                        resources=list(granted.get("resources") or ()),
                        ends_at_iso=str(granted.get("ends_at") or ""),
                        extensions_left=clamp_extensions_left(granted.get("extensions_left")),
                    )
                return json.dumps(formatted, default=str)
        return json.dumps(sanitize_shared_work_reply(reply), default=str)
    except InterruptException:
        raise
    except PermissionError as exc:
        return json.dumps({"outcome": "not_allowed", "message": str(exc)})
    except ValueError as exc:
        return json.dumps({"outcome": "invalid_request", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "shared_work tool call failed. event=shared_work_tool_failed action=%s task_id=%s error=%s",
            act,
            task_id,
            exc,
        )
        return json.dumps({"outcome": "runtime_error", "message": str(exc)})


SHARED_WORK_PROVIDER = ToolProvider("shared_work", (shared_work,))
PROVIDER = SHARED_WORK_PROVIDER

__all__ = ["PROVIDER", "SHARED_WORK_PROVIDER", "call_shared_work_service", "shared_work"]

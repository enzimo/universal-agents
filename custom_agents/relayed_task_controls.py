"""What an agent answers when the team services relay a person's command to it (``ctl.agent.<agent>``).

The gateway sends ``tasks.list``, ``tasks.list_finished``, ``tasks.remove``, ``tasks.purge``
and ``debug.dump`` to the team services, which pass them to the host running the agent with
the gateway's command token unchanged (README "Relays to an agent's host"). The agent
answers with today's task controls (``custom_agents.runtime_task_controls``), so lists,
removals and their checks are unchanged:

- **Who asks** comes from the gateway's command token only: its person reference is read
  back from the gateway's copy of the team's people (``access_control.people_directory``),
  and a person who is unknown, disabled or removed gets ``not_allowed``. The relay must come
  from the team services with a token a gateway signed.
- **Lists and removals are the person's own** work, as before: the inventory is scoped to
  them, and a removal names the queue version the person saw (``seen_queue_digest``).
- **The context dump setting** is the team lead's (``UniversalAgent.apply_runtime_context_dump_settings``).

These handlers run on the agent's own event loop (``custom_agents.agent_host``).
"""

from __future__ import annotations

import logging
import asyncio
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import MISSING

from custom_messages.contracts.task_control_v1 import TaskControlCommand
from ua_kernel.task_errors import TaskRemovalNotAllowed
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, wire_optional
from custom_messages.wire.models import (
    DebugDumpBody,
    TasksListBody,
    TasksListFinishedBody,
    TasksPurgeBody,
    TasksRemoveBody,
    WireModel,
)
from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS, INLINE_TEXT_TYPE, REPLY_BODY_MAX_BYTES, encoded_size

_LOGGER = logging.getLogger(__name__)
_MESSAGE_MAX = 500
TASKS_PAGE_MAX = 20
_SHORTENED_BLOCKER_NOTE = "\n[Preview shortened. Ask the agent for the full question.]"


def _blocker_preview(text: str, *, agent_id: str, task_id: str) -> dict[str, str]:
    """Keep a saved question readable within the inline contract until blob transport exists."""
    if len(text) > INLINE_TEXT_MAX_CHARS:
        _LOGGER.warning("A task's waiting question exceeds the inline text limit; showing a preview. "
                        "event=task_blocker_preview_shortened agent=%s task=%s characters=%s limit=%s",
                        agent_id, task_id, len(text), INLINE_TEXT_MAX_CHARS)
        text = text[:INLINE_TEXT_MAX_CHARS - len(_SHORTENED_BLOCKER_NOTE)] + _SHORTENED_BLOCKER_NOTE
    return {"type": INLINE_TEXT_TYPE, "text": text}


def _message(outcome: str, message: str) -> dict[str, Any]:
    text = (message or "").strip() or "No details."
    return {"outcome": outcome, "message": text if len(text) <= _MESSAGE_MAX else text[: _MESSAGE_MAX - 1] + "…"}


def relayed_person(agent: Any, verified: VerifiedFrame) -> tuple[Optional[Any], str]:
    """The person a relayed command acts for, or None with why it is refused (logged)."""

    from custom_agents.manager_control_runtime import CommandPerson
    from custom_agents.task_context_runtime import people_directory

    authority, sender = verified.authority, verified.certificate
    reason = ""
    person = None
    if sender is None or "team_services" not in sender.roles:
        reason = "Only the team services relay a person's command."
    elif authority is None or "gateway" not in authority.certificate.roles or authority.token.bound_to.type != "command" \
            or not isinstance(authority.token.person, str):
        reason = "The command carries no gateway's token for a person's command."
    else:
        people = people_directory(agent)
        now = people.person_by_ref(authority.token.person)
        if now is None:
            reason = "The command names a person this team does not know."
        elif not now.active or not now.roles:
            reason = f"The person is {now.describe()} in this team."
        else:
            person = CommandPerson(canonical_user_id=now.person_id, team_id=str(agent.team_id), roles=now.roles)
    if person is None:
        _LOGGER.warning("Refused a relayed command. event=relayed_command_refused agent=%s kind=%s reason=%s",
                        getattr(agent, "id", None), verified.frame.kind, reason)
    return person, reason


def _timestamp(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return format_timestamp(moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc))


async def _task_control(agent: Any, action: str, body: WireModel, person: Any) -> TaskControlCommand:
    from custom_agents.manager_control_runtime import (
        _cancel_runtime_work_roots,
        _runtime_work_root_summary,
        _runtime_work_roots,
    )
    from custom_agents._ports import TASK_CONTROL_RUNTIME_PORT

    reason = wire_optional(getattr(body, "reason", MISSING))
    command = TaskControlCommand(
        action=action,
        scope="user",
        target_task_id=wire_optional(getattr(body, "task_id", MISSING)),
        inventory_digest=wire_optional(getattr(body, "seen_queue_digest", MISSING)),
        task_offset=int(wire_optional(getattr(body, "offset", MISSING), 0)),
        task_limit=min(TASKS_PAGE_MAX, int(wire_optional(getattr(body, "limit", MISSING), TASKS_PAGE_MAX))),
        **({"reason": reason} if reason else {}),
    )
    response = command.model_copy(deep=True)
    response.roots, response.cancellation_receipts = [], []
    await TASK_CONTROL_RUNTIME_PORT.require().apply_task_control(agent, command, response, person=person, list_roots=_runtime_work_roots,
                             summarize_root=_runtime_work_root_summary, cancel_roots=_cancel_runtime_work_roots)
    return response


async def tasks_list(agent: Any, verified: VerifiedFrame) -> dict[str, Any]:
    person, reason = relayed_person(agent, verified)
    if person is None:
        return _message("not_allowed", reason)
    body = verified.require_body(TasksListBody)
    response = await _task_control(agent, "list_tasks", body, person)
    tasks = []
    for root in response.roots:
        row: dict[str, Any] = {"task_id": root.root_task_id, "state": root.state.value if hasattr(root.state, "value")
                               else str(root.state), "is_current": bool(root.is_current)}
        if root.problem_statement:
            row["problem_statement"] = root.problem_statement
        if root.is_parallel:
            row["is_parallel"] = True
        if root.queue_position is not None:
            row["queue_position"] = int(root.queue_position)
        if root.latest_activity_at:
            row["last_updated_at"] = _timestamp(root.latest_activity_at)
        if root.blocker:
            row["blocker"] = _blocker_preview(root.blocker, agent_id=str(agent.id), task_id=root.root_task_id)
        if root.latest_activity:
            row["latest_activity"] = root.latest_activity
        tasks.append(row)
    reply: dict[str, Any] = {"outcome": "ok", "tasks": tasks, "total": int(response.task_total or 0),
                             "queued_count": int(response.queued_task_count or 0),
                             "current_count": int(response.current_task_count or 0),
                             "queue_digest": str(response.inventory_digest)}
    return _page_reply(reply, int(body.offset))


async def tasks_list_finished(agent: Any, verified: VerifiedFrame) -> dict[str, Any]:
    from functools import partial

    from custom_agents._ports import TASK_CONTROL_RUNTIME_PORT

    person, reason = relayed_person(agent, verified)
    if person is None:
        return _message("not_allowed", reason)
    body = verified.require_body(TasksListFinishedBody)
    command = TaskControlCommand(action="list_finished_tasks", scope="user", task_offset=int(body.offset),
                                        task_limit=min(TASKS_PAGE_MAX, int(body.limit)))
    finished, total = await agent.task_manager.operations_runtime.run(
        partial(TASK_CONTROL_RUNTIME_PORT.require().finished_task_inventory, agent, person=person), command)
    tasks = []
    for item in finished:
        row: dict[str, Any] = {"task_id": item.task_id, "state": item.state,
                               "owner_agent_id": item.owner_agent_id or str(agent.id)}
        if item.problem_statement:
            row["problem_statement"] = item.problem_statement
        if item.finished_at:
            row["finished_at"] = _timestamp(item.finished_at)
        if item.answer:
            row["answer"] = item.answer
        if item.owner_agent_name:
            row["owner_agent_name"] = item.owner_agent_name
        tasks.append(row)
    reply: dict[str, Any] = {"outcome": "ok", "tasks": tasks, "total": int(total)}
    return _page_reply(reply, int(body.offset))


def _page_reply(reply: dict[str, Any], offset: int) -> dict[str, Any]:
    """Return whole rows that fit the signed frame, with an offset for the next request."""
    rows = reply["tasks"]
    while rows:
        following = offset + len(rows)
        if following < reply["total"]:
            reply["next_offset"] = following
        else:
            reply.pop("next_offset", None)
        if encoded_size(reply) <= REPLY_BODY_MAX_BYTES:
            return reply
        rows.pop()
    if reply["total"] > offset:
        return _message("runtime_error", "A task is too large to show here. Ask the agent to inspect its history.")
    reply.pop("next_offset", None)
    return reply


async def _removal(agent: Any, verified: VerifiedFrame, action: str) -> dict[str, Any]:
    person, reason = relayed_person(agent, verified)
    if person is None:
        return _message("not_allowed", reason)
    body = verified.require_body((TasksRemoveBody, TasksPurgeBody))
    try:
        response = await _task_control(agent, action, body, person)
    except TaskRemovalNotAllowed as exc:
        _LOGGER.warning(
            "Refused unauthorized relayed task removal. event=relayed_task_removal_not_allowed "
            "agent=%s action=%s person=%s reason=%s",
            getattr(agent, "id", None),
            action,
            person.canonical_user_id,
            exc.reason or "denied",
        )
        return _message("not_allowed", "Task removal requires its owner's authorization.")
    if response.inventory_digest != body.seen_queue_digest and not response.cancellation_receipts:
        return {"outcome": "queue_changed", "current_digest": str(response.inventory_digest),
                "message": _message("queue_changed", response.message or "")["message"]}
    if action == "remove_task" and not response.cancellation_receipts and not response.success:
        return _message("not_found", response.message)
    receipts = [{"root_task_id": receipt.root_task_id, "cancelled_task_count": int(receipt.cancelled_task_count),
                 "stop_signals_sent": int(receipt.stop_signals_sent),
                 "unconfirmed_worker_count": int(receipt.unconfirmed_worker_count),
                 "state": "confirmed" if receipt.confirmed else "failed"}
                for receipt in response.cancellation_receipts]
    return {"outcome": "ok", "receipts": receipts, "removed": len(receipts),
            "queue_digest": str(response.inventory_digest), "all_confirmed": all(r["state"] == "confirmed" for r in receipts)}


async def tasks_remove(agent: Any, verified: VerifiedFrame) -> dict[str, Any]:
    return await _removal(agent, verified, "remove_task")


async def tasks_purge(agent: Any, verified: VerifiedFrame) -> dict[str, Any]:
    return await _removal(agent, verified, "purge_tasks")


async def debug_dump(agent: Any, verified: VerifiedFrame) -> dict[str, Any]:
    person, reason = relayed_person(agent, verified)
    if person is None:
        return _message("not_allowed", reason)
    if not getattr(agent, "is_team_lead", False):
        return _message("not_allowed", "Context dumps are the team lead's setting.")
    body = verified.require_body(DebugDumpBody)
    applied = agent.apply_runtime_context_dump_settings(enabled=bool(body.enabled), mode=str(body.mode),
                                                        source=f"person:{person.canonical_user_id}")
    return {"outcome": "ok", "enabled": bool(applied["enabled"]), "mode": str(applied["mode"])}


def _once(handler: Any) -> Any:
    async def answer(agent: Any, verified: VerifiedFrame) -> dict[str, Any]:
        from storage.operation_outcomes import CommandOutcome, OutcomeKeyTaken, is_receipt
        from storage.relayed_command_outcomes import RelayedCommandOutcomes

        person, reason = relayed_person(agent, verified)
        if person is None:
            return _message("not_allowed", reason)
        cached = getattr(agent, "_relayed_command_outcomes", None)
        if isinstance(cached, RelayedCommandOutcomes):
            store = cached
        else:
            store = await asyncio.to_thread(RelayedCommandOutcomes, agent.task_manager.storage_settings)
            agent._relayed_command_outcomes = store
        outcome = CommandOutcome(team_id=str(agent.team_id), person_id=person.canonical_user_id,
                                 retry_key=verified.frame.idempotency_key, kind=verified.frame.kind,
                                 body_digest=verified.frame.body_digest, now=datetime.now(timezone.utc),
                                 reply_for=lambda reply: reply)
        try:
            previous = await asyncio.to_thread(store.admit, outcome)
        except OutcomeKeyTaken:
            return _message("not_allowed", "This request id was already used. Send the command again.")
        if previous is not None:
            if is_receipt(previous):
                _LOGGER.warning("A relayed command's result is still unknown; it is not carried out again. "
                                "event=relayed_command_outcome_unknown agent=%s kind=%s retry_key=%s",
                                agent.id, outcome.kind, outcome.retry_key)
                return _message("runtime_error", "The command may have finished. Refresh to check its result.")
            return previous
        reply = await handler(agent, verified)
        return await asyncio.to_thread(store.complete, outcome, reply)

    return answer


RELAYED_HANDLERS = {
    "tasks.list": tasks_list,
    "tasks.list_finished": tasks_list_finished,
    "tasks.remove": _once(tasks_remove),
    "tasks.purge": _once(tasks_purge),
    "debug.dump": _once(debug_dump),
}

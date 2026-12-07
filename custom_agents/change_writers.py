"""Who an agent's change is for, from verified identity only, for the change ledger (``storage.change_ledger``).

Every store the ledger covers asks here, so an agent's writer is worked out
the same way everywhere: from the active task's signed context or schedule
run identity (``custom_agents.access_runtime.verified_task_context``), never
from fields in a message or tool call.

- A context the gateway signed for a person is that person's request; its
  context id is the request id (``AgentPrincipal.work_id``).
- Any other context for a person (signed by the scheduler) is scheduled work.
- No valid context is work for nobody: system upkeep, which never counts
  against a request.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from custom_messages.wire.authority_bindings import GATEWAY_ISSUER_ROLE
from storage.change_ledger import ChangeWriter, work_writer


@dataclass(frozen=True)
class VerifiedWork:
    """Whom the agent's active task works for, checked."""

    person_id: str  # empty for work for nobody
    work_id: str  # the signed context id; empty without a valid context
    request_id: str  # the work id, for a person's request or person scheduled run (R3)
    conflict_checks: bool  # the operator's agent.request_conflict_checks switch, as this agent read it
    is_scheduled: bool = False  # True for a person's scheduled run (R3)
    coordination_id: str = ""  # unified coordination_identity(context, root_task_id) (C18)

    def change_writer(self) -> ChangeWriter:
        return work_writer(
            person_id=self.person_id,
            request_id=self.request_id,
            checked=self.conflict_checks,
            scheduled=self.is_scheduled,
            coordination_request_id=self.coordination_id or self.work_id,
        )


def coordination_identity(context: Any, root_task_id: str = "") -> str:
    """Single canonical shared-work request identity used by both covered writes and shared_work.* handlers (C01, C18).

    - When the work carries a verified signed context or schedule run identity, returns its
      ``context_id`` (``AgentPrincipal.work_id`` / ``AuthorityToken.bound_to.request_id`` /
      ``ScheduleRunIdentityV1.context_id``).
    - Otherwise (no-context system work), returns the verified ``root_task_id`` of the active task.
    - Returns ``""`` only when outside both a verified context and any bound task.
    """

    ctx_id = str(context.context_id or "").strip() if context is not None else ""
    if ctx_id:
        return ctx_id
    return str(root_task_id or "").strip()


def _active_root_task_id(agent: Any) -> str:
    """Resolve the active task's root task id from the bound runtime context (never model input)."""

    from custom_tools.runtime_context import active_tool_call, bound_task_id

    call = active_tool_call()
    task_id = str((call.task_id if call is not None and call.task_id else None) or bound_task_id() or "").strip()
    if not task_id:
        return ""
    task_manager = getattr(agent, "task_manager", None)
    if task_manager is None or not hasattr(task_manager, "get_task_info"):
        return task_id
    seen: set[str] = set()
    current_id = task_id
    while current_id and current_id not in seen:
        seen.add(current_id)
        info = task_manager.get_task_info(current_id)
        if info is None:
            break
        p1_root = str(getattr(info, "protocol1_root_task_id", "") or "").strip()
        if p1_root:
            return p1_root
        task_obj = getattr(info, "task", None)
        parent_id = str(getattr(task_obj, "parent_task_id", "") or "").strip() if task_obj is not None else ""
        if not parent_id:
            return current_id
        current_id = parent_id
    return current_id or task_id


def _work_from_context(context: Any, *, conflict_checks: bool, root_task_id: str = "") -> VerifiedWork:
    person_id = str(context.person_id or "") if context is not None else ""
    work_id = str(context.context_id or "") if context is not None else ""
    is_request = (
        context is not None
        and context.issuer == GATEWAY_ISSUER_ROLE
        and (not context.issuer_roles or GATEWAY_ISSUER_ROLE in context.issuer_roles)
        and context.schedule_id is None
        and bool(person_id)
    )
    is_scheduled = context is not None and bool(person_id) and not is_request
    return VerifiedWork(
        person_id=person_id,
        work_id=work_id,
        request_id=work_id if (is_request or is_scheduled) else "",
        conflict_checks=conflict_checks,
        is_scheduled=is_scheduled,
        coordination_id=coordination_identity(context, root_task_id),
    )


def verified_work(agent: Any) -> VerifiedWork:
    """The active task's verified work; without a valid context, work for nobody."""

    from custom_agents.access_runtime import verified_task_context

    return _work_from_context(
        verified_task_context(agent),
        conflict_checks=bool(getattr(agent, "_request_conflict_checks", True)),
        root_task_id=_active_root_task_id(agent),
    )


def verified_work_for_meta(agent: Any, meta: Any, *, root_task_id: str = "") -> VerifiedWork:
    """Verified work derived from a turn's message meta (for context assembly outside tool calls)."""

    from custom_agents.access_runtime import resolve_meta_identity

    try:
        context = resolve_meta_identity(agent, meta)
    except Exception:
        context = None
    return _work_from_context(
        context,
        conflict_checks=bool(getattr(agent, "_request_conflict_checks", True)),
        root_task_id=root_task_id or _active_root_task_id(agent),
    )


def agent_change_writer(agent: Any) -> ChangeWriter:
    """The change ledger writer for the agent's active task."""

    return verified_work(agent).change_writer()


__all__ = [
    "VerifiedWork",
    "agent_change_writer",
    "coordination_identity",
    "verified_work",
    "verified_work_for_meta",
]

"""``apply_change``: apply a staged change once it is approved (access_control.changes).

Plan tools stage exact changes and return a ``change_id``. This tool:

- with authorization on, applies at once when the agent and its person
  already hold the change's level (team-owned or administrator-only changes,
  such as team skills and model choice); otherwise it
  stores a change request, pauses the task durably (``durable_wait_runtime``)
  without an in-process Strands interrupt, and, after a person approves the
  exact plan and the task resumes on a fresh turn, claims the approval once
  and applies the plan in this process;
- with authorization off, applies when the person agreed in conversation
  (``confirmed=true``).

A fresh turn after approval (or after a workflow's batch of approvals,
``request_access_workflow_approvals``) finds the standing request for the exact
``(change_id, plan_digest)`` through the shared
``change_approvals.latest_change_request_for_task`` lookup, so an approved
change is applied once and never asked for twice. Each service checks that its
plan can still apply (not applied yet, sources unchanged) before a person is
asked and again when applying; a plan that changed or went stale is refused,
and the agent stages it again.

The person's note from the Inbox (``decision_note``) is returned with every
decided outcome: applied, denied, or refused because the approved plan could
no longer apply. A restart ends this process before its result is read, so
the restart service also keeps the note in its receipt for the resumed task
(``custom_agents.runtime_restart_service``).
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from strands import tool
from strands.types.tools import ToolContext

from access_control.changes import ChangeAdapter, ChangeApproval
from access_control.decisions import HandDownRefused
from access_control.identity import IdentityRejected
from access_control.requests import AccessRequests
from custom_agents.change_followups import after_saved_change
from custom_messages.contracts.access_v2 import (
    AccessDecisionV1,
    AccessRequestStatus,
    AccessRequestV1,
    ChangeApprovalMode,
    ChangeProposalV1,
)
from custom_messages.contracts.task_v1 import ACCESS_REQUEST_INTERRUPT_KIND
from custom_tools.provider_contract import ToolProvider
from custom_tools.runtime_context import (
    DurableWaitRefused,
    active_task_context,
    durable_wait_reservation,
    get_agent_ref,
    request_durable_wait,
)
from custom_tools.tool_results import failed

logger = logging.getLogger(__name__)


# Refusals reported to the agent as ``status: refused`` rather than raised.
_REFUSALS: tuple[type[Exception], ...] = (
    HandDownRefused,
    IdentityRejected,
    FileExistsError,  # already applied
    FileNotFoundError,  # no such plan
    PermissionError,
    RuntimeError,
    ValueError,
)


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, default=str, sort_keys=True)


@dataclass
class _Applied:
    """A change trusted code applied; the adapter's follow-up step runs next."""

    agent: Any
    adapter: ChangeAdapter
    approval: ChangeApproval
    result: dict[str, Any]


@dataclass
class _Waiting:
    """A change request was submitted and the turn paused durably for approval."""

    payload: dict[str, Any]


def _applied(result: dict[str, Any], approval: ChangeApproval) -> str | dict[str, Any]:
    payload = {
        "status": "failed" if result.get("error") else "applied",
        "approval": approval.record(),
        "note": approval.note or None,
        "result": result,
    }
    return failed(payload) if result.get("error") else _json(payload)


def _agreement_needed(proposal: ChangeProposalV1) -> dict[str, Any]:
    return {
        "status": "agreement_required",
        "title": proposal.title,
        "effect": list(proposal.effect),
        "message": (
            "Authorization is off. Explain this change to the person and get their agreement "
            "in the conversation, then call apply_change again with confirmed=true."
        ),
    }


def _request_for_change(
    requests: AccessRequests,
    agent_id: str,
    task_id: str | None,
    proposal: ChangeProposalV1,
    *,
    agent_type: str | None = None,
) -> AccessRequestV1 | None:
    """Find the standing request for this exact plan via ``change_approvals.latest_change_request_for_task``."""

    from custom_agents.change_approvals import latest_change_request_for_task

    latest = latest_change_request_for_task(
        requests,
        agent_id=agent_id,
        agent_type=agent_type,
        task_id=task_id,
        proposal=proposal,
    )
    if latest is not None:
        logger.info(
            "Found the request for this change made by another call. event=change_request_found_by_change_id "
            "request_id=%s change_id=%s status=%s",
            latest.request_id,
            proposal.change_id,
            latest.status.value,
        )
    return latest


def _existing_request_for_call(
    agent: Any, requests: AccessRequests, proposal: ChangeProposalV1, tool_context: ToolContext
) -> tuple[Any, Any, str | None, str | None, AccessRequestV1 | None]:
    from custom_agents.access_runtime import runtime_access, task_access

    principal, person, task_id = task_access(agent, runtime_access(agent))
    tool_use_id = str(tool_context.tool_use.get("toolUseId") or "") or None
    found = _request_for_change(
        requests, principal.agent_id, task_id, proposal, agent_type=principal.agent_type
    )
    if found is not None:
        requests.notify_stored(found)
    return principal, person, task_id, tool_use_id, found


def _access_denied_result(decision: AccessDecisionV1, *, note: str | None = None) -> dict[str, Any]:
    refusal: dict[str, Any] = {
        "status": "access_denied",
        "reason": decision.reason,
        "next_step": decision.next_step,
    }
    if note:
        refusal["note"] = note
    return refusal


def _consume_held_change_access(agent: Any, proposal: ChangeProposalV1) -> AccessDecisionV1 | None:
    """Atomically consume one-time ``fn:changes`` and change-target grants right before a ``held_access`` apply.

    ``AccessDecisionHook`` checks ``apply_change`` with ``consume=False``
    (``DEFERRED_CONSUME_FUNCTIONS``) and ``AccessRequests.submit_change`` checks
    the change target non-consumingly via ``holds()``, so calls routed to the
    Inbox or refused during ``adapter.describe`` burn nothing. Right before
    ``adapter.apply`` on the ``held_access`` path, ``decide_held_change``
    re-evaluates and consumes both together in one all-or-nothing write.
    Returns the refusing ``AccessDecisionV1`` when denied, or None when allowed.
    """

    from custom_agents.access_runtime import decide_held_change

    decision = decide_held_change(agent, change_id=proposal.change_id, change_kind=proposal.kind)
    if decision is None or decision.allowed:
        return None
    return decision


def _changes_still_allowed(agent: Any, change_id: str) -> bool:
    """Read-only check whether ``apply_change`` (``fn:changes``) itself is still allowed."""

    from custom_agents.access_runtime import decide_call

    decision = decide_call(agent, "apply_change", {"change_id": change_id})
    return decision is None or decision.allowed


def _apply_or_fallback_held_change(
    agent: Any,
    adapter: ChangeAdapter,
    requests: AccessRequests,
    *,
    principal: Any,
    person: Any,
    proposal: ChangeProposalV1,
    reason: str,
    task_id: str | None,
    conversation_id: str | None,
    tool_use_id: str | None,
) -> dict[str, Any] | _Applied | AccessRequestV1:
    """Apply a held-access change after atomic consumption, or open an Inbox request if the target grant ran out."""

    denied = _consume_held_change_access(agent, proposal)
    if denied is None:
        approval = ChangeApproval(
            ChangeApprovalMode.HELD_ACCESS, principal.agent_type, datetime.now(timezone.utc)
        )
        result = adapter.apply(agent, proposal.change_id, approval)
        if not result.get("error"):
            requests.clear_superseded_change(
                requester=principal,
                person=person,
                proposal=proposal,
                task_id=task_id,
            )
        return _Applied(agent, adapter, approval, result)
    if not denied.blocking_policy_ids and _changes_still_allowed(agent, proposal.change_id):
        fallback = requests.submit_change(
            requester=principal,
            person=person,
            proposal=proposal,
            reason=reason,
            task_id=task_id,
            conversation_id=conversation_id,
            tool_use_id=tool_use_id,
        )
        if not fallback.already_held and fallback.request is not None:
            return fallback.request
    return _access_denied_result(denied)


def _consume_changes_and_claim(
    agent: Any,
    change_id: str,
    request_id: str,
    *,
    note: str | None = None,
) -> tuple[dict[str, Any] | None, AccessRequestV1 | None]:
    """Atomically consume one-time ``fn:changes`` access and claim the approved change in one transaction.

    The person's Inbox approval is the authority for the change target, so this
    path consumes only ``fn:changes`` (never target grants) and claims
    ``request_id`` in the same store write transaction.
    """

    from custom_agents.access_runtime import decide_call_and_claim_change

    decision, claimed = decide_call_and_claim_change(agent, change_id=change_id, request_id=request_id)
    if decision is not None and not decision.allowed:
        return _access_denied_result(decision, note=note), None
    return None, claimed


def _apply_approved(
    agent: Any,
    adapter: ChangeAdapter,
    requests: AccessRequests,
    request: AccessRequestV1,
    proposal: ChangeProposalV1,
) -> dict[str, Any] | _Applied:
    change = request.change
    assert change is not None
    note = request.decision_note or None
    if change.change_id != proposal.change_id or change.plan_digest != proposal.plan_digest:
        return {
            "status": "refused",
            "reason": "The plan changed after it was approved. Stage it again and call apply_change for the new change_id.",
            "note": note,
        }
    denied, claimed = _consume_changes_and_claim(agent, proposal.change_id, request.request_id, note=note)
    if denied is not None:
        return denied
    assert claimed is not None
    approval = ChangeApproval(
        ChangeApprovalMode.PERSON_APPROVAL,
        claimed.decided_by.id if claimed.decided_by else "unknown",
        claimed.decided_at_utc or datetime.now(timezone.utc),
        request_id=claimed.request_id,
        note=claimed.decision_note,
    )
    try:
        result = adapter.apply(agent, proposal.change_id, approval)
    except Exception as exc:
        requests.service.store.record_change_error(request.request_id, str(exc))
        logger.exception(
            "An approved change failed to apply. event=change_apply_failed request_id=%s change_id=%s",
            request.request_id,
            proposal.change_id,
        )
        if isinstance(exc, _REFUSALS):
            return {"status": "refused", "reason": str(exc), "note": note}
        raise
    if result.get("error"):
        requests.service.store.record_change_error(request.request_id, str(result["error"]))
    return _Applied(agent, adapter, approval, result)


def _decided(request: AccessRequestV1) -> dict[str, Any]:
    if request.status is AccessRequestStatus.DENIED:
        message = "The person denied this change. Do not apply it; tell them what will not happen."
    elif request.status is AccessRequestStatus.WITHDRAWN:
        message = "The request was withdrawn."
    else:
        message = "Still waiting for a person to decide. Do not stage the change again."
    return {
        "status": request.status.value,
        "request_id": request.request_id,
        "note": request.decision_note or None,
        "message": message,
    }


def _close_stale_request(agent: Any, change_id: str, why: str) -> str | None:
    """A person approved this call's change (or its batch's), but it can no longer apply.

    Uses up the approval and records why, as a failure while applying does,
    so the request shows it was not applied and the approval cannot be reused.
    Never hides the original refusal. Returns the approver's note, if any.
    """

    from custom_agents.access_runtime import agent_principal, runtime_access, runtime_requests, task_person

    try:
        access = runtime_access(agent)
        if not access.enabled:
            return None
        requests = runtime_requests(agent)
        _person, task_id = task_person(agent, access)
        principal = agent_principal(agent)
        agent_id = principal.agent_id
        request = None
        if task_id:
            batch = requests.service.store.change_requests_for_task(
                team_id=requests.service.team_id,
                agent_id=agent_id,
                task_id=task_id,
                change_id=change_id,
                agent_type=principal.agent_type,
            )
            request = batch[-1] if batch else None
        if request is None or request.status is not AccessRequestStatus.GRANTED or request.applied_at_utc is not None:
            return None
        requests.claim_change(request.request_id)
        requests.service.store.record_change_error(request.request_id, why)
        logger.warning(
            "An approved change could no longer apply. event=change_stale_after_approval request_id=%s reason=%s",
            request.request_id,
            why,
        )
        return request.decision_note or None
    except Exception:
        logger.exception("Could not record why an approved change did not apply. event=change_stale_record_failed")
        return None


def _decide_and_apply(
    change_id: str, reason: str, tool_context: ToolContext, confirmed: bool
) -> dict[str, Any] | _Applied | _Waiting:
    """The blocking part (plan checks, store, Cedar), run in a worker thread."""

    from custom_agents.access_runtime import runtime_access, runtime_requests
    from custom_agents.change_approvals import change_adapter

    agent = get_agent_ref()
    if agent is None:
        raise RuntimeError("No agent is running this tool.")
    adapter = change_adapter(change_id)
    try:
        proposal = adapter.describe(agent, change_id)
    except (FileExistsError, FileNotFoundError, PermissionError, ValueError) as exc:
        note = _close_stale_request(agent, change_id, str(exc))
        if note is None:
            raise
        return {"status": "refused", "reason": str(exc), "note": note}
    if not runtime_access(agent).enabled:
        if proposal.agreement_required and not confirmed:
            return _agreement_needed(proposal)
        approval = ChangeApproval(ChangeApprovalMode.AGREEMENT, "agreement", datetime.now(timezone.utc))
        return _Applied(agent, adapter, approval, adapter.apply(agent, change_id, approval))
    requests = runtime_requests(agent)
    principal, person, task_id, tool_use_id, request = _existing_request_for_call(
        agent, requests, proposal, tool_context
    )
    if request is not None and request.status is AccessRequestStatus.GRANTED:
        return _apply_approved(agent, adapter, requests, request, proposal)
    if request is not None and request.status is not AccessRequestStatus.WAITING:
        return _decided(request)
    with durable_wait_reservation():
        created_request = False
        if request is None:
            _task, meta = active_task_context(agent)
            submit_reason = str(reason or "").strip() or proposal.title
            conversation_id = getattr(meta, "conversation_id", None)
            outcome = requests.submit_change(
                requester=principal,
                person=person,
                proposal=proposal,
                reason=submit_reason,
                task_id=task_id,
                conversation_id=conversation_id,
                tool_use_id=tool_use_id,
            )
            if outcome.already_held or outcome.request is None:
                resolved = _apply_or_fallback_held_change(
                    agent,
                    adapter,
                    requests,
                    principal=principal,
                    person=person,
                    proposal=proposal,
                    reason=submit_reason,
                    task_id=task_id,
                    conversation_id=conversation_id,
                    tool_use_id=tool_use_id,
                )
                if not isinstance(resolved, AccessRequestV1):
                    return resolved
                request = resolved
            else:
                request = outcome.request
            created_request = True
        if request.status is AccessRequestStatus.WAITING:
            try:
                request_durable_wait(
                    kind=ACCESS_REQUEST_INTERRUPT_KIND,
                    wait_id=request.request_id,
                    reason={
                        "kind": ACCESS_REQUEST_INTERRUPT_KIND,
                        "access_request_id": request.request_id,
                        "summary": f"Waiting for a person to approve: {proposal.title}.",
                    },
                    tool_name="apply_change",
                    tool_use_id=tool_use_id or "",
                )
            except DurableWaitRefused as exc:
                if created_request:
                    try:
                        requests.withdraw(request.request_id, why=str(exc))
                    except HandDownRefused:
                        pass
                raise
            return _Waiting(_decided(request))
    if request.status is AccessRequestStatus.GRANTED:
        return _apply_approved(agent, adapter, requests, request, proposal)
    return _decided(request)


@tool(context=True)
async def apply_change(
    change_id: str, reason: str, tool_context: ToolContext, confirmed: bool = False
) -> str | dict[str, Any]:
    """Apply a staged change: the change_id a plan tool returned.

    With authorization on, a person approves the exact change in the Inbox:
    your task pauses until they decide, then resumes so you can call
    apply_change again to apply the approved plan (or follow a denial).
    `note` is what the person wrote with their decision; follow it. A change
    you already hold access for (such as a model choice for an administrator
    who gave you model choice) applies at once. A change already approved
    through request_access_workflow_approvals is applied without asking again.
    `confirmed` does not count as approval then. With authorization off,
    explain the change, get the person's agreement in the conversation, and
    call with confirmed=true. Give a plain reason people will read.
    """

    from custom_agents.access_runtime import AuthorizationOff

    refusals: tuple[type[Exception], ...] = (AuthorizationOff, *_REFUSALS)
    try:
        outcome = await asyncio.to_thread(_decide_and_apply, change_id, reason, tool_context, confirmed)
    except refusals as exc:
        return failed({"status": "refused", "reason": str(exc)})
    if isinstance(outcome, _Waiting):
        return _json(outcome.payload)
    if isinstance(outcome, dict):
        # Staging already succeeded in the plan tool. This call did not
        # apply the change, so later calls chosen on that assumption stop.
        return failed(outcome)
    result = outcome.result
    follow_up = getattr(outcome.adapter, "after_apply", None)
    if callable(follow_up) and not result.get("error"):
        with after_saved_change(result, record_id=change_id, step="notifying agents after the change", logger=logger):
            # The adapter already applied the plan. A failed notification or
            # reload must preserve that receipt, even if it returns an error.
            followed = await follow_up(outcome.agent, dict(result))
            if followed.get("error"):
                raise RuntimeError(str(followed["error"]))
            result = followed
    return _applied(result, outcome.approval)


PROVIDER = ToolProvider("changes", (apply_change,))

__all__ = ["PROVIDER", "apply_change"]

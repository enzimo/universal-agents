"""``apply_change``: apply a staged change once it is approved (access_control.changes).

Plan tools stage exact changes and return a ``change_id``. This tool:

- with authorization on, applies at once when the agent and its person
  already hold the change's level (team-owned or administrator-only changes,
  such as team skills and model choice); otherwise it
  stores a change request, pauses the task with the same local interrupt as
  ``request_access``, and, after a person approves the exact plan, claims the
  approval once and applies the plan in this process;
- with authorization off, applies when the person agreed in conversation
  (``confirmed=true``).

Resumed calls find their request by the tool call's id, as ``request_access``
does; a request made by another call for the same exact plan (a workflow's
batch of approvals, ``request_access_workflow_approvals``) is found by its
change id, so the batch's approval is applied and never asked for twice. Each
service checks that its plan can still apply (not applied yet,
sources unchanged) before a person is asked and again when applying; a plan
that changed or went stale is refused, and the agent stages it again.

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
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from strands import tool
from strands.interrupt import InterruptException
from strands.types.tools import ToolContext

from access_control.changes import ChangeAdapter, ChangeApproval
from access_control.decisions import HandDownRefused
from access_control.identity import IdentityRejected
from access_control.requests import AccessRequests, refused_when_applied_text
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
from custom_tools.providers.access import ACCESS_REQUEST_INTERRUPT_NAME
from custom_tools.runtime_context import active_task_context, get_agent_ref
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
    requests: AccessRequests, agent_id: str, task_id: str | None, proposal: ChangeProposalV1
) -> AccessRequestV1 | None:
    """A request another call of this agent and task made for this exact plan.

    A workflow's batch of approvals (``request_access_workflow_approvals``)
    submits one change request per change; the agent then applies each with
    ``apply_change``. The latest request for the same change id and plan
    digest counts when it still waits, is approved and not yet applied, or
    was denied (reported, never asked again). A withdrawn or already used one
    does not, and a new request is made.
    """

    if not task_id:
        return None
    candidates = [
        request
        for request in requests.service.store.change_requests_for_task(
            team_id=requests.service.team_id, agent_id=agent_id, task_id=task_id, change_id=proposal.change_id
        )
        if request.change is not None and request.change.plan_digest == proposal.plan_digest
    ]
    latest = candidates[-1] if candidates else None
    if latest is None or latest.status is AccessRequestStatus.WITHDRAWN:
        return None
    if latest.status is AccessRequestStatus.GRANTED and latest.applied_at_utc is not None:
        return None
    logger.info(
        "Found the request for this change made by another call. event=change_request_found_by_change_id "
        "request_id=%s change_id=%s status=%s",
        latest.request_id,
        proposal.change_id,
        latest.status.value,
    )
    return latest


def _tool_call_arguments(tool_context: ToolContext, change_id: str) -> Mapping[str, Any]:
    raw_input = tool_context.tool_use.get("input") if isinstance(tool_context.tool_use, Mapping) else None
    if isinstance(raw_input, Mapping):
        return raw_input
    return {"change_id": change_id}


def _existing_request_for_call(
    agent: Any, requests: AccessRequests, proposal: ChangeProposalV1, tool_context: ToolContext
) -> tuple[Any, Any, str | None, str | None, AccessRequestV1 | None]:
    """Resolve call identity and find an existing change request by tool-use id or change id."""

    from custom_agents.access_runtime import runtime_access, task_access

    principal, person, task_id = task_access(agent, runtime_access(agent))
    tool_use_id = str(tool_context.tool_use.get("toolUseId") or "") or None
    if tool_use_id:
        existing = requests.service.store.request_for_tool_use(
            team_id=requests.service.team_id, agent_id=principal.agent_id, task_id=task_id, tool_use_id=tool_use_id
        )
        if existing is not None:
            return principal, person, task_id, tool_use_id, existing
    found = _request_for_change(requests, principal.agent_id, task_id, proposal)
    return principal, person, task_id, tool_use_id, found


def _access_denied_result(decision: AccessDecisionV1, *, note: str | None = None) -> dict[str, Any]:
    refusal: dict[str, Any] = {
        "status": "access_denied",
        "reason": decision.reason,
        "next_step": decision.next_step,
        "tool_id": decision.tool_id,
        "operation": decision.operation,
        "level": decision.level.value,
    }
    if note:
        refusal["note"] = note
    return refusal


def _consume_held_change_access(
    agent: Any, proposal: ChangeProposalV1, *, arguments: Mapping[str, Any]
) -> AccessDecisionV1 | None:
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

    decision = decide_held_change(
        agent, change_id=proposal.change_id, change_kind=proposal.kind, arguments=arguments
    )
    if decision is None or decision.allowed:
        return None
    return decision


def _changes_still_allowed(agent: Any, change_id: str, *, arguments: Mapping[str, Any]) -> bool:
    """Read-only check whether ``apply_change`` (``fn:changes``) itself is still allowed."""

    from custom_agents.access_runtime import decide_call

    decision = decide_call(agent, "apply_change", arguments)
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
    arguments: Mapping[str, Any],
) -> dict[str, Any] | _Applied | AccessRequestV1:
    """Apply a held-access change after atomic consumption, or open an Inbox request if the target grant ran out."""

    denied = _consume_held_change_access(agent, proposal, arguments=arguments)
    if denied is None:
        approval = ChangeApproval(
            ChangeApprovalMode.HELD_ACCESS,
            principal.agent_type,
            datetime.now(timezone.utc),
            plan_digest=proposal.plan_digest,
        )
        return _Applied(agent, adapter, approval, adapter.apply(agent, proposal.change_id, approval))
    if not denied.blocking_policy_ids and _changes_still_allowed(agent, proposal.change_id, arguments=arguments):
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
    requests: AccessRequests,
    change_id: str,
    request_id: str,
    *,
    note: str | None = None,
    arguments: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, AccessRequestV1 | None]:
    """Atomically consume one-time ``fn:changes`` access and claim the approved change in one transaction.

    ``AccessDecisionHook`` checks ``apply_change`` with ``consume=False``
    (``DEFERRED_CONSUME_FUNCTIONS``) so a call that pauses for Inbox approval
    preserves its one-time grant across the wait and restarts. Right before
    ``adapter.apply`` (after digest, owner, and kind checks pass),
    ``decide_call_and_claim_change`` consumes any one-time ``fn:changes`` grant
    and claims ``request_id`` together so a conflict or crash rolls back both
    tables atomically.
    """

    from custom_agents.access_runtime import decide_call_and_claim_change

    decision, claimed = decide_call_and_claim_change(
        agent, change_id=change_id, request_id=request_id, arguments=arguments
    )
    if decision is None:
        return None, requests.claim_change(request_id)
    if not decision.allowed:
        return _access_denied_result(decision, note=note), None
    return None, claimed


def _approval_mismatch(
    stored: ChangeProposalV1,
    current: ChangeProposalV1,
) -> tuple[str, str] | None:
    """Describe why a stored approval for the same change_id no longer matches."""

    if stored.plan_digest != current.plan_digest:
        return (
            "The plan changed after it was approved. Stage it again and call apply_change for the new change_id.",
            f"mismatch=plan_digest stored_plan_digest={stored.plan_digest} current_plan_digest={current.plan_digest}",
        )
    owner_diff = stored.owner_person_id != current.owner_person_id
    kind_diff = stored.kind != current.kind
    if owner_diff and kind_diff:
        return (
            "Who may approve this change and its kind no longer match the approved request. "
            "Stage it again and call apply_change for the new change_id.",
            f"mismatch=owner,kind stored_owner={stored.owner_person_id} current_owner={current.owner_person_id} "
            f"stored_kind={stored.kind} current_kind={current.kind}",
        )
    if owner_diff:
        return (
            "Who may approve this change no longer matches the approved request. "
            "Stage it again and call apply_change for the new change_id.",
            f"mismatch=owner stored_owner={stored.owner_person_id} current_owner={current.owner_person_id}",
        )
    if kind_diff:
        return (
            "This change's kind no longer matches the approved request. "
            "Stage it again and call apply_change for the new change_id.",
            f"mismatch=kind stored_kind={stored.kind} current_kind={current.kind}",
        )
    return None


def _consume_stale_approval(
    requests: AccessRequests,
    request: AccessRequestV1,
    why: str,
    *,
    event: str,
    log_message: str,
    log_details: str,
) -> None:
    """Use up an approved request that can no longer apply and record why."""

    if request.applied_at_utc is None:
        requests.claim_change(request.request_id)
        requests.service.store.record_change_error(request.request_id, why)
    logger.warning(
        "%s event=%s request_id=%s %s",
        log_message,
        event,
        request.request_id,
        log_details,
    )


def _apply_approved(
    agent: Any,
    adapter: ChangeAdapter,
    requests: AccessRequests,
    request: AccessRequestV1,
    proposal: ChangeProposalV1,
    *,
    arguments: Mapping[str, Any],
) -> dict[str, Any] | _Applied:
    change = request.change
    assert change is not None
    note = request.decision_note or None
    if change.change_id != proposal.change_id:
        mismatch_reason = "This approval belongs to another change. Call apply_change again for this change_id."
        # This request belongs to a different change_id whose approval may still
        # be valid, so refuse without consuming or modifying it.
        logger.warning(
            "An approved change request belonged to another change. event=change_approval_mismatch "
            "request_id=%s mismatch=change_id stored_change_id=%s current_change_id=%s",
            request.request_id,
            change.change_id,
            proposal.change_id,
        )
        return {
            "status": "refused",
            "reason": mismatch_reason,
            "note": note,
        }
    mismatch = _approval_mismatch(change, proposal)
    if mismatch is not None:
        mismatch_reason, mismatch_detail = mismatch
        _consume_stale_approval(
            requests,
            request,
            mismatch_reason,
            event="change_approval_mismatch",
            log_message="An approved change no longer matched its stored proposal.",
            log_details=f"change_id={proposal.change_id} {mismatch_detail}",
        )
        return {
            "status": "refused",
            "reason": mismatch_reason,
            "note": note,
        }
    denied, claimed = _consume_changes_and_claim(
        agent, requests, proposal.change_id, request.request_id, note=note, arguments=arguments
    )
    if denied is not None:
        return denied
    assert claimed is not None
    assert claimed.change is not None
    approval = ChangeApproval(
        ChangeApprovalMode.PERSON_APPROVAL,
        claimed.decided_by.id if claimed.decided_by else "unknown",
        claimed.decided_at_utc or datetime.now(timezone.utc),
        request_id=claimed.request_id,
        note=claimed.decision_note,
        plan_digest=claimed.change.plan_digest,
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
    elif request.status is AccessRequestStatus.REFUSED:
        message = f"{refused_when_applied_text(request)} Nothing was changed."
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


def _close_stale_request(agent: Any, tool_context: ToolContext, change_id: str, why: str) -> str | None:
    """A person approved this call's change (or its batch's), but it can no longer apply.

    Uses up the approval and records why, as a failure while applying does,
    so the request shows it was not applied and the approval cannot be reused.
    Never hides the original refusal. Returns the approver's note, if any.
    """

    from custom_agents.access_runtime import agent_principal, runtime_access, runtime_requests, task_person

    tool_use_id = str(tool_context.tool_use.get("toolUseId") or "")
    try:
        access = runtime_access(agent)
        if not access.enabled:
            return None
        requests = runtime_requests(agent)
        _person, task_id = task_person(agent, access)
        agent_id = agent_principal(agent).agent_id
        request = (
            requests.service.store.request_for_tool_use(
                team_id=requests.service.team_id, agent_id=agent_id, task_id=task_id, tool_use_id=tool_use_id
            )
            if tool_use_id
            else None
        )
        if request is None and task_id:
            batch = requests.service.store.change_requests_for_task(
                team_id=requests.service.team_id, agent_id=agent_id, task_id=task_id, change_id=change_id
            )
            request = batch[-1] if batch else None
        if (
            request is None
            or request.status is not AccessRequestStatus.GRANTED
            or request.applied_at_utc is not None
            or request.change is None
            or request.change.change_id != change_id
        ):
            return None
        _consume_stale_approval(
            requests,
            request,
            why,
            event="change_stale_after_approval",
            log_message="An approved change could no longer apply.",
            log_details=f"change_id={change_id} reason={why}",
        )
        return request.decision_note or None
    except Exception:
        logger.exception("Could not record why an approved change did not apply. event=change_stale_record_failed")
        return None


def _decide_and_apply(
    change_id: str, reason: str, tool_context: ToolContext, confirmed: bool
) -> dict[str, Any] | _Applied:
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
        note = _close_stale_request(agent, tool_context, change_id, str(exc))
        if note is None:
            raise
        return {"status": "refused", "reason": str(exc), "note": note}
    if not runtime_access(agent).enabled:
        if proposal.agreement_required and not confirmed:
            return _agreement_needed(proposal)
        approval = ChangeApproval(
            ChangeApprovalMode.AGREEMENT,
            "agreement",
            datetime.now(timezone.utc),
            plan_digest=proposal.plan_digest,
        )
        return _Applied(agent, adapter, approval, adapter.apply(agent, change_id, approval))
    requests = runtime_requests(agent)
    call_args = _tool_call_arguments(tool_context, change_id)
    principal, person, task_id, tool_use_id, request = _existing_request_for_call(
        agent, requests, proposal, tool_context
    )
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
                arguments=call_args,
            )
            if not isinstance(resolved, AccessRequestV1):
                return resolved
            request = resolved
        else:
            request = outcome.request
    if request.status is AccessRequestStatus.WAITING:
        tool_context.interrupt(
            ACCESS_REQUEST_INTERRUPT_NAME,
            reason={
                "kind": ACCESS_REQUEST_INTERRUPT_KIND,
                "access_request_id": request.request_id,
                "summary": f"Waiting for a person to approve: {proposal.title}.",
            },
        )
        request = requests.service.store.get_request(request.request_id) or request
    if request.status is AccessRequestStatus.GRANTED:
        return _apply_approved(agent, adapter, requests, request, proposal, arguments=call_args)
    return _decided(request)


@tool(context=True)
async def apply_change(
    change_id: str, reason: str, tool_context: ToolContext, confirmed: bool = False
) -> str | dict[str, Any]:
    """Apply a staged change: the change_id a plan tool returned.

    With authorization on, a person approves the exact change in the Inbox:
    your task pauses until they decide, then the change is applied and this
    returns the result. `note` is what the person wrote with their decision;
    follow it. A change you already hold access for (such as a
    model choice for an administrator who gave you model choice) applies at
    once. A change already approved through
    request_access_workflow_approvals is applied without asking again.
    `confirmed` does not count as approval then. With
    authorization off, explain the change, get the person's agreement in the
    conversation, and call with confirmed=true. Give a plain reason people
    will read.
    """

    from custom_agents.access_runtime import AuthorizationOff

    refusals: tuple[type[Exception], ...] = (AuthorizationOff, *_REFUSALS)
    try:
        outcome = await asyncio.to_thread(_decide_and_apply, change_id, reason, tool_context, confirmed)
    except InterruptException:
        raise
    except refusals as exc:
        return failed({"status": "refused", "reason": str(exc)})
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

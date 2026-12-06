"""Lead-side ``svc.team`` callers for ``requests.pause``, ``requests.resume``, and ``access.withdraw`` (A4, C04).

All three commands are sent strictly by a team lead carrying the request's signed
``root_task`` authority token. Short ``T<n>`` task labels are resolved through
``custom_agents.label_intent.resolve_target_reference`` before calling ``svc.team``.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from custom_agents.agent_requests import ask_team
from custom_agents.label_intent import LABEL_KIND_TASK, resolve_target_reference
from custom_tools.runtime_context import active_signed_task_context, bound_task_id
from id_generation import new_id

_LOGGER = logging.getLogger(__name__)

REQUESTS_PAUSE_KIND = "requests.pause"
REQUESTS_RESUME_KIND = "requests.resume"
ACCESS_WITHDRAW_KIND = "access.withdraw"


def _require_lead_agent(agent: Any, kind: str) -> None:
    if not bool(getattr(agent, "is_team_lead", False)):
        raise PermissionError(f"{kind} may only be sent by the team lead.")


def _resolve_root_task_authority(
    agent: Any,
    *,
    root_task_id: str,
    explicit_authority: Optional[Mapping[str, Any]] = None,
) -> Mapping[str, Any]:
    """Locate the signed ``root_task`` authority token bound to ``root_task_id``."""

    def _matches(candidate: Any) -> Optional[Mapping[str, Any]]:
        if not isinstance(candidate, Mapping):
            return None
        bound_to = candidate.get("bound_to")
        if (
            isinstance(bound_to, Mapping)
            and bound_to.get("type") == "root_task"
            and str(bound_to.get("id") or "").strip() == root_task_id
        ):
            return candidate
        return None

    matched = _matches(explicit_authority)
    if matched is not None:
        return matched

    tm = getattr(agent, "task_manager", None)
    get_info = getattr(tm, "get_task_info", None)
    if callable(get_info):
        info = get_info(root_task_id)
        gw_ctx = getattr(getattr(info, "meta", None), "gateway_context", None) if info is not None else None
        tok = getattr(gw_ctx, "task_context", None) if gw_ctx is not None else None
        if isinstance(tok, Mapping):
            matched = _matches(tok)
        elif tok is not None and hasattr(tok, "model_dump"):
            matched = _matches(tok.model_dump(mode="json", exclude_none=True))
        if matched is not None:
            return matched

    active_ctx = active_signed_task_context(agent)
    matched = _matches(active_ctx)
    if matched is not None:
        return matched
    raise PermissionError(
        f"No signed root_task authority token bound to {root_task_id!r} is available for this request."
    )


def _clean_reason(reason: Optional[str]) -> Optional[str]:
    if not isinstance(reason, str):
        return None
    cleaned = reason.strip()[:500]
    return cleaned or None


async def pause_own_request(
    agent: Any,
    *,
    root_task_id: str,
    reason: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Send ``requests.pause`` on ``svc.team`` for the lead's own root task."""

    _require_lead_agent(agent, REQUESTS_PAUSE_KIND)
    resolved_root = resolve_target_reference(
        agent,
        root_task_id,
        expected_kind=LABEL_KIND_TASK,
        require_open=True,
        require_own_request=True,
    )
    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )
    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("req_pause")).strip(),
        "root_task_id": resolved_root,
    }
    cleaned_reason = _clean_reason(reason)
    if cleaned_reason:
        body["reason"] = cleaned_reason
    return await ask_team(
        agent,
        REQUESTS_PAUSE_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )


async def resume_own_request(
    agent: Any,
    *,
    root_task_id: str,
    reason: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Send ``requests.resume`` on ``svc.team`` for the lead's own paused root task."""

    _require_lead_agent(agent, REQUESTS_RESUME_KIND)
    resolved_root = resolve_target_reference(
        agent,
        root_task_id,
        expected_kind=LABEL_KIND_TASK,
        require_open=True,
        require_own_request=True,
    )
    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )
    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("req_resume")).strip(),
        "root_task_id": resolved_root,
    }
    cleaned_reason = _clean_reason(reason)
    if cleaned_reason:
        body["reason"] = cleaned_reason
    return await ask_team(
        agent,
        REQUESTS_RESUME_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )


async def withdraw_request_access(
    agent: Any,
    *,
    access_request_id: str,
    root_task_id: Optional[str] = None,
    reason: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Send ``access.withdraw`` on ``svc.team`` for an access request belonging to the lead's root task."""

    _require_lead_agent(agent, ACCESS_WITHDRAW_KIND)
    cleaned_access_req = str(access_request_id or "").strip()
    if not cleaned_access_req:
        raise ValueError("access_request_id must be non-empty")

    resolved_root = str(root_task_id or "").strip()
    if resolved_root:
        resolved_root = resolve_target_reference(
            agent,
            resolved_root,
            expected_kind=LABEL_KIND_TASK,
            require_open=True,
            require_own_request=True,
        )
    else:
        current = bound_task_id()
        if current:
            tm = getattr(agent, "task_manager", None)
            resolve_root = getattr(tm, "resolve_root_task_id", None)
            resolved_root = str(resolve_root(current) if callable(resolve_root) else current).strip()
    if not resolved_root:
        raise ValueError("withdraw_request_access requires a root_task_id or active task context.")

    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )
    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("acc_withdraw")).strip(),
        "access_request_id": cleaned_access_req,
    }
    cleaned_reason = _clean_reason(reason)
    if cleaned_reason:
        body["reason"] = cleaned_reason
    return await ask_team(
        agent,
        ACCESS_WITHDRAW_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )


__all__ = [
    "ACCESS_WITHDRAW_KIND",
    "REQUESTS_PAUSE_KIND",
    "REQUESTS_RESUME_KIND",
    "pause_own_request",
    "resume_own_request",
    "withdraw_request_access",
]

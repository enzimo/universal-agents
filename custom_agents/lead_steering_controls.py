"""Lead-side ``svc.team`` callers for ``steering.decide`` and ``intent.set`` (Phase 4 Step 5, 11A.4, CG-1).

Both commands are sent strictly by a team lead carrying the active request's signed
``root_task`` authority token (reusing ``custom_agents.lead_request_controls`` helpers).
Short ``T<n>`` / ``S<n>`` work-ledger labels are resolved before calling ``svc.team``.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Sequence

from custom_agents.agent_requests import ask_team
from custom_agents.label_intent import (
    LABEL_KIND_TASK,
    is_forbidden_raw_transport_id,
    resolve_target_reference,
)
from custom_agents.work_ledger import LABEL_KIND_SUBTASK
from custom_agents.lead_request_controls import (
    _active_bound_root_task_id,
    _require_lead_agent,
    _require_matches_active_turn_root,
    _resolve_root_task_authority,
)
from custom_agents.lead_steering_runtime import record_lead_steering_decision
from custom_messages.contracts.routing_v1 import (
    LEAD_GUIDANCE_SOURCE,
    normalize_intent_text,
)
from id_generation import new_id

_LOGGER = logging.getLogger(__name__)

STEERING_DECIDE_KIND = "steering.decide"
INTENT_SET_KIND = "intent.set"

VALID_PER_TASK_ACTIONS = frozenset({"guidance", "person_as_is", "release", "stop"})


def _resolve_root_task_id(agent: Any, root_task_id: Optional[str], *, kind: str) -> str:
    cleaned = str(root_task_id or "").strip()
    if cleaned:
        resolved = resolve_target_reference(
            agent,
            cleaned,
            expected_kind=LABEL_KIND_TASK,
            require_open=True,
            require_own_request=True,
        )
    else:
        resolved = str(_active_bound_root_task_id(agent) or "").strip()
    if not resolved:
        raise ValueError(f"{kind} requires a root_task_id or an active bound task turn.")
    _require_matches_active_turn_root(agent, resolved_root=resolved, kind=kind)
    return resolved


def _resolve_subtask_id(agent: Any, task_ref: str, *, root_task_id: str) -> str:
    cleaned = str(task_ref or "").strip()
    if not cleaned:
        raise ValueError("Each steering.decide action must include a non-empty task_id.")
    if is_forbidden_raw_transport_id(cleaned):
        raise ValueError("Steering action task_id must be a task ID or short subtask label, not a transport subject.")
    return resolve_target_reference(
        agent,
        cleaned,
        expected_kind=LABEL_KIND_SUBTASK,
        current_task_id=root_task_id,
        require_open=False,
        require_own_request=True,
        allow_raw_record_id=True,
    )


def _normalize_per_task_actions(
    agent: Any, actions: Sequence[Mapping[str, Any]], *, root_task_id: str
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in actions:
        if not isinstance(item, Mapping):
            raise ValueError("Each entry in steering.decide actions must be an object.")
        resolved_tid = _resolve_subtask_id(
            agent, str(item.get("task_id") or ""), root_task_id=root_task_id
        )
        raw_action = item.get("action")
        if not isinstance(raw_action, Mapping):
            raise ValueError(f"Action entry for {resolved_tid!r} must include an 'action' object.")
        action_type = str(raw_action.get("type") or "").strip().lower()
        if action_type not in VALID_PER_TASK_ACTIONS:
            raise ValueError(
                f"Unsupported steering.decide action.type {action_type!r}; expected one of {sorted(VALID_PER_TASK_ACTIONS)}."
            )
        action_obj: dict[str, Any] = {"type": action_type}
        if action_type == "guidance":
            text = str(raw_action.get("text") or "").strip()
            if not text:
                raise ValueError(f"guidance action for {resolved_tid!r} requires non-empty text.")
            action_obj["source"] = LEAD_GUIDANCE_SOURCE
            action_obj["text"] = text
            raw_atts = raw_action.get("attachments")
            if isinstance(raw_atts, Sequence) and not isinstance(raw_atts, (str, bytes)):
                action_obj["attachments"] = [dict(a) for a in raw_atts if isinstance(a, Mapping)]
        elif action_type == "stop":
            reason = str(raw_action.get("reason") or "").strip()
            if reason:
                action_obj["reason"] = reason[:500]
        normalized.append({"task_id": resolved_tid, "action": action_obj})
    return normalized


async def decide_steering_session(
    agent: Any,
    *,
    person_steering_id: str,
    decision: Mapping[str, Any],
    root_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Send signed ``steering.decide`` on ``svc.team`` for the lead's own active root task."""

    _require_lead_agent(agent, STEERING_DECIDE_KIND)
    cleaned_ps = str(person_steering_id or "").strip()
    if not cleaned_ps:
        raise ValueError("steering.decide requires a non-empty person_steering_id.")
    resolved_root = _resolve_root_task_id(agent, root_task_id, kind=STEERING_DECIDE_KIND)
    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )

    decision_type = str(decision.get("type") or "").strip().lower()
    encoded_decision: dict[str, Any]
    if decision_type == "decided":
        raw_actions = decision.get("actions")
        if not isinstance(raw_actions, Sequence) or isinstance(raw_actions, (str, bytes)):
            raise ValueError("steering.decide with type='decided' requires a list of actions.")
        encoded_decision = {
            "type": "decided",
            "actions": _normalize_per_task_actions(agent, raw_actions, root_task_id=resolved_root),
        }
        note = str(decision.get("note") or "").strip()
        if note:
            encoded_decision["note"] = note[:2000]
    elif decision_type == "extend_hold":
        until = str(decision.get("until") or "").strip()
        if not until:
            raise ValueError("steering.decide with type='extend_hold' requires an ISO-8601 'until' timestamp.")
        encoded_decision = {"type": "extend_hold", "until": until}
    else:
        raise ValueError(
            f"Unsupported steering.decide decision.type {decision_type!r}; expected 'decided' or 'extend_hold'."
        )

    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("steer_dec")).strip(),
        "person_steering_id": cleaned_ps,
        "root_task_id": resolved_root,
        "decision": encoded_decision,
    }
    reply = await ask_team(
        agent,
        STEERING_DECIDE_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )
    if isinstance(reply, Mapping) and reply.get("outcome") == "ok":
        record_lead_steering_decision(
            agent,
            root_task_id=resolved_root,
            person_steering_id=cleaned_ps,
            decision_type=decision_type,
        )
    return dict(reply) if isinstance(reply, Mapping) else {"outcome": "error", "raw": reply}


async def set_request_intent(
    agent: Any,
    *,
    seen_version: int,
    text: str,
    root_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Send signed ``intent.set`` on ``svc.team`` with optimistic concurrency (``seen_version``)."""

    _require_lead_agent(agent, INTENT_SET_KIND)
    if isinstance(seen_version, bool) or int(seen_version) < 0:
        raise ValueError("intent.set requires seen_version >= 0.")
    normalized_text = normalize_intent_text(text)
    if not normalized_text:
        raise ValueError("intent.set requires non-empty intent text.")
    resolved_root = _resolve_root_task_id(agent, root_task_id, kind=INTENT_SET_KIND)
    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )
    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("intent_set")).strip(),
        "root_task_id": resolved_root,
        "seen_version": int(seen_version),
        "text": normalized_text,
    }
    reply = await ask_team(
        agent,
        INTENT_SET_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )
    return dict(reply) if isinstance(reply, Mapping) else {"outcome": "error", "raw": reply}


__all__ = [
    "INTENT_SET_KIND",
    "STEERING_DECIDE_KIND",
    "VALID_PER_TASK_ACTIONS",
    "decide_steering_session",
    "set_request_intent",
]

"""Runtime control support for the trusted Strands tool surface."""

import json
import logging

from strands import tool

from custom_messages.contracts.runtime_v1 import RESTART_SCOPE_MANAGER
from custom_agents.runtime_restart_service import RuntimeRestartService
from custom_tools.provider_contract import ToolProvider
from custom_tools.runtime_context import get_agent_ref

logger = logging.getLogger(__name__)


@tool
def plan_runtime_restart(
    reason: str,
    scope: str = RESTART_SCOPE_MANAGER,
) -> str:
    """Stage a supervised restart with an immutable runtime-impact snapshot.

    Records affected processes, active/queued/waiting task identifiers and
    states, and, for an ``all`` restart, what each other agent answers it is
    running; an agent that does not answer within a few seconds is listed as
    not answering (its work is unknown). It never restarts anything: apply the
    returned change_id with apply_change; a person approves interrupting the
    listed tasks (or, with authorization off, agrees in chat). The approval
    holds while those tasks finish or change state; a new task the restart
    would interrupt, or an agent that stops answering, needs a fresh plan and
    approval.
    """
    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    try:
        return json.dumps(
            RuntimeRestartService(agent).stage(scope=scope, reason=reason),
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)}, default=str)


@tool
def get_runtime_restart_status(change_id: str) -> str:
    """Inspect a staged restart plan and whether its approval still applies.

    Shows whether the approval still covers the tasks it would interrupt
    (``still_applies``, ``new_interrupted_tasks``), its request to the
    supervisor, and the supervisor's receipt."""

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    try:
        return json.dumps(
            RuntimeRestartService(agent).status(change_id),
            default=str,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)}, default=str)


@tool
def recommend_host_join(
    join_id: str,
    suggested_decision: str,
    summary: str,
    notes: str = "",
) -> str:
    """Attach a read-only recommendation to a pending remote host join request in the Inbox.

    Only administrators can approve, narrow, or deny host joins; this tool adds plain-language
    context (suggested_decision: 'approve', 'narrow', or 'deny') for the administrator without
    altering the host's keys, endpoints, or scope.
    """

    from runtime_settings.protocol_features import (
        REMOTE_HOSTS_INACTIVE_MESSAGE,
        remote_hosts_active,
    )

    if not remote_hosts_active():
        return json.dumps({"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE})

    import asyncio

    from assistant_gateway.host_joins_client import HostJoinsAuthorityClient

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    live = getattr(bridge, "live_host", None) if bridge is not None else None
    if live is None:
        live = getattr(agent, "_protocol1_live_host", None)
    if live is None:
        return json.dumps({"error": "Protocol 1 host connection is unavailable for host_joins.recommend."})
    cleaned_join = str(join_id or "").strip()
    cleaned_decision = str(suggested_decision or "").strip()
    cleaned_summary = str(summary or "").strip()
    if not cleaned_join or not cleaned_summary or cleaned_decision not in {"approve", "narrow", "deny"}:
        return json.dumps({"error": "join_id, summary, and suggested_decision ('approve'|'narrow'|'deny') are required."})
    client = HostJoinsAuthorityClient(live)
    try:
        coro = client.recommend_join(
            join_id=cleaned_join,
            suggested_decision=cleaned_decision,
            summary=cleaned_summary,
            notes=str(notes or "").strip() or None,
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            result = asyncio.run(coro)
        else:
            future = asyncio.run_coroutine_threadsafe(coro, loop)
            result = future.result(timeout=20.0)
        return json.dumps(result, default=str)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, default=str)


@tool
def recommend_federation_link(
    target_kind: str,
    target_id: str,
    suggested_decision: str,
    summary: str,
    notes: str = "",
) -> str:
    """Attach a read-only recommendation to a pending federation pairing or external peer proposal.

    target_kind must be 'federation' (for a peer UA installation pairing_id) or
    'external_peer' (for an A2A/ACP peer_id). Only administrators may approve, narrow,
    deny, or revoke links; this tool never modifies keys, endpoints, or scope.
    """

    from runtime_settings.protocol_features import (
        FEDERATION_INACTIVE_MESSAGE,
        federation_active,
    )

    if not federation_active():
        return json.dumps({"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE})

    import asyncio

    from assistant_gateway.federation_client import FederationAuthorityClient

    agent = get_agent_ref()
    if agent is None:
        return json.dumps({"error": "Agent reference not set"})
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    live = getattr(bridge, "live_host", None) if bridge is not None else None
    if live is None:
        live = getattr(agent, "_protocol1_live_host", None)
    if live is None:
        return json.dumps({"error": "Protocol 1 host connection is unavailable for federation recommendations."})
    cleaned_kind = str(target_kind or "").strip()
    cleaned_id = str(target_id or "").strip()
    cleaned_decision = str(suggested_decision or "").strip()
    cleaned_summary = str(summary or "").strip()
    if (
        cleaned_kind not in {"federation", "external_peer"}
        or not cleaned_id
        or not cleaned_summary
        or cleaned_decision not in {"approve", "narrow", "deny"}
    ):
        return json.dumps(
            {
                "error": (
                    "target_kind ('federation'|'external_peer'), target_id, summary, "
                    "and suggested_decision ('approve'|'narrow'|'deny') are required."
                )
            }
        )
    client = FederationAuthorityClient(live)
    try:
        if cleaned_kind == "federation":
            coro = client.recommend_pairing(
                pairing_id=cleaned_id,
                suggested_decision=cleaned_decision,
                summary=cleaned_summary,
                notes=str(notes or "").strip() or None,
            )
        else:
            coro = client.recommend_external_peer(
                peer_id=cleaned_id,
                suggested_decision=cleaned_decision,
                summary=cleaned_summary,
                notes=str(notes or "").strip() or None,
            )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            result = asyncio.run(coro)
        else:
            future = asyncio.run_coroutine_threadsafe(coro, loop)
            result = future.result(timeout=20.0)
        return json.dumps(result, default=str)
    except Exception as exc:
        return json.dumps({"error": str(exc)}, default=str)


PROVIDER = ToolProvider(
    name="runtime_control",
    tools=(
        plan_runtime_restart,
        get_runtime_restart_status,
        recommend_host_join,
        recommend_federation_link,
    ),
)

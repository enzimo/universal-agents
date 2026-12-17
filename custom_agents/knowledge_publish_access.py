"""Advance approval for team knowledge changes (catalog tool ``fn:knowledge_publish``).

An agent working for a person only proposes team page changes
(``knowledge_base.service``). When the person has approved ahead of time, the
agent and the person both hold ``fn:knowledge_publish`` for this work and the
change is applied at once (owner's decision 2026-12-08). The person gives it:

- by approving an agent's ``request_access`` in the Inbox, for this request or,
  with **Keep for later tasks**, until revoked (TeamLead may hand it on);
- with the switch on the Knowledge page, which gives TeamLead a lasting grant
  for the person's work that it hands on to its workers' tasks
  (``assistant_gateway.knowledge_advance_approval``);
- with the ``/access`` chat command.

``may_publish`` is the knowledge service's ``may_publish`` port. It is asked
only when an agent working for a person changes a team page, never decides
whether the call itself may run (the pre-tool hook decided ``fn:knowledge``),
and never refuses: without the access the change becomes a proposal, as it
always did. So it is not bundled into the hook's ``decide_all``
(``custom_agents.call_access_checks``): it spends nothing and refuses nothing.
One-time grants never count (``include_one_time=False``): approving one page
is not approving a request's pages, and counting them would spend a use the
person meant for something else.

The check itself is ``access_control.knowledge_publish.holds_advance_approval``
(read-only, except recording a worker's hand-on). A check that cannot be made (authorization off, no verified identity, the
evaluator unavailable) counts as no approval, logged with the reason, so the
change is proposed rather than published.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from access_control.identity import IdentityRejected
from access_control.knowledge_publish import holds_advance_approval
from custom_agents.access_runtime import runtime_access, task_access
from custom_messages.records.knowledge import KnowledgeActor

logger = logging.getLogger(__name__)


def may_publish(agent: Any) -> Callable[[KnowledgeActor], bool]:
    """The knowledge service's ``may_publish`` port for an agent (module docstring)."""

    def check(actor: KnowledgeActor) -> bool:
        if not actor.is_agent or not actor.work_person_id:
            return False
        reason = ""
        try:
            access = runtime_access(agent)
            if access.service is None:
                return False  # authorization off: agents keep proposing
            principal, person, _task_id = task_access(agent, access)
            if person is None or person.person_id != actor.work_person_id:
                reason = "person_mismatch"
            else:
                return holds_advance_approval(access.service, principal, person, principal.work_id)
        except (IdentityRejected, RuntimeError, ValueError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "Advance approval for a team knowledge change could not be checked; the change is proposed. "
            "event=knowledge_advance_approval_unchecked agent_type=%s task_id=%s reason=%s",
            actor.agent_type, actor.task_id, reason,
        )
        return False

    return check


__all__ = ["may_publish"]

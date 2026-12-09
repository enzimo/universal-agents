"""Advance approval for team knowledge changes: the tool and the read-only check (``fn:knowledge_publish``).

When the agent and the person it works for both hold ``write`` on
``fn:knowledge_publish`` for this work, team page changes the agent makes are
applied at once instead of being proposed (owner's decision 2026-12-08).
Agents reach this check through ``custom_agents.knowledge_publish_access``;
the Knowledge page's switch (``assistant_gateway.knowledge_advance_approval``)
gives and removes the grant. One-time grants never count: approving one page
is not approving a request's pages.

``holds_advance_approval`` reads without writing (``AccessService.holds``,
the same Cedar policies, blocks and person-bound grants as every decision),
except for a worker whose team lead may hand the access on: then ``decide``
records the task's grant like every hand-on (``hand_on_for_task``), and it
is called only after a preview says it will succeed, so no refusal is
recorded for an agent that simply has no advance approval.
"""

from __future__ import annotations

from access_control.decisions import AccessService
from access_control.entities import AgentPrincipal, PersonPrincipal
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    ClassificationSource,
    OperationResolutionV1,
    TargetKind,
    TargetRefV1,
)

KNOWLEDGE_PUBLISH_TOOL_ID = "fn:knowledge_publish"
KNOWLEDGE_PUBLISH_OPERATION = "publish"
KNOWLEDGE_PUBLISH_LEVEL = AccessLevel.WRITE
KNOWLEDGE_PUBLISH_TARGET = TargetRefV1(kind=TargetKind.TOOL, id=KNOWLEDGE_PUBLISH_TOOL_ID)


def holds_advance_approval(
    service: AccessService, agent: AgentPrincipal, person: PersonPrincipal, task_id: str | None
) -> bool:
    """Whether the agent and the person hold ``fn:knowledge_publish`` for this work, without spending anything.

    ``task_id`` is the request the work belongs to (``AgentPrincipal.work_id``),
    which task-bound grants are matched on.
    """

    if not service.holds(
        person, KNOWLEDGE_PUBLISH_TARGET, KNOWLEDGE_PUBLISH_LEVEL,
        task_id=task_id, agent_type=agent.agent_type, include_one_time=False,
    ):
        return False
    if service.holds(
        agent, KNOWLEDGE_PUBLISH_TARGET, KNOWLEDGE_PUBLISH_LEVEL,
        task_id=task_id, person_id=person.person_id, include_one_time=False,
    ):
        return True
    if not service.may_hand_on_for_task(agent, person, KNOWLEDGE_PUBLISH_TARGET, KNOWLEDGE_PUBLISH_LEVEL, task_id):
        return False
    # A worker whose team lead may hand it on: record the task's grant through
    # the ordinary decision, which rechecks everything.
    decision = service.decide(
        agent=agent,
        person=person,
        resolution=OperationResolutionV1(
            tool_id=KNOWLEDGE_PUBLISH_TOOL_ID,
            operation=KNOWLEDGE_PUBLISH_OPERATION,
            level=KNOWLEDGE_PUBLISH_LEVEL,
            source=ClassificationSource.TRUSTED,
        ),
        task_id=task_id,
        consume=False,
        include_one_time=False,
        hand_on_for_task=True,
    )
    return decision.allowed


__all__ = [
    "KNOWLEDGE_PUBLISH_LEVEL",
    "KNOWLEDGE_PUBLISH_OPERATION",
    "KNOWLEDGE_PUBLISH_TARGET",
    "KNOWLEDGE_PUBLISH_TOOL_ID",
    "holds_advance_approval",
]

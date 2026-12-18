"""The Knowledge page's advance-approval switch: agents publish team pages without a proposal.

On, the signed-in person gives TeamLead lasting ``write`` access to
``fn:knowledge_publish`` for their own work, which TeamLead hands on
automatically to the workers it delegates that work to ("fire and forget",
like any delegable grant). From then on, team page changes agents make for
this person are applied at once instead of waiting in **My proposals**, except
changes with flagged private details (``access_control.knowledge_publish``,
owner's decision 2026-12-08). Off removes every grant of that tool given for
the person's work (lasting or for one request, to TeamLead or to a worker,
with whatever was handed on from it), so agents propose again from their next
change.

Like the Access page's history clean-up switch (``assistant_gateway.access_map``),
it changes grants only through ``AccessService.grant_by_person`` and
``revoke_by_person``, which decide whether this person may; roles come from
current memberships at every call. The grant is also listed with TeamLead's
other access on the Access page and can be removed there. An administrator's
grant for everyone's work keeps it on; the reply says so. With authorization
off there are no grants and agents always propose, so the switch is not offered.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

from access_control.decisions import HandDownRefused
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_type_id
from ua_kernel.agent_constants import AGENT_ROLE_TEAM_LEAD
from access_control.knowledge_publish import (
    KNOWLEDGE_PUBLISH_LEVEL,
    KNOWLEDGE_PUBLISH_TARGET,
    KNOWLEDGE_PUBLISH_TOOL_ID,
)
from access_control.operator_commands import list_grants
from access_control.requests import AccessRequests
from custom_messages.contracts.access_v2 import (
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
)

logger = logging.getLogger(__name__)

SWITCH_TEXT = (
    "Pages agents write for you go straight onto the team's pages instead of waiting here for you to publish them. "
    "Changes with private details, such as contact details or text from your memories, still wait for you. "
    "TeamArchitect passes this on to the agents it asks to help with your work."
)
GRANT_REASON = "Team knowledge pages without review, turned on on the Knowledge page."
ON_MESSAGE = "Agents working for you now publish team pages without asking. Changes with private details still wait here."
OFF_MESSAGE = "Agents working for you now propose team page changes here again, from their next change."
STILL_ON_MESSAGE = (
    "Your own approval is removed, but an administrator lets agents publish team pages for everyone's work, so they "
    "still do. Ask an administrator to remove it."
)
OFF_TEXT = (
    "Access control is off on this instance, so agents' team page changes always wait here for you; publish them "
    "together with the boxes above the list."
)
NOT_A_MEMBER_TEXT = "You are not an active member of this team, so there is nothing to turn on."
# Grants that keep the switch on: lasting ones (a grant for one request ends with it).
_LASTING = frozenset({GrantLifetime.UNTIL_REVOKED, GrantLifetime.UNTIL})


class GatewayKnowledgeAdvanceApproval:
    """Read and change the switch as the signed-in person (module docstring)."""

    def __init__(
        self,
        *,
        requests: Callable[[], AccessRequests],
        person: Callable[[str], PersonPrincipal | None],
        lead_agent_type: str,
        authorization_enabled: bool,
    ) -> None:
        self._requests = requests
        self._person = person
        self._lead_agent_type = lead_agent_type
        self._enabled = authorization_enabled

    # -- reading -------------------------------------------------------------------

    def _lead_subject(self, requests: AccessRequests) -> SubjectRefV1:
        return SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=agent_type_id(requests.service.team_id, self._lead_agent_type))

    def _grants_for_work(self, requests: AccessRequests, person: PersonPrincipal) -> list[GrantV1]:
        """Every active grant of the tool given for this person's work to an agent."""

        service = requests.service
        now = service.clock()
        return [
            grant
            for grant in list_grants(service.store, service.team_id)
            if grant.status is GrantStatus.ACTIVE
            and grant.kind is GrantKind.ACCESS
            and grant.target.kind is TargetKind.TOOL
            and grant.target.id == KNOWLEDGE_PUBLISH_TOOL_ID
            and grant.for_person_id == person.person_id
            and grant.subject.kind is not SubjectKind.USER
            and (grant.expires_at_utc is None or now < grant.expires_at_utc)
        ]

    def _view(self, requests: AccessRequests, person: PersonPrincipal) -> dict[str, Any]:
        """Whether TeamLead holds it lastingly for this person's work, and whether the person still may give it."""

        service = requests.service
        lead = AgentPrincipal(self._lead_agent_type, self._lead_agent_type, AGENT_ROLE_TEAM_LEAD, service.team_id)
        holds = service.holds(
            lead, KNOWLEDGE_PUBLISH_TARGET, KNOWLEDGE_PUBLISH_LEVEL,
            task_id=None, person_id=person.person_id, include_one_time=False,
        ) and service.holds(
            person, KNOWLEDGE_PUBLISH_TARGET, KNOWLEDGE_PUBLISH_LEVEL,
            task_id=None, agent_type=self._lead_agent_type, include_one_time=False,
        )
        own = [
            grant for grant in self._grants_for_work(requests, person)
            if grant.subject == self._lead_subject(requests) and grant.lifetime in _LASTING
        ]
        return {
            "available": KNOWLEDGE_PUBLISH_TOOL_ID in service.catalog.tools,
            "on": holds,
            "yours": bool(own),
            "description": SWITCH_TEXT,
            "notice": "",
        }

    def _state(self, person_id: str) -> dict[str, Any]:
        if not self._enabled:
            return {"available": False, "on": False, "yours": False, "description": SWITCH_TEXT, "notice": OFF_TEXT}
        person = self._person(person_id)
        if person is None:
            return {"available": False, "on": False, "yours": False, "description": SWITCH_TEXT, "notice": NOT_A_MEMBER_TEXT}
        return self._view(self._requests(), person)

    async def state(self, person_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._state, person_id)

    # -- changing ------------------------------------------------------------------

    def _turn_on(self, requests: AccessRequests, person: PersonPrincipal) -> None:
        service = requests.service
        spec = GrantV1(
            grant_id="new",
            team_id=service.team_id,
            kind=GrantKind.ACCESS,
            subject=self._lead_subject(requests),
            target=KNOWLEDGE_PUBLISH_TARGET,
            level=KNOWLEDGE_PUBLISH_LEVEL,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            # Handed on to TeamLead's workers for this person's work without asking.
            delegation_depth=1,
            delegation_mode=DelegationMode.AUTOMATIC,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
            reason=GRANT_REASON,
            created_at_utc=service.clock(),
            for_person_id=person.person_id,
        )
        refusal = service.grant_refusal(person, spec)
        if refusal:
            raise HandDownRefused(refusal)
        if service.covering_grant(spec) is not None:
            return
        created = service.grant_by_person(person, spec)
        logger.info(
            "A person let agents publish team knowledge pages for their work. event=knowledge_advance_approval_on "
            "person_id=%s grant_id=%s",
            person.person_id, created.grant_id,
        )

    def _turn_off(self, requests: AccessRequests, person: PersonPrincipal) -> None:
        """Remove every grant of the tool for this person's work that they may remove.

        One they may not remove (an administrator's for their work) is logged
        and left; the reply then says advance approval still applies.
        """

        revoked: list[str] = []
        for grant in self._grants_for_work(requests, person):
            try:
                revoked.extend(requests.service.revoke_by_person(person, grant.grant_id))
            except HandDownRefused as exc:
                logger.info(
                    "A grant of advance approval stays: the person may not remove it. "
                    "event=knowledge_advance_approval_kept person_id=%s grant_id=%s reason=%s",
                    person.person_id, grant.grant_id, exc,
                )
        logger.info(
            "A person stopped agents publishing team knowledge pages for their work. "
            "event=knowledge_advance_approval_off person_id=%s revoked=%s",
            person.person_id, ",".join(revoked) or "-",
        )

    def _set(self, person_id: str, on: bool) -> dict[str, Any]:
        if not self._enabled:
            raise HandDownRefused(OFF_TEXT)
        person = self._person(person_id)
        if person is None:
            raise HandDownRefused(NOT_A_MEMBER_TEXT)
        requests = self._requests()
        if on:
            self._turn_on(requests, person)
        else:
            self._turn_off(requests, person)
        view = self._view(requests, person)
        message = ON_MESSAGE if on else (STILL_ON_MESSAGE if view["on"] else OFF_MESSAGE)
        return {"advance_approval": view, "message": message}

    async def set(self, person_id: str, on: bool) -> dict[str, Any]:
        return await asyncio.to_thread(self._set, person_id, bool(on))


__all__ = ["GatewayKnowledgeAdvanceApproval", "SWITCH_TEXT"]

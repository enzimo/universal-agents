"""Who a person's command acts for, from its authority token only.

The gateway signs a command token for each person's command: bound to that command,
naming the person by their opaque reference (``custom_transport.protocol1.authority_tokens``).
``verify_frame`` has already checked the token's signature, issuer, lifetime and
binding. Here the team services check what only the handler can (README "Who may
present a token"): a command token comes only from the command's sender, the gateway host
that signed it. Then they turn the reference into the person and read their current
standing and roles from the gateway's copy of the team's people
(``access_control.people_directory``): a token names no roles, and a person disabled or
removed since the gateway signed it acts no more. The gateway brings that copy up to date
for the person before it sends their command (``assistant_gateway.team_services_client``).

Only gateway hosts present command tokens for people's own commands. Agents' operations
(root task tokens from lead and worker hosts) are not answered here yet: agents still
use their tools in their own process (plan 13B.4).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Optional

from access_control.people_directory import PeopleDirectory
from custom_messages.wire.authority_bindings import (
    SCHEDULE_OWNER_PERMIT_PREFIX,
    SCHEDULER_ISSUER_ROLE,
    is_schedule_permit_binding,
    is_unvouched_authority_binding,
)
from custom_messages.wire.frame import AUTHORITY_AT, COMMAND_BINDING, VerifiedFrame
from custom_messages.wire.ids import AGENT_ID
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import HostCertificate
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import TeamCustodyRepository

# The registry's role for the gateway's host, the only sender of people's own commands.
GATEWAY_ROLE = "gateway"
AGENT_HOST_ROLES = frozenset({"lead_host", "worker_host"})
ROOT_TASK_BINDING = "root_task"


@dataclass(frozen=True)
class CommandPerson:
    """The active person a gateway command acts for, with their current roles."""

    person_id: str
    team_id: str
    roles: tuple[str, ...]


@dataclass(frozen=True)
class PersonCheck:
    """Who a command acts for: ``person`` when they may act, else ``reason``.

    ``person_id`` names the person the token names whenever the team knows them, also
    when they may not act (disabled or removed): their refusal is a final answer, stored
    under their command like any other.
    """

    person: Optional[CommandPerson]
    reason: str
    person_id: Optional[str]


@dataclass(frozen=True)
class InstallActorCheck:
    """Who a ``schedules.install`` request acts for (gateway command or agent root task).

    ``owner_vouched`` is True only when the gateway signed the token for that person
    (a gateway command token or a gateway-signed root-task token from the person's own
    request, plan 13C.5). Scheduler-signed tokens (scheduled run tokens, schedule permits,
    and administrator owner permits) never vouch.
    """

    person: Optional[CommandPerson]
    reason: str
    person_id: Optional[str]
    from_gateway: bool = False
    from_agent: bool = False
    owner_vouched: bool = False
    permit_schedule_id: Optional[str] = None
    source_schedule_id: Optional[str] = None
    is_owner_permit: bool = False
    agent_id: Optional[str] = None
    gateway_signed_token: bool = False
    bound_root_task_id: Optional[str] = None
    bound_request_id: Optional[str] = None
    is_lead_host: bool = False
    session_agent_role: Optional[str] = None
    person_ref: Optional[str] = None
    gateway_runtime_id: Optional[str] = None


def work_decision_roles(
    roles: Iterable[str],
    *,
    root_task_id: Optional[str],
    request_id: Optional[str],
) -> tuple[str, ...]:
    """The roles a person's work is decided with: none under the scheduler's "no roles" marker.

    The scheduler signs a run of a schedule nobody vouched for with a request id (or a permit) that
    carries the marker (``is_unvouched_authority_binding``), and every receiver then decides that
    work as if its person held no role, whoever they are (``AuthorityTokenVerifier`` on agent hosts,
    ``resolve_root_task_caller`` here). A run's token and its custody record both keep the root
    task and request ids, so the team services apply the same rule wherever they build the person
    of an agent's work themselves: an access request sent over the wire, the access decision of
    ``knowledge.merge``, and the access list they sign for a task's holder.
    """

    if is_unvouched_authority_binding(str(root_task_id or ""), str(request_id or "")):
        return ()
    return tuple(roles)


def require_command_token_from_sender(verified: VerifiedFrame, logger: logging.Logger) -> None:
    """Refuse a command token presented by a host other than its signer (README "Who may present a token").

    Raises ``FrameRefused`` (``bad_authority``): the whole request is refused, as the contract has
    the handler do. ``verify_frame`` has already checked that a gateway host presents the token; with
    more than one gateway host that alone does not tell the command's sender from another gateway.
    """

    authority = verified.authority
    certificate = verified.certificate
    if authority is None or certificate is None or _signed_by_sender(authority.certificate, certificate):
        return
    logger.warning("Refused a command token presented by another host than the one that signed it. "
                   "event=team_command_token_wrong_sender kind=%s sender=%s signer=%s", verified.frame.kind,
                   certificate.runtime, authority.certificate.runtime)
    raise FrameRefused("bad_authority", "a command token is accepted only from the command's sender",
                       at=AUTHORITY_AT)


def command_person(verified: VerifiedFrame, people: PeopleDirectory, logger: logging.Logger) -> PersonCheck:
    """The command's person, or the reason it is refused (logged).

    Raises ``FrameRefused`` (``bad_authority``) when the token's signer is not the frame's
    sender: the whole request is refused, as the contract has the handler do.
    """

    authority = verified.authority
    certificate = verified.certificate
    reason = ""
    person = None
    person_id = None
    if authority is None or certificate is None or GATEWAY_ROLE not in certificate.roles:
        reason = "Only a person's own commands from the gateway are answered here."
    elif authority.token.bound_to.type != COMMAND_BINDING or not isinstance(authority.token.person, str):
        reason = "The command's authority names no person's command."
    else:
        require_command_token_from_sender(verified, logger)
        now = people.person_by_ref(authority.token.person)
        if now is None:
            reason = "The command names a person this team does not know."
        else:
            person_id = now.person_id
            if not now.active or not now.roles:
                reason = f"The person is {now.describe()} in this team."
            else:
                person = CommandPerson(now.person_id, people.team_id, now.roles)
    if person is None:
        logger.warning("Refused a command without an active person. event=team_command_person_refused kind=%s "
                       "sender=%s person=%s reason=%s", verified.frame.kind, verified.frame.issuer.runtime, person_id,
                       reason)
    return PersonCheck(person, reason, person_id)


def schedule_install_actor(
    verified: VerifiedFrame, people: PeopleDirectory, logger: logging.Logger
) -> InstallActorCheck:
    """Resolve who ``schedules.install`` acts for: a gateway command or an agent's root-task token.

    Gateway senders present a ``command`` token signed by themselves; lead/worker hosts
    present a ``root_task`` token signed by the gateway or scheduler. Permit-bound tokens
    (``schedule_permit:*`` / ``schedule_owner_permit:*``) are flagged via
    ``permit_schedule_id`` so the schedule handler validates the live schedule row.
    """

    authority = verified.authority
    certificate = verified.certificate
    if authority is None or certificate is None:
        return InstallActorCheck(None, "Missing authority token for schedule installation.", None)
    bound = authority.token.bound_to
    if bound.type == COMMAND_BINDING:
        check = command_person(verified, people, logger)
        return InstallActorCheck(
            person=check.person,
            reason=check.reason,
            person_id=check.person_id,
            from_gateway=True,
            from_agent=False,
            owner_vouched=check.person is not None,
            gateway_signed_token=check.person is not None,
            gateway_runtime_id=(
                str(verified.frame.issuer.runtime or "").strip() or None
                if check.person is not None
                else None
            ),
        )
    if bound.type != ROOT_TASK_BINDING:
        return InstallActorCheck(None, "Schedule installation requires a command or root-task authority token.", None)
    if not (set(certificate.roles) & AGENT_HOST_ROLES):
        return InstallActorCheck(None, "Only lead or worker hosts may present a root-task token here.", None)
    if not isinstance(authority.token.person, str):
        return InstallActorCheck(
            None, "A schedule installation requires an active person in the authority token.", None, from_agent=True
        )
    issuer_roles = authority.certificate.roles
    has_schedule_id = isinstance(authority.token.schedule_id, str)
    is_permit = is_schedule_permit_binding(bound.id)
    is_owner_permit = bool(is_permit and bound.id.startswith(SCHEDULE_OWNER_PERMIT_PREFIX))
    permit_schedule_id: Optional[str] = None
    source_schedule_id: Optional[str] = None
    owner_vouched = False
    if GATEWAY_ROLE in issuer_roles and not is_permit and not has_schedule_id:
        owner_vouched = True
    elif SCHEDULER_ISSUER_ROLE in issuer_roles:
        owner_vouched = False
        if is_permit:
            if not has_schedule_id:
                return InstallActorCheck(
                    None,
                    "A schedule permit token must be signed by the scheduler and name its schedule.",
                    None,
                    from_agent=True,
                )
            permit_schedule_id = str(authority.token.schedule_id)
        elif has_schedule_id:
            source_schedule_id = str(authority.token.schedule_id)
    else:
        return InstallActorCheck(
            None,
            "A root-task authority token must be signed by a gateway or scheduler certificate.",
            None,
            from_agent=True,
        )
    now = people.person_by_ref(authority.token.person)
    if now is None:
        reason = "The task token names a person this team does not know."
        logger.warning(
            "Refused a schedule installation without a known person. event=team_schedule_install_person_refused "
            "sender=%s reason=%s",
            verified.frame.issuer.runtime,
            reason,
        )
        return InstallActorCheck(
            None,
            reason,
            None,
            from_agent=True,
            owner_vouched=False,
            permit_schedule_id=permit_schedule_id,
            source_schedule_id=source_schedule_id,
            is_owner_permit=is_owner_permit,
        )
    if not now.active or not now.roles:
        reason = f"The person is {now.describe()} in this team."
        logger.warning(
            "Refused a schedule installation for an inactive person. event=team_schedule_install_person_refused "
            "sender=%s person=%s reason=%s",
            verified.frame.issuer.runtime,
            now.person_id,
            reason,
        )
        return InstallActorCheck(
            None,
            reason,
            now.person_id,
            from_agent=True,
            owner_vouched=False,
            permit_schedule_id=permit_schedule_id,
            source_schedule_id=source_schedule_id,
            is_owner_permit=is_owner_permit,
        )
    session = getattr(verified, "session", None)
    session_agent_role = (
        str(session.agent_role)
        if session is not None and isinstance(getattr(session, "agent_role", None), str)
        else None
    )
    raw_request_id = getattr(bound, "request_id", None)
    return InstallActorCheck(
        person=CommandPerson(now.person_id, people.team_id, now.roles),
        reason="",
        person_id=now.person_id,
        from_gateway=False,
        from_agent=True,
        owner_vouched=owner_vouched,
        permit_schedule_id=permit_schedule_id,
        source_schedule_id=source_schedule_id,
        is_owner_permit=is_owner_permit,
        agent_id=verified.frame.issuer.agent if isinstance(verified.frame.issuer.agent, str) else None,
        gateway_signed_token=owner_vouched,
        bound_root_task_id=str(bound.id) if isinstance(bound.id, str) and bound.id else None,
        bound_request_id=(
            str(raw_request_id)
            if isinstance(raw_request_id, str) and raw_request_id
            else (str(bound.id) if not is_permit and isinstance(bound.id, str) and bound.id else None)
        ),
        is_lead_host="lead_host" in set(certificate.roles),
        session_agent_role=session_agent_role,
        person_ref=authority.token.person,
    )


@dataclass(frozen=True)
class RootTaskCaller:
    """Verified agent caller resolved from a protocol 1 ``root_task`` token and custody check (C25).

    ``decision_roles`` is ``()`` for unvouched authority bindings (``is_unvouched_authority_binding``)
    and for team-maintenance calls (no person), matching ``AuthorityTokenVerifier`` so unvouched
    runs never inherit an administrator's or member's roles in access checks.
    """

    agent_id: str
    agent_type: str
    task_id: str
    root_task_id: str
    request_id: str
    person_id: str  # empty for team maintenance
    person: Optional[CommandPerson]
    decision_roles: tuple[str, ...]
    person_ref: Optional[str]
    schedule_id: Optional[str]
    unvouched: bool = False
    terminal_last_holder: bool = False


@dataclass(frozen=True)
class RootTaskCallerCheck:
    """Outcome of ``resolve_root_task_caller``: either ``caller`` or a ``not_allowed`` refusal reason."""

    caller: Optional[RootTaskCaller]
    reason: str = ""
    person_id: Optional[str] = None


def resolve_root_task_caller(
    verified: VerifiedFrame,
    *,
    task_id: str,
    people: PeopleDirectory,
    custody: TeamCustodyRepository,
    logger: logging.Logger,
    allow_inactive_person: bool = False,
    allow_terminal_last_holder: bool = False,
) -> RootTaskCallerCheck:
    """Resolve and verify an agent caller holding ``task_id`` under a ``root_task`` authority token (C25).

    Raises ``FrameRefused``:
    - ``wrong_sender`` when the frame does not come from a ``lead_host`` or ``worker_host``;
    - ``bad_authority`` when the session, ``root_task`` token, custody holder, ``root_task_id``
      binding, or ``person_ref`` binding fails verification (matching the contract's "Who asks,
      for whom" rule and sibling custody checks in ``change_reviews`` / ``access_requests``).

    Returns ``RootTaskCallerCheck(caller=None, reason=...)`` when the person named by the token
    is unknown or no longer active (unless ``allow_inactive_person`` is True, e.g. releasing an
    existing claim cleanly).
    """

    certificate = verified.certificate
    if certificate is None or not (AGENT_HOST_ROLES & set(certificate.roles)):
        raise FrameRefused(
            "wrong_sender",
            f"{verified.frame.kind} requires a lead_host or worker_host sender.",
        )
    session = verified.session
    if session is None:
        raise FrameRefused(
            "bad_authority",
            f"{verified.frame.kind} requires a verified agent session.",
            at=AUTHORITY_AT,
        )
    raw_agent = session.agent
    raw_type = session.agent_type
    if (
        not isinstance(raw_agent, str)
        or not AGENT_ID.fits(raw_agent)
        or not isinstance(raw_type, str)
        or not raw_type.strip()
    ):
        raise FrameRefused(
            "bad_authority",
            f"{verified.frame.kind} requires a valid agent identity.",
            at=AUTHORITY_AT,
        )

    authority = verified.authority
    if authority is None or authority.token.bound_to.type != ROOT_TASK_BINDING:
        raise FrameRefused(
            "bad_authority",
            f"{verified.frame.kind} requires a root_task authority token.",
            at=AUTHORITY_AT,
        )
    bound = authority.token.bound_to
    token_root_id = str(bound.id or "").strip()
    token_request_id = str(getattr(bound, "request_id", None) or "").strip()
    if (
        not token_root_id
        or is_schedule_permit_binding(token_root_id)
        or is_schedule_permit_binding(token_request_id)
    ):
        raise FrameRefused(
            "bad_authority",
            f"{verified.frame.kind} requires a root_task authority token, not a schedule permit.",
            at=AUTHORITY_AT,
        )

    clean_task_id = str(task_id or "").strip()
    if not clean_task_id:
        raise FrameRefused(
            "bad_authority",
            f"{verified.frame.kind} requires a valid task_id.",
            at=AUTHORITY_AT,
        )

    token_person_ref = authority.token.person if isinstance(authority.token.person, str) else None
    schedule_id = authority.token.schedule_id if isinstance(authority.token.schedule_id, str) else None
    unvouched = is_unvouched_authority_binding(token_root_id, token_request_id)

    # Custody verification (C25, matching change_reviews / access_requests):
    # - Untracked task is accepted only when token_root_id == task_id (legacy root wrapper).
    # - Tracked task must be STATE_CLAIMED by raw_agent with matching root_task_id and person_ref.
    custody_row = custody.get(people.team_id, clean_task_id)
    terminal_last_holder = False
    if custody_row is None:
        if token_root_id != clean_task_id:
            raise FrameRefused(
                "bad_authority",
                "Task is not tracked in team custody and carries no matching root_task authority.",
                at=AUTHORITY_AT,
            )
    else:
        if custody_row.holder_agent_id != raw_agent:
            raise FrameRefused(
                "bad_authority",
                "The sending agent does not currently hold this task.",
                at=AUTHORITY_AT,
            )
        if custody_row.state != STATE_CLAIMED:
            if allow_terminal_last_holder and custody_row.is_terminal:
                terminal_last_holder = True
            else:
                raise FrameRefused(
                    "bad_authority",
                    "The sending agent does not currently hold this task.",
                    at=AUTHORITY_AT,
                )
        if custody_row.root_task_id != token_root_id:
            raise FrameRefused(
                "bad_authority",
                "Authority token root_task does not match this task's root.",
                at=AUTHORITY_AT,
            )
        row_person_ref = str(custody_row.person_ref or "").strip() or None
        if row_person_ref != token_person_ref:
            raise FrameRefused(
                "bad_authority",
                "Authority token person does not match this task's owner.",
                at=AUTHORITY_AT,
            )

    person_cmd: Optional[CommandPerson] = None
    person_id = ""
    decision_roles: tuple[str, ...] = ()
    if token_person_ref is not None:
        now_person = people.person_by_ref(token_person_ref)
        if now_person is None:
            if not allow_inactive_person:
                reason = "The authority token names a person this team does not know."
                logger.warning(
                    "Refused root_task call for unknown person. event=team_root_task_person_refused "
                    "kind=%s agent=%s reason=%s",
                    verified.frame.kind,
                    raw_agent,
                    reason,
                )
                return RootTaskCallerCheck(None, reason=reason, person_id=None)
        else:
            person_id = now_person.person_id
            if not allow_inactive_person and (not now_person.active or (not unvouched and not now_person.roles)):
                reason = f"The person is {now_person.describe()} in this team."
                logger.warning(
                    "Refused root_task call for inactive person. event=team_root_task_person_refused "
                    "kind=%s agent=%s person=%s reason=%s",
                    verified.frame.kind,
                    raw_agent,
                    person_id,
                    reason,
                )
                return RootTaskCallerCheck(None, reason=reason, person_id=person_id)
            decision_roles = () if unvouched else tuple(now_person.roles)
            person_cmd = CommandPerson(person_id, people.team_id, decision_roles)

    request_id = token_request_id or token_root_id
    return RootTaskCallerCheck(
        caller=RootTaskCaller(
            agent_id=raw_agent,
            agent_type=raw_type,
            task_id=clean_task_id,
            root_task_id=token_root_id,
            request_id=request_id,
            person_id=person_id,
            person=person_cmd,
            decision_roles=decision_roles,
            person_ref=token_person_ref,
            schedule_id=schedule_id,
            unvouched=unvouched,
            terminal_last_holder=terminal_last_holder,
        ),
        person_id=person_id or None,
    )


def _signed_by_sender(signer: HostCertificate, sender: HostCertificate) -> bool:
    """Whether the token's signer is the host that sent the frame (by host, across certificate renewals)."""

    return (signer.installation, signer.runtime) == (sender.installation, sender.runtime)

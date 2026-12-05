"""Sign task contexts for work the manager starts on its own (scheduled runs).

The gateway signs contexts for people's requests. A schedule keeps firing long
after the request that created it, so each firing gets a fresh context signed
by the scheduler (``access_control.identity``, issuer ``scheduler``) for the
schedule's owner, taken from the authoritative schedule row.

Only the manager process holds the scheduler's signing key (``scheduler_signer``),
which also signs the team lead's guidance status proofs
(``GuidanceStatusProofV1``, verified by the gateway with
``ACCESS_CONTEXT_VERIFY_KEYS``) under its own domain in
``custom_agents.task_steering_runtime``. An agent running
inside it (the team lead, and workers the manager starts on demand as
threads) signs its runs here. A worker running as its own process (started
from team composition) has no key. It gives the run its schedule's permit
instead, which the manager signed once for the schedule
(``custom_agents.schedule_permits``; every check reads the owner's current
roles and standing, ``access_control.task_identity``). Only when the schedule
has no usable permit does it ask the manager to sign the run it claimed
(``custom_agents.scheduled_run_contexts``), and the manager signs with
``issue_scheduled_context`` below, by the same rules. Permits follow the same
vouching rule (``gateway_vouches``).

The owner's roles are their current ones, read at every run from the gateway's
copy of the team's people (``access_control.people_directory``), so a role
change, a disable or a removal applies at the next run. A disabled or removed
owner's schedules do not run at all (``inactive_owner``). Roles are given only
when the owner is vouched for: the schedule is system-managed (trusted runtime
code sets its owner), or the context saved with it was signed by the gateway
for that same person (a person's schedule is saved from the task that made
it; the signature is checked, its expiry ignored). Otherwise the run carries
no roles, so a person field nobody vouched for gains no one's roles.

Runs of the runtime's own maintenance schedule for built-in system agents are
the exception: they are system work, signed for no person
(``sign_system_context``). When such a run escalates to the team lead, the
lead's task works for that schedule's stored owner (``sign_system_escalation``),
so maintenance findings reach a person.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from access_control.identity import (
    ISSUER_GATEWAY,
    ISSUER_SCHEDULER,
    ContextSigner,
    ContextVerifier,
    IdentityRejected,
)
from access_control.ownership import CONTEXT_NAMES_NO_TASK
from access_control.people_directory import PeopleDirectory, PersonNow
from custom_messages.contracts.access_v2 import PersonStanding, SignedTaskContextV1, TaskContextV1
from custom_messages.contracts.routing_v1 import GatewayContext, PERSON_GATEWAY_FIELDS
from custom_messages.contracts.runtime_v1 import INTERNAL_IMPROVEMENT_AGENT_TYPE
from storage.access_repository import AccessRepository
from storage.config import StorageSettings

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def _scheduler_signer() -> ContextSigner | None:
    return ContextSigner.from_env(ISSUER_SCHEDULER)


@lru_cache(maxsize=1)
def _verifier() -> ContextVerifier:
    return ContextVerifier.from_env()


def scheduler_signer() -> ContextSigner | None:
    """This process's scheduler signer; only the manager process has one."""

    return _scheduler_signer()


def context_verifier() -> ContextVerifier:
    """This process's task-context verifier (public keys from ``ACCESS_CONTEXT_VERIFY_KEYS``)."""

    return _verifier()


@dataclass(frozen=True)
class VerifiedMessageContext:
    """The result of verifying a message's own signed context."""

    context: TaskContextV1 | None
    error: str | None = None


def verified_message_context(
    meta: Any,
    *,
    team_id: str,
    event: str,
) -> VerifiedMessageContext:
    """Verify the message's own signed context with this process's keys (``context_verifier``).

    Every verification failure is logged under ``event`` so a forged or expired
    signature is never silently treated as a missing context.
    """

    signed = getattr(getattr(meta, "gateway_context", None), "task_context", None)
    if signed is None:
        return VerifiedMessageContext(context=None)
    try:
        return VerifiedMessageContext(context=context_verifier().verify(signed, team_id=team_id or None))
    except (IdentityRejected, ValueError) as exc:
        logger.info("A message's signed context was not accepted. event=%s error=%s", event, exc)
        return VerifiedMessageContext(context=None, error=str(exc))


def scheduler_contexts_verified() -> bool:
    """Whether this process trusts a scheduler key, so its scheduled runs need a scheduler-signed context."""

    return any(issuer == ISSUER_SCHEDULER for issuer, _key in _verifier().keys.values())


@lru_cache(maxsize=4)
def _access_store(storage: StorageSettings) -> AccessRepository:
    return AccessRepository(storage)


def people_directory(agent: Any) -> PeopleDirectory:
    """The gateway's copy of the team's people, from the manager's side."""

    storage = getattr(getattr(agent, "task_manager", None), "storage_settings", None)
    if storage is None:
        raise RuntimeError("The agent has no task storage, so it cannot read the team's people.")
    return PeopleDirectory(_access_store(storage), str(getattr(agent, "team_id", "") or ""))


def _run_person(meta: Any) -> str | None:
    gateway_context = getattr(meta, "gateway_context", None)
    return str(getattr(gateway_context, "canonical_user_id", "") or "").strip() or None


def gateway_vouches(gateway_context: Any, person_id: str) -> bool:
    """Whether the context saved with the schedule was signed by the gateway for this same person."""

    signed = getattr(gateway_context, "task_context", None)
    if signed is None:
        return False
    try:
        context = _verifier().verify(signed, check_expiry=False)
    except IdentityRejected as exc:
        logger.warning("Ignoring an unverifiable embedded task context. event=task_context_rejected reason=%s", exc)
        return False
    return context.issuer == ISSUER_GATEWAY and context.person_id == person_id


def run_owner(agent: Any, meta: Any) -> PersonNow | None:
    """The run's person as the gateway last recorded them, or None when the run names no person.

    Reads the access store, so async callers run it in a thread
    (``asyncio.to_thread``; the task operation runner deep-copies its
    arguments and cannot take the agent).
    """

    person_id = _run_person(meta)
    return people_directory(agent).person(person_id) if person_id else None


def scheduled_owner_roles(gateway_context: Any, owner: PersonNow, *, schedule_id: str, system_managed: bool) -> tuple[str, ...]:
    """The owner's current roles when the owner is vouched for (module docstring), else none (logged)."""

    if not (system_managed or gateway_vouches(gateway_context, owner.person_id)):
        logger.warning(
            "A scheduled run's person is not vouched for by the gateway, so the run carries no roles and its "
            "access checks refuse most tools. event=scheduled_owner_not_vouched schedule_id=%s person_id=%s",
            schedule_id,
            owner.person_id,
        )
        return ()
    if not owner.active:
        logger.warning(
            "A scheduled run's person has no current roles, so its access checks refuse most tools. "
            "event=scheduled_owner_roles_unavailable schedule_id=%s person_id=%s standing=%s",
            schedule_id,
            owner.person_id,
            owner.describe(),
        )
        return ()
    return owner.roles


def inactive_owner(owner: PersonNow | None, *, schedule_id: str) -> bool:
    """Whether the run's person is disabled or removed; such a run must not start (logged).

    Disabling or removing a person deletes their schedules
    (``custom_agents.person_departure_runtime``); this check stops a run that
    fires before that happened. This applies with authorization on and off:
    it is about the person, not about access checks.
    """

    if owner is None or owner.standing not in (PersonStanding.DISABLED, PersonStanding.REMOVED):
        return False
    logger.info(
        "Skipped a scheduled run because its person is %s. event=scheduled_run_skipped_owner_inactive "
        "schedule_id=%s person_id=%s",
        owner.describe(),
        schedule_id,
        owner.person_id,
    )
    return True


def _signer_for(schedule_id: str) -> ContextSigner | None:
    """The scheduler's signer; without one the run is unsigned and every tool call is refused, so say so."""

    signer = _scheduler_signer()
    if signer is None:
        logger.warning(
            "No scheduler task-context signing key; scheduled work carries no signed task context. "
            "event=task_context_signer_missing schedule_id=%s",
            schedule_id,
        )
    return signer


def issue_scheduled_context(
    signer: ContextSigner,
    gateway_context: Any,
    *,
    team_id: str,
    schedule_id: str,
    conversation_id: str | None,
    owner: PersonNow | None,
    system_managed: bool,
    root_task_id: str | None = None,
) -> SignedTaskContextV1:
    """A scheduler-signed context for one run of a schedule, for its owner (module docstring).

    ``gateway_context`` is the one saved with the schedule (it may vouch for
    the owner) and ``owner`` is ``run_owner`` for that schedule. Used both
    where the run is signed in this process (``sign_scheduled_context``) and
    where the manager signs for a worker process
    (``custom_agents.scheduled_run_contexts``).
    """

    roles = (
        scheduled_owner_roles(gateway_context, owner, schedule_id=schedule_id, system_managed=system_managed)
        if owner is not None
        else ()
    )
    return signer.issue(
        team_id=team_id,
        person_id=owner.person_id if owner is not None else None,
        person_roles=roles,
        root_task_id=root_task_id,
        conversation_id=conversation_id,
        schedule_id=schedule_id,
    )


def sign_scheduled_context(
    meta: Any,
    *,
    team_id: str,
    schedule_id: str,
    owner: PersonNow | None,
    system_managed: bool,
    root_task_id: str | None = None,
) -> None:
    """Replace ``meta.gateway_context.task_context`` with a scheduler-signed one for the owner (module docstring).

    ``owner`` is ``run_owner`` for the same ``meta``. Signs in this process;
    a worker process without the key asks the manager instead
    (``custom_agents.scheduled_run_contexts.sign_scheduled_run``).
    """

    gateway_context = getattr(meta, "gateway_context", None)
    if gateway_context is None:
        return
    signer = _signer_for(schedule_id)
    # A run carries a signed context or a permit-backed run identity, never both.
    gateway_context.schedule_run = None
    gateway_context.task_context = (
        issue_scheduled_context(
            signer,
            gateway_context,
            team_id=team_id,
            schedule_id=schedule_id,
            conversation_id=getattr(meta, "conversation_id", None),
            owner=owner,
            system_managed=system_managed,
            root_task_id=root_task_id,
        )
        if signer is not None
        else None
    )


def sign_system_context(
    meta: Any,
    *,
    team_id: str,
    schedule_id: str,
    root_task_id: str | None = None,
) -> None:
    """Sign a run of a runtime-owned maintenance schedule as system work (no person).

    Used only where trusted code hands a maintenance run to a built-in system
    agent (InternalImprovementAgent's maintenance, access plan 7c); every other
    scheduled run works for its schedule's owner (``sign_scheduled_context``).
    With no person, the access hook lets only system agents act, on their
    duties, and the context names the schedule, so the run may record that
    schedule's run and nothing of anyone's schedules
    (``access_control.ownership.system_work_schedule_access``). The person
    and session fields are cleared too (``PERSON_GATEWAY_FIELDS``), so no part
    of the run names or reaches a person it does not work for (the broker
    refuses a request whose person differs from its signed context).
    """

    gateway_context = getattr(meta, "gateway_context", None)
    if gateway_context is None:
        return
    for name in PERSON_GATEWAY_FIELDS:
        setattr(gateway_context, name, None)
    signer = _signer_for(schedule_id)
    # A run carries a signed context or a permit-backed run identity, never both.
    gateway_context.schedule_run = None
    gateway_context.task_context = (
        signer.issue(
            team_id=team_id,
            person_id=None,
            root_task_id=root_task_id,
            conversation_id=getattr(meta, "conversation_id", None),
            schedule_id=schedule_id,
        )
        if signer is not None
        else None
    )


def _refuse_escalation(reason: str, schedule_id: str | None, task_id: str) -> None:
    logger.warning(
        "An escalation from work for no person was not signed for a person; the team lead's task "
        "stays work for no person and its tool calls are refused. event=system_escalation_refused "
        "reason=%s schedule_id=%s task_id=%s",
        reason,
        schedule_id,
        task_id,
    )


def _lookup_system_schedule_owner(agent: Any, schedule_id: str | None) -> tuple[Any, str] | str:
    """Return ``(schedule, owner)`` for a system-managed schedule with an owner, else a refusal reason.

    Reads through ``read_scheduled_message`` so storage errors propagate to
    transport redelivery rather than turning a transient failure into
    ``schedule_not_found``.
    """

    from custom_agents.schedule_management import is_system_managed_schedule
    from custom_agents.schedule_store import owner_canonical_user_id_for_schedule

    store = getattr(agent, "_schedule_store", None)
    if store is None or not schedule_id:
        schedule = None
    else:
        schedule = store.read_scheduled_message(schedule_id)
    # The owner comes from the authoritative schedule row (applied on load).
    owner = owner_canonical_user_id_for_schedule(schedule) if schedule is not None else None
    if schedule is None:
        return "schedule_not_found"
    if not is_system_managed_schedule(schedule):
        return "schedule_not_system_managed"
    if not owner:
        return "schedule_owner_missing"
    return schedule, owner


def _system_schedule_owner(agent: Any, schedule_id: str | None, *, task_id: str) -> tuple[Any, str] | None:
    """The system-managed schedule the verified context names and its stored owner, or None (logged)."""

    found = _lookup_system_schedule_owner(agent, schedule_id)
    if isinstance(found, str):
        _refuse_escalation(found, schedule_id, task_id)
        return None
    return found


def validate_system_escalation_source(
    agent: Any,
    context: TaskContextV1,
    *,
    from_permit: bool,
    task_id: str,
    parent_task_id: str | None,
) -> tuple[Any, str] | str:
    """Validate an already-verified system-work context before ``sign_system_escalation`` re-signs it.

    Maintenance runs are always signed by the manager with a task-bound
    ``SignedTaskContextV1`` (``root_task_id == occurrence_id``), never a
    permit-only ``ScheduleRunIdentityV1``. Refusing permits and unbound or
    mismatched ``root_task_id`` values ensures a stolen 30-day maintenance
    permit or replayed system context cannot mint administrator tasks for
    unknown parents. Returns ``(schedule, owner)`` on success or a refusal
    reason string.
    """

    if from_permit:
        return "permit_not_allowed"
    if context.issuer != ISSUER_SCHEDULER:
        return "sender_not_scheduler"
    if context.person_id is not None:
        return "system_work_required"
    if not (context.schedule_id and context.schedule_id.strip()):
        return "schedule_id_required"
    if not (parent_task_id and parent_task_id.strip()):
        return "system_escalation_requires_parent"
    if not (context.root_task_id and context.root_task_id.strip()):
        return CONTEXT_NAMES_NO_TASK
    if context.root_task_id != parent_task_id:
        return "another_task"
    return _lookup_system_schedule_owner(agent, context.schedule_id)


def sign_system_escalation(
    agent: Any,
    meta: Any,
    *,
    task_id: str,
    parent_task_id: str | None = None,
    verified_identity: Any | None = None,
) -> Any:
    """Who the team lead's task for an escalation from system work works for.

    A maintenance run is system work for no person (``sign_system_context``),
    and a team lead working for no person may call no tool, so its findings
    would reach nobody. When such a run escalates to the team lead
    (``manager_escalation``), the lead's task works instead for the owner
    stored on the system-managed schedule that the verified context names:
    the first user, an administrator. The scheduler signs it for that owner,
    with their current roles as for any scheduled run of a system-managed
    schedule (``scheduled_owner_roles``). Nothing the escalation itself says about a
    person is used. Runs only in the manager, which holds the scheduler key.

    Permit-only escalations (``ScheduleRunIdentityV1``), parentless escalations,
    and contexts whose ``root_task_id`` does not match ``parent_task_id`` are
    refused before copying or re-signing anything.

    Returns a re-signed copy of ``meta``, or ``meta`` unchanged when this does
    not apply or is refused (logged): the incoming context is a permit, lacks
    a matching ``root_task_id``, or the schedule is missing, not
    system-managed, has no owner, or there is no signing key.
    """

    from custom_agents.access_runtime import resolve_meta_identity_strict

    gateway_context = getattr(meta, "gateway_context", None)
    if not getattr(agent, "is_team_lead", False) or getattr(meta, "manager_escalation", None) is None:
        return meta
    if gateway_context is None:
        return meta
    resolved = verified_identity
    if resolved is None:
        try:
            resolved = resolve_meta_identity_strict(agent, meta)
        except RuntimeError as exc:
            logger.warning(
                "Could not check whom a message's task works for. event=task_identity_unchecked reason=%s", exc
            )
            return meta
        except (IdentityRejected, ValueError):
            return meta
    if resolved is None:
        return meta
    context = resolved.context
    if context.person_id is not None:
        return meta
    validated = validate_system_escalation_source(
        agent,
        context,
        from_permit=resolved.from_permit,
        task_id=task_id,
        parent_task_id=parent_task_id,
    )
    if isinstance(validated, str):
        _refuse_escalation(validated, context.schedule_id, task_id)
        return meta
    schedule, owner = validated
    signer = _signer_for(schedule.schedule_id)
    if signer is None:
        return meta
    stored_context = getattr(schedule.payload_meta, "gateway_context", None)
    roles = scheduled_owner_roles(
        stored_context, people_directory(agent).person(owner), schedule_id=schedule.schedule_id, system_managed=True
    )
    signed = meta.model_copy(deep=True)
    # Where to reach the owner (their chat session) comes from the schedule the
    # gateway keeps refreshed (custom_agents.schedule_context_refresh), never
    # from the escalation.
    for name in PERSON_GATEWAY_FIELDS:
        setattr(signed.gateway_context, name, getattr(stored_context, name, None))
    signed.gateway_context.canonical_user_id = owner
    signed.gateway_context.schedule_run = None
    signed.gateway_context.task_context = signer.issue(
        team_id=context.team_id,
        person_id=owner,
        person_roles=roles,
        root_task_id=task_id,
        conversation_id=getattr(meta, "conversation_id", None),
        schedule_id=schedule.schedule_id,
    )
    logger.info(
        "An escalation from work for no person now works for the maintenance schedule's owner. "
        "event=system_escalation_signed_for_owner schedule_id=%s owner=%s task_id=%s source_task_id=%s roles=%s",
        schedule.schedule_id,
        owner,
        task_id,
        getattr(meta.manager_escalation, "source_task_id", None),
        ",".join(roles),
    )
    return signed


def sign_for_maintenance_owner(
    agent: Any, meta: Any, *, task_id: str, maintenance_schedule_id: str
) -> Any:
    """Make a team lead task the runtime opened for the team work for an administrator.

    Worker pool reviews (``custom_agents.worker_pool_reviews``) concern the whole
    team, not one person, but the team lead working for no person may call no
    tool and reach nobody. Like an escalation from maintenance work
    (``sign_system_escalation``), such a task works for the owner stored on the
    team's system-managed maintenance schedule (the first user, an
    administrator), signed by the scheduler with their current roles; the chat
    route comes from that schedule. Returns a signed copy, or ``meta`` unchanged
    (logged) when there is no such schedule, owner or signing key.

    The caller passes the schedule id
    (``internal_improvement_runtime.internal_improvement_schedule_id``):
    that module imports this one.
    """

    from custom_messages.contracts.routing_v1 import GatewayContext

    if not getattr(agent, "is_team_lead", False):
        return meta
    schedule_id = maintenance_schedule_id
    found = _system_schedule_owner(agent, schedule_id, task_id=task_id)
    signer = _signer_for(schedule_id) if found is not None else None
    if found is None or signer is None:
        return meta
    schedule, owner = found
    stored_context = getattr(schedule.payload_meta, "gateway_context", None)
    roles = scheduled_owner_roles(
        stored_context, people_directory(agent).person(owner), schedule_id=schedule_id, system_managed=True
    )
    signed = meta.model_copy(deep=True)
    if signed.gateway_context is None:
        signed.gateway_context = GatewayContext()
    for name in PERSON_GATEWAY_FIELDS:
        setattr(signed.gateway_context, name, getattr(stored_context, name, None))
    signed.gateway_context.canonical_user_id = owner
    signed.gateway_context.schedule_run = None
    signed.gateway_context.task_context = signer.issue(
        team_id=str(agent.team_id),
        person_id=owner,
        person_roles=roles,
        root_task_id=task_id,
        conversation_id=getattr(meta, "conversation_id", None),
        schedule_id=schedule_id,
    )
    logger.info(
        "A runtime task for the team now works for the maintenance schedule's owner. "
        "event=team_task_signed_for_maintenance_owner schedule_id=%s owner=%s task_id=%s roles=%s",
        schedule_id,
        owner,
        task_id,
        ",".join(roles),
    )
    return signed


def parent_context_matches(incoming: TaskContextV1, parent: TaskContextV1) -> bool:
    """Whether an incoming verified context matches an admitted parent task's context."""

    return (
        incoming.issuer == parent.issuer
        and incoming.person_id == parent.person_id
        and incoming.root_task_id == parent.root_task_id
        and incoming.context_id == parent.context_id
        and (incoming.issuer != ISSUER_SCHEDULER or incoming.schedule_id == parent.schedule_id)
    )


def extract_parent_admitted_context(
    agent: Any,
    parent_gateway_context: Any,
    *,
    parent_owner_person_id: str | None,
) -> TaskContextV1 | None:
    """Read the admitted ``TaskContextV1`` stored on a TeamLead parent record (ignoring expiry)."""

    if parent_gateway_context is None:
        return None
    if isinstance(parent_gateway_context, dict):
        try:
            parent_gateway_context = GatewayContext.model_validate(parent_gateway_context)
        except Exception:  # noqa: BLE001 - corrupted stored dict cannot vouch for a parent
            return None
    team_id = str(getattr(agent, "team_id", "") or "")
    signed = getattr(parent_gateway_context, "task_context", None)
    if signed is not None:
        try:
            return context_verifier().verify(signed, team_id=team_id or None, check_expiry=False)
        except (IdentityRejected, ValueError):
            return None
    schedule_run = getattr(parent_gateway_context, "schedule_run", None)
    if schedule_run is not None:
        try:
            permit = context_verifier().verify_permit(
                schedule_run.permit, team_id=team_id, check_expiry=False
            )
        except (IdentityRejected, ValueError):
            return None
        return TaskContextV1(
            context_id=schedule_run.context_id,
            issuer=ISSUER_SCHEDULER,
            team_id=permit.team_id,
            person_id=parent_owner_person_id,
            root_task_id=None,
            conversation_id=schedule_run.conversation_id,
            schedule_id=permit.schedule_id,
            issued_at_utc=permit.issued_at_utc,
            expires_at_utc=permit.expires_at_utc,
        )
    return None


async def lookup_team_lead_parent_context(
    agent: Any, parent_task_id: str
) -> tuple[bool, TaskContextV1 | None]:
    """Look up a parent task held in TeamLead's task manager or conversation store."""

    parent_info = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, parent_task_id
    )
    if parent_info is not None:
        parent_ctx = await asyncio.to_thread(
            extract_parent_admitted_context,
            agent,
            getattr(parent_info.meta, "gateway_context", None),
            parent_owner_person_id=getattr(parent_info, "owner_person_id", None),
        )
        return True, parent_ctx
    conversation_store = getattr(agent, "_conversation_store", None)
    if conversation_store is not None:
        turn = await agent.task_manager.operations_runtime.run(
            conversation_store.get_turn_by_task_id, parent_task_id
        )
        if turn is not None:
            parent_ctx = await asyncio.to_thread(
                extract_parent_admitted_context,
                agent,
                turn.get("gateway_context"),
                parent_owner_person_id=turn.get("owner_canonical_user_id"),
            )
            return True, parent_ctx
    return False, None


def _heartbeat_store(agent: Any) -> Any | None:
    store = getattr(agent, "_heartbeat_store", None)
    if store is not None:
        return store
    task_manager = getattr(agent, "task_manager", None)
    storage_settings = getattr(task_manager, "storage_settings", None)
    db_path = getattr(task_manager, "_db_path", None)
    if storage_settings is None and not db_path:
        return None
    from custom_agents.heartbeat_store import HeartbeatStore

    return HeartbeatStore(
        db_path=db_path,
        logger_=logger,
        storage_settings=storage_settings,
    )


async def _heartbeat_item(agent: Any, item_id: str | None) -> Any | None:
    if not item_id:
        return None
    store = _heartbeat_store(agent)
    if store is None:
        return None
    return await agent.task_manager.operations_runtime.run(store.get_item, item_id)


async def _heartbeat_item_exists(agent: Any, item_id: str | None) -> bool:
    return await _heartbeat_item(agent, item_id) is not None


async def matches_own_top_level_scheduled_run(
    agent: Any,
    task_id: str,
    context: TaskContextV1,
    *,
    from_permit: bool,
    redispatch_notice: Any | None = None,
) -> tuple[bool, str | None]:
    """Whether this agent owns a top-level scheduler-signed run arriving via ``_handle_task_request``.

    Prevents replaying a worker's scheduled-run context (or schedule permit) as
    a new top-level task with forged text on TeamLead or another worker.

    - When ``worker_records`` holds an occurrence for ``task_id``: its owner
      must be ``agent.id`` (or ``redispatch_notice.prior_worker_agent_id`` for
      a redispatched worker run), and its schedule must match ``context.schedule_id``
      (or a recorded heartbeat item for non-permit runs).
    - Without a ``worker_records`` row:
      - TeamLead refuses (in-process worker-pool reviews use the explicit
        in-process parameter; TeamLead's own schedules use ``add_task``).
      - Workers admit only two documented NATS-dispatched paths that carry no
        ``worker_records`` row: (1) a heartbeat item targeting this worker's
        ``named_agent_type`` verified in ``HeartbeatStore``, or (2) an
        ownerless (``person_id=None``) non-permit maintenance run dispatched to
        ``InternalImprovementAgent``.
    """

    is_team_lead = bool(getattr(agent, "is_team_lead", False))
    records = getattr(getattr(agent, "_schedule_store", None), "worker_records", None)
    occurrence = (
        await agent.task_manager.operations_runtime.run(
            records.for_task, task_id, agent.team_id
        )
        if records is not None
        else None
    )
    if occurrence is not None:
        prior_worker = (
            getattr(redispatch_notice, "prior_worker_agent_id", None)
            if not is_team_lead and redispatch_notice is not None
            else None
        )
        allowed_owners = {agent.id}
        if prior_worker:
            allowed_owners.add(prior_worker)
        if occurrence.agent_id not in allowed_owners:
            return False, "scheduled_run_other_agent"
        if (
            prior_worker
            and occurrence.agent_id == prior_worker
            and occurrence.named_agent_type
            and getattr(agent, "named_agent_type", None)
            and occurrence.named_agent_type != agent.named_agent_type
        ):
            return False, "scheduled_run_other_agent"
        if context.schedule_id and occurrence.schedule_id == context.schedule_id:
            return True, None
        if not from_permit and await _heartbeat_item_exists(agent, context.schedule_id):
            return True, None
        return False, "scheduled_run_schedule_mismatch"

    if is_team_lead:
        return False, "unknown_scheduled_run"

    if not from_permit:
        if (
            context.person_id is None
            and getattr(agent, "named_agent_type", None) == INTERNAL_IMPROVEMENT_AGENT_TYPE
        ):
            return True, None
        item = await _heartbeat_item(agent, context.schedule_id)
        if item is not None and item.target_agent_type == getattr(agent, "named_agent_type", None):
            return True, None
    return False, "unknown_scheduled_run"


async def matches_worker_scheduled_parent(
    agent: Any,
    parent_task_id: str,
    context: TaskContextV1,
    *,
    from_permit: bool,
    allow_heartbeat: bool = True,
) -> bool:
    """Whether a scheduler-issued parented task matches a worker-claimed scheduled run or heartbeat."""

    records = getattr(getattr(agent, "_schedule_store", None), "worker_records", None)
    if records is not None:
        occurrence = await agent.task_manager.operations_runtime.run(
            records.for_task, parent_task_id, agent.team_id
        )
        if occurrence is not None:
            if from_permit:
                return bool(
                    context.schedule_id
                    and context.schedule_id == occurrence.schedule_id
                    and (context.root_task_id is None or context.root_task_id == parent_task_id)
                )
            if context.root_task_id != parent_task_id:
                return False
            if context.schedule_id == occurrence.schedule_id:
                return True
            return allow_heartbeat and await _heartbeat_item_exists(agent, context.schedule_id)
    if (
        allow_heartbeat
        and not from_permit
        and context.root_task_id == parent_task_id
        and context.schedule_id
    ):
        return await _heartbeat_item_exists(agent, context.schedule_id)
    return False


__all__ = [
    "VerifiedMessageContext",
    "context_verifier",
    "extract_parent_admitted_context",
    "gateway_vouches",
    "inactive_owner",
    "issue_scheduled_context",
    "lookup_team_lead_parent_context",
    "matches_own_top_level_scheduled_run",
    "matches_worker_scheduled_parent",
    "parent_context_matches",
    "people_directory",
    "run_owner",
    "scheduler_contexts_verified",
    "scheduler_signer",
    "sign_for_maintenance_owner",
    "sign_scheduled_context",
    "sign_system_context",
    "sign_system_escalation",
    "validate_system_escalation_source",
    "verified_message_context",
]

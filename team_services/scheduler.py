"""The scheduler role inside team services: ``run_context.sign`` on ``svc.scheduler`` and schedule permit upkeep.

Decision 58 forbids any model-running process (the team lead or workers) from holding a
signing key. The ``team-services`` process holds the ``scheduler`` role in its host
certificate and serves two duties:

1. **Standing schedule permits (``renew_permits`` / ``issue_permit_for_schedule``):**
   Maintains one scheduler-signed protocol 1 permit token (``run_permit_json``) per active
   vouched or system-work schedule (lifetime capped at ``AUTHORITY_TOKEN_MAX_SECONDS``,
   renewed when less than ``RENEW_WITHIN`` remains or when the owner changes). System-work
   schedules that also name a vouched administrator owner (such as ``internal_improvement``)
   also receive ``owner_permit_json`` so the team lead can open maintenance escalations and
   worker pool reviews for that owner without holding a signing key.
2. **Per-run signing (``run_context.sign`` on ``svc.scheduler``):**
   Whenever a claiming agent (lead or worker) has no usable stored permit — a new schedule
   before permit upkeep, a heartbeat item targeting ``heartbeat_item_id``, an expired or
   mismatched permit — it asks ``svc.scheduler`` with its live ``claim_token``. The
   scheduler checks the claim against ``verified.frame.issuer.agent`` (cryptographically
   proven by the agent's session, refusing others as ``claim_not_held``), verifies the
   schedule is not stopped, checks heartbeat targets, verifies the owner is active and
   vouched (or marks ``system_work: true`` for system-work schedules), checks or binds
   ``root_task_id`` against ``custom_agents.schedule_occurrences.expected_scheduled_run_task_id``
   for ``claim_purpose == "claim"`` (refusing mismatched run ids as ``claim_not_held`` so a
   claim holder cannot mint a run token for an arbitrary task id), and returns a fresh
   scheduler-signed protocol 1 root-task ``AuthorityToken``.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Event
from typing import Any, Awaitable, Callable, Optional
from uuid import uuid4

from access_control.authority_verifier import AuthorityTokenVerifier
from ua_kernel.person_roles import is_administrator
from access_control.people_directory import PeopleDirectory, PersonNow
from custom_agents.heartbeat_store import HeartbeatStore
from access_control.schedule_ownership import is_heartbeat_launcher
from storage.schedule_permits import (
    effective_system_schedule_kind,
    is_system_managed_schedule,
)
from storage.schedule_ids import expected_scheduled_run_task_id
from custom_agents.schedule_store import (
    ScheduleStore,
    claimed_occurrence_changed,
    schedule_stopped_reason,
)
from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
from custom_agents.task_context_runtime import inactive_owner
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.enums import SystemScheduleKind
from custom_messages.system_schedules import is_system_work_kind
from custom_messages.wire.authority_bindings import (
    AuthorityTokenRecord,
    SCHEDULER_ISSUER_ROLE,
    SCHEDULE_RUN_CONTEXT_PREFIX,
    UNVOUCHED_RUN_CONTEXT_PREFIX,
    is_schedule_permit_binding,
)
from custom_messages.wire.frame import VerifiedFrame
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.authority_tokens import root_task_token, schedule_permit_token
from custom_transport.protocol1.identity import HostIdentity
from storage.team_custody_fsm import STATE_HANDED_BACK
from storage.team_custody_repository import TeamCustodyRepository
from storage.protocol1_durable_types import OperationFamily

SCHEDULER_ADDRESS = "svc.scheduler"
SCHEDULER_KINDS = ("run_context.sign",)

# Protocol 1 authority tokens last at most 7 days (AUTHORITY_TOKEN_MAX_SECONDS);
# renew standing permits when fewer than 2 days remain.
RENEW_WITHIN = timedelta(days=2)
RECHECK_REFUSED_AFTER = timedelta(hours=1)
PASS_LIMIT = 200

REFUSED_NOT_FOUND = "schedule_not_found"
REFUSED_NO_OWNER = "no_owner"
REFUSED_OWNER_NOT_ACTIVE = "owner_not_active"
REFUSED_NOT_VOUCHED = "owner_not_vouched"
REFUSED_NO_PERSON_REF = "owner_person_ref_missing"


@dataclass
class PermitPassResult:
    """What one permit upkeep pass did, by schedule id."""

    issued: list[str] = field(default_factory=list)
    renewed: list[str] = field(default_factory=list)
    refused: dict[str, str] = field(default_factory=dict)


_MEMORY_REVIEW_KINDS = frozenset({
    SystemScheduleKind.MEMORY_REVIEW_COREMEM,
    SystemScheduleKind.MEMORY_REVIEW_USERMEM,
    SystemScheduleKind.MEMORY_REVIEW_STALE_CONVERSATIONS,
})


def _is_system_work(schedule: ScheduledMessage) -> bool:
    return is_system_work_kind(effective_system_schedule_kind(schedule))


def _has_scheduler_role(identity: Optional[HostIdentity]) -> bool:
    return identity is not None and SCHEDULER_ISSUER_ROLE in identity.certificate.roles


def _person_ref_of(people: PeopleDirectory, person_id: str) -> Optional[str]:
    record = people.store.team_person(people.team_id, person_id)
    if record is None:
        return None
    ref = str(getattr(record, "person_ref", "") or "").strip()
    return ref or None


def is_schedule_vouched(
    schedule_id: str,
    schedule: ScheduledMessage,
    *,
    store: ScheduleStore,
) -> bool:
    """Whether ``schedule`` is vouched for by the ``owner_vouched`` column or is system-managed (F4).

    The ``owner_vouched`` column is the sole vouching source for user schedules (written by
    ``schedules.install``, upgrade conversion, and team-transfer import). Embedded saved
    tokens are never used as a fallback and never mutate ``owner_vouched``.
    """

    if store.is_owner_vouched(schedule_id):
        return True
    return bool(is_system_managed_schedule(schedule))


class SchedulerOperations:
    """Answers ``run_context.sign`` on ``svc.scheduler`` and maintains schedule permits."""

    def __init__(
        self,
        store: ScheduleStore,
        people: PeopleDirectory,
        team_id: str,
        *,
        identity_fn: Callable[[], Optional[HostIdentity]],
        verifier_fn: Callable[[], Optional[AuthorityTokenVerifier]],
        heartbeat_store_fn: Callable[[], HeartbeatStore],
        clock: Callable[[], datetime],
        logger: logging.Logger,
        custody_repository: Optional[TeamCustodyRepository] = None,
    ) -> None:
        self._store = store
        self._people = people
        self._team_id = team_id
        self._identity_fn = identity_fn
        self._verifier_fn = verifier_fn
        self._heartbeat_store_fn = heartbeat_store_fn
        self._clock = clock
        self._logger = logger
        self._custody_repository = custody_repository
        self._fixed_message_runner: Optional["FixedMessageScheduleRunner"] = None
        self._on_run_signed: Optional[Callable[[str, str, datetime], Awaitable[Any]]] = None

    def set_on_run_signed(
        self, callback: Optional[Callable[[str, str, datetime], Awaitable[Any]]]
    ) -> None:
        """Attach an async hook called after a claim-bound ``run_context.sign`` succeeds."""

        self._on_run_signed = callback

    def set_fixed_message_runner(self, runner: Optional["FixedMessageScheduleRunner"]) -> None:
        """Attach the dedicated 0-turn fixed-message runner loop (A5, C07, C34)."""

        self._fixed_message_runner = runner

    def family(self) -> OperationFamily:
        return OperationFamily(
            handlers={"run_context.sign": self.handle},
            side_by_side=frozenset(SCHEDULER_KINDS),
            upkeep=self.maintain_permits,
            prepare=self.maintain_permits,
            run=self._run_fixed_messages,
            address=SCHEDULER_ADDRESS,
        )

    async def _run_fixed_messages(self, stop: asyncio.Event) -> None:
        """Dedicated background loop for 0-turn ``fixed_message`` reminders (C34)."""

        if self._fixed_message_runner is None:
            await stop.wait()
            return
        await self._fixed_message_runner.run(stop)

    async def maintain_permits(self) -> None:
        """Issue or renew standing schedule permits (isolated from fixed_message reminders, C34)."""

        await asyncio.to_thread(self.renew_permits)

    async def handle(self, verified: VerifiedFrame) -> dict[str, Any]:
        cancelled = Event()
        running = asyncio.create_task(asyncio.to_thread(self.answer, verified))
        cancellation = None
        while not running.done():
            try:
                await asyncio.shield(running)
            except asyncio.CancelledError as error:
                cancelled.set()
                cancellation = error
        try:
            reply = running.result()
        finally:
            if cancellation is not None:
                raise cancellation
        if (
            self._on_run_signed is not None
            and isinstance(reply, dict)
            and reply.get("outcome") == "ok"
        ):
            from custom_messages.wire.frame import wire_optional
            from custom_messages.wire.models import RunContextSignBody

            typed_body = verified.body
            raw_purpose = wire_optional(typed_body.claim_purpose) if isinstance(typed_body, RunContextSignBody) else None
            claim_purpose = str(raw_purpose) if isinstance(raw_purpose, str) and raw_purpose else "claim"
            authority = reply.get("authority")
            bound_to = authority.get("bound_to") if isinstance(authority, dict) else None
            signed_task_id = str(bound_to.get("id") or "").strip() if isinstance(bound_to, dict) else ""
            asking_agent = str(verified.frame.issuer.agent or "").strip()
            if claim_purpose == "claim" and signed_task_id and asking_agent:
                try:
                    await self._on_run_signed(
                        signed_task_id,
                        asking_agent,
                        self._clock().astimezone(timezone.utc),
                    )
                except Exception:  # noqa: BLE001 - periodic team_view sync retries
                    self._logger.warning(
                        "Could not mirror signed scheduled run into UA1_TEAM_VIEW immediately; upkeep will retry. "
                        "event=scheduler_run_context_team_view_sync_failed team=%s task_id=%s agent_id=%s",
                        self._team_id,
                        signed_task_id,
                        asking_agent,
                        exc_info=True,
                    )
        return reply

    def answer(self, verified: VerifiedFrame) -> dict[str, Any]:
        """Answer one ``run_context.sign`` request frame (contract: run_context.sign.reply)."""

        from custom_messages.wire.frame import wire_optional
        from custom_messages.wire.models import RunContextSignBody

        body = verified.require_body(RunContextSignBody)
        request_id = body.request_id
        schedule_id = body.schedule_id
        raw_claim_token = wire_optional(body.claim_token)
        claim_token = str(raw_claim_token) if isinstance(raw_claim_token, str) and raw_claim_token else None
        raw_purpose = wire_optional(body.claim_purpose)
        claim_purpose = str(raw_purpose) if isinstance(raw_purpose, str) and raw_purpose else "claim"
        raw_root_task_id = wire_optional(body.root_task_id)
        requested_root_task_id = (
            str(raw_root_task_id) if isinstance(raw_root_task_id, str) and raw_root_task_id else None
        )
        scheduled_job_id = body.scheduled_job_id
        heartbeat_item_id = wire_optional(body.heartbeat_item_id)
        asking_agent = verified.frame.issuer.agent
        certificate = getattr(verified, "certificate", None)
        session = getattr(verified, "session", None)
        sender_roles = frozenset(certificate.roles) if certificate is not None else frozenset()
        session_role = (
            str(session.agent_role)
            if session is not None and isinstance(getattr(session, "agent_role", None), str)
            else None
        )
        now = self._clock().astimezone(timezone.utc)

        try:
            reply = self._sign_or_refuse(
                request_id=request_id,
                schedule_id=schedule_id,
                claim_token=claim_token,
                claim_purpose=claim_purpose,
                requested_root_task_id=requested_root_task_id,
                scheduled_job_id=scheduled_job_id,
                heartbeat_item_id=str(heartbeat_item_id) if heartbeat_item_id else None,
                asking_agent=str(asking_agent) if asking_agent else "",
                sender_roles=sender_roles,
                session_role=session_role,
                now=now,
            )
        except Exception:
            self._logger.exception(
                "Could not check a run_context.sign request. event=scheduler_run_context_check_failed "
                "schedule_id=%s agent_id=%s request_id=%s",
                schedule_id,
                asking_agent,
                request_id,
            )
            return {"outcome": "check_failed", "message": "The scheduler could not verify this run claim."}

        outcome = reply["outcome"]
        if outcome == "ok":
            self._logger.info(
                "Signed a scheduled run's authority token. event=scheduler_run_context_signed "
                "schedule_id=%s scheduled_job_id=%s agent_id=%s system_work=%s request_id=%s",
                schedule_id,
                scheduled_job_id,
                asking_agent,
                reply["system_work"],
                request_id,
            )
        else:
            self._logger.warning(
                "Refused to sign a scheduled run's authority token. event=scheduler_run_context_refused "
                "schedule_id=%s scheduled_job_id=%s agent_id=%s request_id=%s outcome=%s",
                schedule_id,
                scheduled_job_id,
                asking_agent,
                request_id,
                outcome,
            )
        return reply

    def _sign_or_refuse(
        self,
        *,
        request_id: str,
        schedule_id: str,
        claim_token: Optional[str],
        claim_purpose: str,
        requested_root_task_id: Optional[str],
        scheduled_job_id: str,
        heartbeat_item_id: Optional[str],
        asking_agent: str,
        sender_roles: frozenset[str],
        session_role: Optional[str],
        now: datetime,
    ) -> dict[str, Any]:
        identity = self._identity_fn()
        if not _has_scheduler_role(identity):
            return {"outcome": "signer_missing", "message": "The scheduler signing certificate is not ready."}
        assert identity is not None
        if not asking_agent:
            return {"outcome": "claim_not_held", "message": "Only an agent session may ask to sign a scheduled run."}
        # C14: never allow callers to mint AuthorityTokens with reserved schedule permit bindings.
        if requested_root_task_id is not None and (
            is_schedule_permit_binding(requested_root_task_id)
            or is_schedule_permit_binding(requested_root_task_id.strip())
        ):
            return {
                "outcome": "claim_not_held",
                "message": "root_task_id must not use a reserved schedule permit prefix.",
            }
        schedule = self._store.get_scheduled_message(schedule_id)
        if schedule is None:
            return {"outcome": "not_found", "message": f"Schedule {schedule_id} was not found."}

        if claim_purpose == "claim":
            if not claim_token or not self._store.holds_claim(
                schedule_id, claim_token=claim_token, claimer_agent_id=asking_agent, now=now
            ):
                return {"outcome": "claim_not_held", "message": "The schedule claim is not held by this agent."}
        elif claim_purpose in ("lead_memory_review", "lead_owner_escalation", "lead_handback_redispatch"):
            # C04 / C21: non-claim signing is restricted strictly to lead sessions on lead_host.
            if "lead_host" not in sender_roles or session_role != "lead":
                return {
                    "outcome": "claim_not_held",
                    "message": "Only a lead session on a lead host may request non-claim run context signing.",
                }
            if schedule_stopped_reason(schedule, now) is not None:
                return {"outcome": "schedule_stopped", "message": "The schedule is paused, turned off, or ended."}
            if claim_purpose == "lead_handback_redispatch":
                if not requested_root_task_id:
                    return {
                        "outcome": "claim_not_held",
                        "message": "lead_handback_redispatch signing requires root_task_id.",
                    }
                if self._custody_repository is None:
                    return {
                        "outcome": "claim_not_held",
                        "message": "Custody store is unavailable to verify handed-back scheduled run.",
                    }
                custody_row = self._custody_repository.get(self._team_id, requested_root_task_id)
                if (
                    custody_row is None
                    or custody_row.state != STATE_HANDED_BACK
                    or custody_row.schedule_id != schedule_id
                    or custody_row.root_task_id != requested_root_task_id
                    or not custody_row.prior_holder_agent_id
                ):
                    return {
                        "outcome": "claim_not_held",
                        "message": "No matching handed-back custody record exists for this scheduled run.",
                    }
                worker_records = getattr(self._store, "worker_records", None)
                occurrence = (
                    worker_records.for_task(requested_root_task_id, self._team_id)
                    if worker_records is not None
                    else None
                )
                if (
                    occurrence is None
                    or occurrence.schedule_id != schedule_id
                    or occurrence.finished_at_utc is not None
                    or not (
                        custody_row.prior_holder_agent_id == occurrence.agent_id
                        or custody_row.custody_token >= 2
                    )
                ):
                    return {
                        "outcome": "claim_not_held",
                        "message": "No matching unfinished schedule occurrence exists for this handed-back run.",
                    }
            else:
                kind = effective_system_schedule_kind(schedule)
                if claim_purpose == "lead_memory_review":
                    if not is_system_managed_schedule(schedule) or kind not in _MEMORY_REVIEW_KINDS:
                        return {
                            "outcome": "claim_not_held",
                            "message": "lead_memory_review signing requires an active memory-review system schedule.",
                        }
                else:
                    if not (is_system_managed_schedule(schedule) and _is_system_work(schedule)):
                        return {
                            "outcome": "claim_not_held",
                            "message": "lead_owner_escalation signing requires an active maintenance system schedule.",
                        }
        else:
            return {"outcome": "claim_not_held", "message": f"Unsupported claim_purpose {claim_purpose!r}."}

        if schedule_stopped_reason(schedule, now) is not None:
            return {"outcome": "schedule_stopped", "message": "The schedule is paused, turned off, or ended."}

        target_error = self._check_target(
            schedule=schedule,
            scheduled_job_id=scheduled_job_id,
            heartbeat_item_id=heartbeat_item_id,
        )
        if target_error is not None:
            return target_error

        if claim_purpose == "claim":
            expected_task_id = expected_scheduled_run_task_id(
                schedule,
                heartbeat_item_id=heartbeat_item_id,
            )
            if expected_task_id is not None:
                if requested_root_task_id is not None and requested_root_task_id != expected_task_id:
                    self._logger.warning(
                        "Refused run_context.sign because root_task_id does not match the claimed occurrence. "
                        "event=scheduler_run_context_task_mismatch team=%s schedule_id=%s "
                        "requested_root_task_id=%s expected_task_id=%s agent_id=%s",
                        self._team_id,
                        schedule_id,
                        requested_root_task_id,
                        expected_task_id,
                        asking_agent,
                    )
                    return {
                        "outcome": "claim_not_held",
                        "message": "root_task_id does not match the claimed schedule occurrence.",
                    }
                root_task_id = expected_task_id
            else:
                root_task_id = requested_root_task_id or f"run_{uuid4().hex}"
        else:
            root_task_id = requested_root_task_id or f"run_{uuid4().hex}"
        owner_id = owner_canonical_user_id_for_schedule(schedule)
        if claim_purpose == "lead_owner_escalation":
            # Maintenance escalations act for the schedule's active vouched administrator owner (C04, F3).
            if not owner_id:
                return {"outcome": "owner_inactive", "message": "The maintenance schedule has no owner."}
            owner: PersonNow = self._people.person(owner_id)
            if inactive_owner(owner, schedule_id=scheduled_job_id) or not owner.active:
                return {"outcome": "owner_inactive", "message": "The schedule's owner is not active."}
            if not is_administrator(owner.roles):
                return {
                    "outcome": "owner_inactive",
                    "message": "The maintenance schedule's owner is not an active administrator.",
                }
            person_ref = _person_ref_of(self._people, owner_id)
            if person_ref is None:
                return {"outcome": "owner_inactive", "message": "The schedule's owner has no person reference."}
            if not is_schedule_vouched(schedule_id, schedule, store=self._store):
                return {"outcome": "claim_not_held", "message": "The maintenance schedule owner is not vouched."}
            if (
                requested_root_task_id is not None
                and self._custody_repository is not None
                and self._custody_repository.has_conflicting_root_task(
                    self._team_id,
                    requested_root_task_id,
                    person_ref=person_ref,
                    schedule_id=scheduled_job_id,
                )
            ):
                return {
                    "outcome": "claim_not_held",
                    "message": "root_task_id already belongs to another person or schedule.",
                }
            token = root_task_token(
                identity,
                team=self._team_id,
                root_task_id=root_task_id,
                request_id=f"{SCHEDULE_RUN_CONTEXT_PREFIX}{uuid4().hex}",
                person_ref=person_ref,
                schedule_id=scheduled_job_id,
                issued=now,
            )
            return {"outcome": "ok", "system_work": False, "authority": token}

        if _is_system_work(schedule) or not owner_id:
            if (
                requested_root_task_id is not None
                and self._custody_repository is not None
                and self._custody_repository.has_conflicting_root_task(
                    self._team_id,
                    requested_root_task_id,
                    person_ref=None,
                    schedule_id=scheduled_job_id,
                )
            ):
                return {
                    "outcome": "claim_not_held",
                    "message": "root_task_id already belongs to another person or schedule.",
                }
            token = root_task_token(
                identity,
                team=self._team_id,
                root_task_id=root_task_id,
                request_id=f"task_context_{uuid4().hex}",
                person_ref=None,
                schedule_id=scheduled_job_id,
                issued=now,
            )
            return {"outcome": "ok", "system_work": True, "authority": token}
        owner = self._people.person(owner_id)
        if inactive_owner(owner, schedule_id=scheduled_job_id) or not owner.active:
            return {"outcome": "owner_inactive", "message": "The schedule's owner is not active."}
        person_ref = _person_ref_of(self._people, owner_id)
        if person_ref is None:
            return {"outcome": "owner_inactive", "message": "The schedule's owner has no person reference."}
        if (
            requested_root_task_id is not None
            and self._custody_repository is not None
            and self._custody_repository.has_conflicting_root_task(
                self._team_id,
                requested_root_task_id,
                person_ref=person_ref,
                schedule_id=scheduled_job_id,
            )
        ):
            return {
                "outcome": "claim_not_held",
                "message": "root_task_id already belongs to another person or schedule.",
            }

        vouched = is_schedule_vouched(schedule_id, schedule, store=self._store)
        run_prefix = SCHEDULE_RUN_CONTEXT_PREFIX if vouched else UNVOUCHED_RUN_CONTEXT_PREFIX
        if not vouched:
            self._logger.info(
                "Signing an unvouched person's scheduled run with the no-roles marker. "
                "event=scheduler_run_context_signed_unvouched schedule_id=%s scheduled_job_id=%s "
                "agent_id=%s request_id=%s",
                schedule_id,
                scheduled_job_id,
                asking_agent,
                request_id,
            )
        token = root_task_token(
            identity,
            team=self._team_id,
            root_task_id=root_task_id,
            request_id=f"{run_prefix}{uuid4().hex}",
            person_ref=person_ref,
            schedule_id=scheduled_job_id,
            issued=now,
        )
        return {"outcome": "ok", "system_work": False, "authority": token}

    def _check_target(
        self,
        *,
        schedule: ScheduledMessage,
        scheduled_job_id: str,
        heartbeat_item_id: Optional[str],
    ) -> Optional[dict[str, Any]]:
        if heartbeat_item_id:
            if not is_heartbeat_launcher(schedule):
                return {"outcome": "heartbeat_item_not_found", "message": "Schedule is not a heartbeat launcher."}
            source_id = getattr(getattr(schedule.payload_meta, "gateway_context", None), "heartbeat_source_id", None)
            item = self._heartbeat_store_fn().get_item(heartbeat_item_id)
            if item is None or not item.enabled or item.source_id != source_id:
                return {"outcome": "heartbeat_item_not_found", "message": "Heartbeat item was not found or is disabled."}
            if scheduled_job_id != item.heartbeat_item_id:
                return {"outcome": "scheduled_job_mismatch", "message": "Scheduled job id does not match heartbeat item."}
            return None

        gateway_context = getattr(schedule.payload_meta, "gateway_context", None)
        expected_job_id = getattr(gateway_context, "scheduled_job_id", None) or schedule.schedule_id
        if scheduled_job_id != expected_job_id:
            return {"outcome": "scheduled_job_mismatch", "message": "Scheduled job id does not match schedule."}
        return None

    # -- standing schedule permits -----------------------------------------------------

    def renew_permits(self, *, now: Optional[datetime] = None, limit: int = PASS_LIMIT) -> PermitPassResult:
        """Issue or renew standing protocol 1 permits for due schedules."""

        identity = self._identity_fn()
        result = PermitPassResult()
        if not _has_scheduler_role(identity):
            return result
        assert identity is not None
        moment = (now or self._clock()).astimezone(timezone.utc)
        for schedule_id in self._store.rows_needing_run_permit(now=moment, limit=limit):
            try:
                self._check_one_permit(identity, schedule_id, result, moment)
            except Exception:
                self._logger.exception(
                    "Could not check a schedule's run permit; the next pass tries again. "
                    "event=schedule_permit_check_failed schedule_id=%s",
                    schedule_id,
                )
        return result

    def issue_permit_for_schedule(self, schedule_id: str, *, now: Optional[datetime] = None) -> bool:
        """Synchronously issue or refresh one schedule's permit (called by ``schedules.install``)."""

        identity = self._identity_fn()
        if not _has_scheduler_role(identity):
            return False
        assert identity is not None
        moment = (now or self._clock()).astimezone(timezone.utc)
        result = PermitPassResult()
        self._check_one_permit(identity, schedule_id, result, moment)
        return schedule_id in result.issued or schedule_id in result.renewed

    def _permit_person_ref(
        self,
        owner: Optional[str],
    ) -> tuple[Optional[str], Optional[str]]:
        """Return ``(person_ref, refusal_reason)`` for a person's schedule permit."""

        if not owner:
            return None, REFUSED_NO_OWNER
        if not self._people.person(owner).active:
            return None, REFUSED_OWNER_NOT_ACTIVE
        person_ref = _person_ref_of(self._people, owner)
        if person_ref is None:
            return None, REFUSED_NO_PERSON_REF
        return person_ref, None

    def _check_one_permit(
        self,
        identity: HostIdentity,
        schedule_id: str,
        result: PermitPassResult,
        now: datetime,
    ) -> None:
        schedule = self._store.get_scheduled_message(schedule_id)
        if schedule is None:
            result.refused[schedule_id] = REFUSED_NOT_FOUND
            return
        owner = owner_canonical_user_id_for_schedule(schedule)
        renewing = self._store.run_permit(schedule_id) is not None

        if _is_system_work(schedule):
            permit_dict = schedule_permit_token(
                identity,
                team=self._team_id,
                schedule_id=schedule_id,
                person_ref=None,
                owner_permit=False,
                issued=now,
            )
            permit = AuthorityTokenRecord.model_validate(permit_dict)
            owner_permit: Optional[AuthorityTokenRecord] = None
            if owner and is_schedule_vouched(schedule_id, schedule, store=self._store):
                owner_ref, owner_refusal = self._permit_person_ref(owner)
                if owner_refusal is None and owner_ref is not None:
                    owner_permit_dict = schedule_permit_token(
                        identity,
                        team=self._team_id,
                        schedule_id=schedule_id,
                        person_ref=owner_ref,
                        owner_permit=True,
                        issued=now,
                    )
                    owner_permit = AuthorityTokenRecord.model_validate(owner_permit_dict)
            expires_at = parse_timestamp(permit.expires_at)
            if not self._store.set_run_permit(
                schedule_id,
                permit=permit,
                owner_permit=owner_permit,
                checked_owner=owner,
                recheck_at=expires_at - RENEW_WITHIN,
            ):
                return
            (result.renewed if renewing else result.issued).append(schedule_id)
            self._logger.info(
                "Issued a system-work schedule's run permit. event=%s schedule_id=%s owner=%s "
                "has_owner_permit=%s token_id=%s expires_at=%s",
                "schedule_permit_renewed" if renewing else "schedule_permit_issued",
                schedule_id,
                owner,
                owner_permit is not None,
                permit.token_id,
                permit.expires_at,
            )
            return

        person_ref, refusal = self._permit_person_ref(owner)
        if refusal is not None or person_ref is None:
            reason = refusal or REFUSED_NO_PERSON_REF
            self._store.set_run_permit(
                schedule_id,
                permit=None,
                owner_permit=None,
                checked_owner=owner,
                recheck_at=now + RECHECK_REFUSED_AFTER,
                refusal_reason=reason,
            )
            result.refused[schedule_id] = reason
            self._logger.info(
                "The scheduler issued no run permit for a schedule. event=schedule_permit_refused "
                "schedule_id=%s owner=%s reason=%s",
                schedule_id,
                owner,
                reason,
            )
            return

        system_managed = is_system_managed_schedule(schedule)
        vouched_col = self._store.is_owner_vouched(schedule_id)
        vouched = vouched_col or system_managed
        # User-schedule permit writes are conditional on the checked owner_vouched state (F4)
        # so a concurrent unvouching replace can never receive a stale vouched permit.
        require_owner_vouched: Optional[bool] = None if system_managed else vouched_col

        permit_dict = schedule_permit_token(
            identity,
            team=self._team_id,
            schedule_id=schedule_id,
            person_ref=person_ref,
            owner_permit=False,
            unvouched=not vouched,
            issued=now,
        )
        permit = AuthorityTokenRecord.model_validate(permit_dict)
        expires_at = parse_timestamp(permit.expires_at)
        if not self._store.set_run_permit(
            schedule_id,
            permit=permit,
            owner_permit=None,
            checked_owner=owner,
            recheck_at=expires_at - RENEW_WITHIN,
            require_owner_vouched=require_owner_vouched,
        ):
            return
        (result.renewed if renewing else result.issued).append(schedule_id)
        self._logger.info(
            "Issued a schedule's run permit. event=%s schedule_id=%s person_id=%s vouched=%s "
            "token_id=%s expires_at=%s",
            "schedule_permit_renewed" if renewing else "schedule_permit_issued",
            schedule_id,
            owner,
            vouched,
            permit.token_id,
            permit.expires_at,
        )


FIXED_MESSAGE_POLL_INTERVAL_SECONDS = 2.0


class FixedMessageScheduleRunner:
    """Delivers due ``action_type='fixed_message'`` schedules directly from ``team_services`` (A5, C07, C34).

    Runs on its own short-interval loop (independent of 30-minute permit renewal),
    sends a signed durable ``person.notify`` (``reason={"source": "code", "code": "fixed_reminder"}``)
    to the schedule's ``delivery_ref`` without issuing a ``task.request``, starting any agent,
    or taking any model turn. Reuses the shared stopped/retimed/inactive-owner firing checks,
    isolates broken rows per row (C37), and pairs deterministic ``notice_id`` with gateway
    ``notice_id`` deduplication and ``update_after_fire`` outcome logging (C38).
    """

    def __init__(
        self,
        *,
        store: ScheduleStore,
        team_id: str,
        outbox_fn: Callable[[], Optional[Any]],
        installation_fn: Callable[[], Optional[str]],
        edges_fn: Callable[[], tuple[str, ...]],
        people: Optional[PeopleDirectory] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        poll_interval_seconds: float = FIXED_MESSAGE_POLL_INTERVAL_SECONDS,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self._store = store
        self._team_id = team_id
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._edges_fn = edges_fn
        self._people = people
        self._clock = clock
        self._poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self._wake_event: Optional[asyncio.Event] = None
        self._wake_loop: Optional[asyncio.AbstractEventLoop] = None
        self._logger = logger or logging.getLogger(__name__)

    def wake(self) -> None:
        """Wake the dedicated loop promptly when a fixed_message schedule is installed or resumed (C34)."""

        event = self._wake_event
        loop = self._wake_loop
        if event is None or loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(event.set)
        except RuntimeError:
            pass

    async def run(self, stop: asyncio.Event) -> None:
        """Poll due ``fixed_message`` schedules on a short interval until ``stop`` is set (C34)."""

        wake_event = asyncio.Event()
        self._wake_event = wake_event
        self._wake_loop = asyncio.get_running_loop()
        try:
            while not stop.is_set():
                wake_event.clear()
                try:
                    await self.run_due_pass()
                except Exception:
                    self._logger.exception(
                        "Fixed-message schedule pass failed; retrying on next interval. "
                        "event=team_fixed_message_pass_failed team=%s",
                        self._team_id,
                    )
                if stop.is_set():
                    break
                stop_wait = asyncio.create_task(stop.wait())
                wake_wait = asyncio.create_task(wake_event.wait())
                try:
                    await asyncio.wait(
                        {stop_wait, wake_wait},
                        timeout=self._poll_interval_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for task in (stop_wait, wake_wait):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(stop_wait, wake_wait, return_exceptions=True)
        finally:
            self._wake_event = None
            self._wake_loop = None

    async def run_due_pass(self, *, max_batch: int = 50) -> list[str]:
        """Claim, verify shared firing checks, emit ``person.notify(fixed_reminder)``, and advance."""

        from custom_messages.wire.frame import body_model
        from storage.ledger_facts import normalize_fact_id

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            return []
        edges = tuple(dict.fromkeys(str(e).strip() for e in self._edges_fn() if str(e).strip()))
        if not edges:
            return []
        claimer_id = f"team_services:{self._team_id}"
        delivered: list[str] = []
        skipped_ids: list[str] = []
        for _ in range(max(1, int(max_batch))):
            now = self._clock().astimezone(timezone.utc)
            claimed = await asyncio.to_thread(
                self._store.claim_next_due_fixed_message,
                claimer_id=claimer_id,
                team_id=self._team_id,
                now=now,
                exclude_schedule_ids=tuple(skipped_ids),
            )
            if claimed is None:
                break
            schedule_id = str(claimed["schedule_id"])
            claim_token = str(claimed.get("claim_token") or "")
            due_at = str(claimed.get("next_fire_at") or now.isoformat())
            schedule = await asyncio.to_thread(self._store.get_scheduled_message, schedule_id)
            if schedule is None or getattr(schedule, "action_type", "task") != "fixed_message":
                await asyncio.to_thread(
                    self._store.release_claim,
                    schedule_id,
                    claim_token=claim_token,
                    claimer_agent_id=claimer_id,
                )
                skipped_ids.append(schedule_id)
                continue
            # C07 shared firing checks: stopped (paused/disabled/ended), retimed occurrence, inactive owner.
            stopped = schedule_stopped_reason(schedule, now)
            if stopped is not None:
                self._logger.info(
                    "Skipping fixed_message schedule because it is stopped after claim. "
                    "event=team_fixed_message_skipped_stopped team=%s schedule_id=%s reason=%s",
                    self._team_id,
                    schedule_id,
                    stopped,
                )
                await asyncio.to_thread(
                    self._store.release_claim,
                    schedule_id,
                    claim_token=claim_token,
                    claimer_agent_id=claimer_id,
                )
                skipped_ids.append(schedule_id)
                continue
            if claimed_occurrence_changed(claimed, schedule.next_fire_at, now):
                self._logger.info(
                    "Skipping fixed_message schedule because its occurrence was retimed after claim. "
                    "event=team_fixed_message_skipped_retimed team=%s schedule_id=%s due_at=%s next_fire_at=%s",
                    self._team_id,
                    schedule_id,
                    due_at,
                    schedule.next_fire_at,
                )
                await asyncio.to_thread(
                    self._store.release_claim,
                    schedule_id,
                    claim_token=claim_token,
                    claimer_agent_id=claimer_id,
                )
                skipped_ids.append(schedule_id)
                continue
            if self._people is not None:
                owner_id = owner_canonical_user_id_for_schedule(schedule)
                owner = await asyncio.to_thread(self._people.person, owner_id) if owner_id else None
                if owner is None or not owner.active or inactive_owner(owner, schedule_id=schedule_id):
                    self._logger.info(
                        "Skipping fixed_message schedule because its owner is inactive. "
                        "event=team_fixed_message_skipped_inactive_owner team=%s schedule_id=%s owner=%s",
                        self._team_id,
                        schedule_id,
                        owner_id,
                    )
                    await asyncio.to_thread(
                        self._store.update_after_fire,
                        schedule_id,
                        claim_token=claim_token,
                        claimer_agent_id=claimer_id,
                        due_at=due_at,
                    )
                    continue
            delivery_ref = (
                str(claimed.get("delivery_ref") or "").strip()
                or str(getattr(getattr(schedule.payload_meta, "gateway_context", None), "delivery_ref", "") or "").strip()
            )
            edge_id = (schedule.fixed_message_edge_id or "").strip() or edges[0]
            if not delivery_ref:
                # C37: A broken row missing delivery_ref must never starve other due reminders.
                self._logger.warning(
                    "Skipping broken fixed_message schedule without delivery_ref and advancing past this occurrence. "
                    "event=team_fixed_message_broken_row_skipped team=%s schedule_id=%s reason=missing_delivery_ref",
                    self._team_id,
                    schedule_id,
                )
                await asyncio.to_thread(
                    self._store.update_after_fire,
                    schedule_id,
                    claim_token=claim_token,
                    claimer_agent_id=claimer_id,
                    due_at=due_at,
                )
                skipped_ids.append(schedule_id)
                continue
            reminder_text = str(
                schedule.fixed_message_text or getattr(schedule.payload, "problem_statement", "") or ""
            ).strip()
            if not reminder_text:
                await asyncio.to_thread(
                    self._store.update_after_fire,
                    schedule_id,
                    claim_token=claim_token,
                    claimer_agent_id=claimer_id,
                    due_at=due_at,
                )
                continue
            notice_id = normalize_fact_id("fixed_reminder", schedule_id, due_at)
            notify_body: dict[str, Any] = {
                "notice_id": notice_id,
                "recipient": {"type": "person", "delivery_ref": delivery_ref},
                "text": reminder_text[:32768],
                "urgency": "normal",
                "reason": {"source": "code", "code": "fixed_reminder"},
            }
            conv_id = getattr(schedule.payload_meta, "conversation_id", None) if schedule.payload_meta else None
            if isinstance(conv_id, str) and conv_id.strip():
                notify_body["conversation_id"] = conv_id.strip()
            if schedule.fixed_message_attachments:
                notify_body["attachments"] = [dict(att) for att in schedule.fixed_message_attachments]
            try:
                adapter, _ = body_model("person.notify")
                validated = adapter.validate_python(notify_body).model_dump(mode="json", exclude_none=True)
            except Exception as exc:
                # C37: Schema-invalid reminder row advances past this occurrence so other reminders proceed.
                self._logger.error(
                    "Skipping schema-invalid fixed_message schedule and advancing past this occurrence. "
                    "event=team_fixed_message_broken_row_skipped team=%s schedule_id=%s error=%s",
                    self._team_id,
                    schedule_id,
                    exc,
                )
                await asyncio.to_thread(
                    self._store.update_after_fire,
                    schedule_id,
                    claim_token=claim_token,
                    claimer_agent_id=claimer_id,
                    due_at=due_at,
                )
                skipped_ids.append(schedule_id)
                continue
            # C07/C38: enqueue person.notify with deterministic notice_id BEFORE advancing the schedule.
            try:
                await outbox.enqueue_and_publish(
                    kind="person.notify",
                    team=self._team_id,
                    body=validated,
                    audience={
                        "installation": installation,
                        "team": self._team_id,
                        "target": "edge",
                        "id": edge_id,
                    },
                    agent=None,
                    authority=None,
                    correlation={"schedule_id": schedule_id, "notice_id": notice_id},
                    deduplicate_unsent=True,
                )
            except Exception:
                self._logger.exception(
                    "Failed to enqueue fixed_message person.notify; releasing claim and continuing batch. "
                    "event=team_fixed_message_enqueue_failed team=%s schedule_id=%s notice_id=%s",
                    self._team_id,
                    schedule_id,
                    notice_id,
                )
                await asyncio.to_thread(
                    self._store.release_claim,
                    schedule_id,
                    claim_token=claim_token,
                    claimer_agent_id=claimer_id,
                )
                skipped_ids.append(schedule_id)
                continue
            advance = await asyncio.to_thread(
                self._store.update_after_fire,
                schedule_id,
                claim_token=claim_token,
                claimer_agent_id=claimer_id,
                due_at=due_at,
            )
            if advance is None or not getattr(advance, "applied", False):
                self._logger.warning(
                    "Fixed-message reminder was enqueued but update_after_fire did not apply (claim lost or retimed). "
                    "event=team_fixed_message_claim_lost_after_enqueue team=%s schedule_id=%s notice_id=%s outcome=%s",
                    self._team_id,
                    schedule_id,
                    notice_id,
                    getattr(advance, "reason", None),
                )
                skipped_ids.append(schedule_id)
                continue
            delivered.append(schedule_id)
            self._logger.info(
                "Delivered 0-turn fixed_message schedule via person.notify(fixed_reminder). "
                "event=team_fixed_message_schedule_delivered team=%s schedule_id=%s notice_id=%s edge_id=%s",
                self._team_id,
                schedule_id,
                notice_id,
                edge_id,
            )
        return delivered


__all__ = [
    "FIXED_MESSAGE_POLL_INTERVAL_SECONDS",
    "FixedMessageScheduleRunner",
    "PASS_LIMIT",
    "PermitPassResult",
    "RECHECK_REFUSED_AFTER",
    "REFUSED_NOT_FOUND",
    "REFUSED_NOT_VOUCHED",
    "REFUSED_NO_OWNER",
    "REFUSED_NO_PERSON_REF",
    "REFUSED_OWNER_NOT_ACTIVE",
    "RENEW_WITHIN",
    "SCHEDULER_ADDRESS",
    "SCHEDULER_KINDS",
    "SchedulerOperations",
    "is_schedule_vouched",
]

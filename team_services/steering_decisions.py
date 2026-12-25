"""Team-services ``steering.decide`` and ``intent.set`` handlers (Phase 4 Step 5, 11A.4, CG-1).

Serves the lead's steering and request-intent commands on ``svc.team`` without wire changes:

- **``steering.decide``:** Authorizes a ``lead_host`` sender with a ``lead`` session and a
  ``root_task`` authority token matching ``body.root_task_id``. Deduplicates via
  ``CommandOnce`` on ``/body/request_id``.
  - ``extend_hold``: extends an active hold at most once, capturing ONE ``now`` timestamp for
    both clamping ``until <= now + steering_hold_seconds`` and issuing fresh CG-1
    ``task.steer(hold)`` frames with new ``steer_id`` values and ``frame.expires_at == hold_until``
    (C03, C04, C13).
  - ``decided``: enforces coverage of every open claimed direct held subtask (C08), dispatches
    per-task ``guidance(source="lead")``, verbatim ``person_as_is`` (copying the original
    person steering text, attachments, replied_message, and knowledge_view from the session), ``release``, or
    ``stop`` (via the shared custody stop transition), and closes the session atomically.
- **``intent.set``:** Authorizes the lead on its own root request, enforces optimistic
  concurrency against ``seen_version`` (implicit version 0 when no row exists per C06),
  normalizes intent text to ``<= 2000`` chars, atomically broadcasts
  ``ledger.fact(intent_changed)`` to the lead and active subtask holders, and syncs
  ``UA1_TEAM_VIEW_<team>``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from custom_messages.wire.frame import VerifiedFrame, body_model, wire_dump, wire_optional
from custom_messages.wire.models import (
    IntentSetBody,
    SteeringDecideBody,
    SteeringDecideBodyDecisionDecided,
    SteeringDecideBodyDecisionExtendHold,
)
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.values import parse_timestamp
from storage.protocol1_durable_repository import DurableOutboxEntry, NewDurableOutboxEntry
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import (
    CustodyStopResult,
    IntentSetRefused,
    SteeringDecisionDispatch,
    SteeringDecisionRefused,
    SteeringSessionRecord,
    SteeringTargetRecord,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)
from team_services.custody import TeamCustodyService
from storage.ledger_facts import TeamLedgerFactPublisher, intent_changed_fact, normalize_fact_id
from storage.command_outcomes import AnswerUnknown, CommandOnce
from team_services.person_steering import (
    PERSON_GUIDANCE_SOURCE,
    PersonSteeringService,
    verify_attachments_owned_by_person,
)
from custom_messages.wire_helpers import message_reply as _message_reply
from custom_messages.wire_text import short_text as _short_text, utc as _utc

_LOGGER = logging.getLogger(__name__)

LEAD_HOST_ROLE = "lead_host"
LEAD_GUIDANCE_SOURCE = "lead"


def verify_lead_root_authority(verified: VerifiedFrame) -> tuple[str, str, str]:
    """Verify ``lead_host`` sender + lead session + ``root_task`` authority token.

    Returns ``(lead_agent_id, token_root_task_id, actor_scope_key)``.
    """

    cert = verified.certificate
    session = verified.session
    issuer_agent = str(getattr(verified.frame.issuer, "agent", "") or "").strip()
    if (
        cert is None
        or LEAD_HOST_ROLE not in cert.roles
        or session is None
        or session.agent_role != "lead"
        or not issuer_agent
    ):
        raise FrameRefused(
            "wrong_sender",
            f"{verified.frame.kind} requires a lead_host sender with a lead session.",
        )
    authority = verified.authority
    token = getattr(authority, "token", None) if authority is not None else None
    bound_to = getattr(token, "bound_to", None) if token is not None else None
    token_root_id = str(getattr(bound_to, "id", "") or "").strip()
    if authority is None or getattr(bound_to, "type", None) != "root_task" or not token_root_id:
        raise FrameRefused(
            "bad_authority",
            f"{verified.frame.kind} requires a root_task authority token.",
        )
    token_person = str(getattr(token, "person", "") or "").strip()
    actor_key = f"lead:{issuer_agent}:{token_person or token_root_id}"
    return issuer_agent, token_root_id, actor_key


def extend_hold_steer_id(person_steering_id: str, task_id: str) -> str:
    """Deterministic contract-valid ``steer_id`` for a CG-1 refreshed ``task.steer(hold)``."""

    return normalize_fact_id("hold_ext", person_steering_id, task_id)


def decision_steer_id(person_steering_id: str, task_id: str) -> str:
    """Deterministic contract-valid ``steer_id`` for a lead steering decision frame."""

    return normalize_fact_id("decide", person_steering_id, task_id)


def steering_stop_id(person_steering_id: str, task_id: str) -> str:
    """Deterministic ``stop_id`` for a ``steering.decide(stop)`` subtask cancellation."""

    return normalize_fact_id("steer_stop", person_steering_id, task_id)


class SteeringDecisionService:
    """Handles lead ``steering.decide`` and ``intent.set`` commands on ``svc.team``."""

    def __init__(
        self,
        *,
        team_id: str,
        repository: TeamCustodyRepository,
        custody_service: TeamCustodyService,
        person_steering: PersonSteeringService,
        team_view: Optional[Any] = None,
        attachment_owned_by: Optional[Callable[..., Any]] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._repository = repository
        self._custody_service = custody_service
        self._person_steering = person_steering
        self._team_view = team_view
        self._attachment_owned_by = attachment_owned_by
        self._clock = clock
        self._logger = logger
        self._ledger_facts = TeamLedgerFactPublisher(team_id=team_id, logger=logger)

    async def _sync_request_view(self, custody_request_id: Optional[str]) -> None:
        if self._team_view is None or not custody_request_id:
            return
        sync_fn = getattr(self._team_view, "sync_request", None)
        if not callable(sync_fn):
            return
        try:
            await sync_fn(custody_request_id, now=self._clock(), force=True)
        except Exception:
            self._logger.warning(
                "TeamViewWriter.sync_request failed after steering/intent update. "
                "event=team_steering_decision_view_sync_failed team=%s request_id=%s",
                self._team_id,
                custody_request_id,
                exc_info=True,
            )

    async def _lead_attachments_owned(
        self,
        root_task_id: str,
        actions: Sequence[Mapping[str, Any]],
    ) -> bool:
        attachments: list[Mapping[str, Any]] = []
        for item in actions:
            action = item.get("action")
            if isinstance(action, Mapping) and action.get("type") == "guidance":
                for att in action.get("attachments") or ():
                    if isinstance(att, Mapping):
                        attachments.append(att)
        if not attachments:
            return True
        root_row = await asyncio.to_thread(self._repository.get, self._team_id, root_task_id)
        person_ref = root_row.person_ref if root_row is not None else None
        return await verify_attachments_owned_by_person(
            attachments,
            person_ref=person_ref,
            attachment_owned_by=self._attachment_owned_by,
            team_id=self._team_id,
            task_id=root_task_id,
            unchecked_event="team_steering_decide_files_unchecked",
            refused_event="team_steering_decide_attachment_refused",
            logger=self._logger,
        )

    # -- steering.decide --------------------------------------------------------------

    async def handle_steering_decide(self, verified: VerifiedFrame) -> dict[str, Any]:
        """Handle ``steering.decide`` (``decided`` or ``extend_hold``) atomically and idempotently."""

        lead_agent_id, token_root_id, actor_key = verify_lead_root_authority(verified)
        body = verified.require_body(SteeringDecideBody)
        person_steering_id = str(body.person_steering_id).strip()
        target_root = str(body.root_task_id).strip()
        decision = body.decision

        once = CommandOnce.for_frame(
            self._repository,
            verified,
            team_id=self._team_id,
            person_id=actor_key,
            clock=self._clock,
            key_taken=lambda _e: _message_reply(
                "not_own_request", "That request_id belongs to another request."
            ),
            not_stored=_message_reply(
                "not_found", "Could not store steering decision outcome."
            ),
            logger=self._logger,
        )
        stored = await asyncio.to_thread(once.stored_reply)
        if stored is not None:
            body_model("steering.decide.reply")[0].validate_python(stored)
            return stored

        if target_root != token_root_id:
            self._logger.info(
                "Refused steering.decide for non-owning root_task_id. "
                "event=team_steering_decide_not_own team=%s lead=%s target_root=%s token_root=%s",
                self._team_id,
                lead_agent_id,
                target_root,
                token_root_id,
            )
            reply = await asyncio.to_thread(
                once.final,
                _message_reply("not_own_request", "A lead may decide steering only for its own request."),
            )
            body_model("steering.decide.reply")[0].validate_python(reply)
            return reply

        if isinstance(decision, SteeringDecideBodyDecisionExtendHold):
            reply = await self._handle_extend_hold(
                once=once,
                person_steering_id=person_steering_id,
                root_task_id=target_root,
                raw_until=str(decision.until),
            )
        elif isinstance(decision, SteeringDecideBodyDecisionDecided):
            reply = await self._handle_decided(
                once=once,
                person_steering_id=person_steering_id,
                root_task_id=target_root,
                actions=[wire_dump(item) for item in decision.actions],
                note=wire_optional(decision.note),
            )
        else:
            reply = await asyncio.to_thread(
                once.final,
                _message_reply("not_own_request", f"Unsupported steering decision type: {decision.type!r}."),
            )
        body_model("steering.decide.reply")[0].validate_python(reply)
        return reply

    async def _handle_extend_hold(
        self,
        *,
        once: CommandOnce,
        person_steering_id: str,
        root_task_id: str,
        raw_until: str,
    ) -> dict[str, Any]:
        requested_until = _utc(parse_timestamp(raw_until))
        # C03 / C13: Capture ONE `now` for both clamping max_hold_until and signing fresh hold frames.
        now = _utc(self._clock())
        max_hold_until = now + timedelta(seconds=self._person_steering.steering_hold_seconds)

        committed_entries: list[DurableOutboxEntry] = []
        custody_req_holder: list[Optional[str]] = [None]
        wake_scanner: list[bool] = [False]

        def _build_refresh_hold(
            session: SteeringSessionRecord,
            target: SteeringTargetRecord,
            current_holder: str,
            effective_until: datetime,
        ) -> tuple[str, NewDurableOutboxEntry]:
            fresh_steer_id = extend_hold_steer_id(session.person_steering_id, target.task_id)
            entry = self._person_steering.build_hold_entry(
                task_id=target.task_id,
                holder_agent_id=current_holder,
                steer_id=fresh_steer_id,
                person_steering_id=session.person_steering_id,
                now=now,
                hold_until=effective_until,
            )
            return fresh_steer_id, entry

        def _attempt() -> dict[str, Any]:
            reply_val, entries, req_id = self._repository.extend_steering_hold(
                team_id=self._team_id,
                person_steering_id=person_steering_id,
                root_task_id=root_task_id,
                requested_until=requested_until,
                max_hold_until=max_hold_until,
                now=now,
                command_outcome=once.outcome,
                is_agent_reachable=self._person_steering.is_agent_reachable,
                build_refresh_hold_outbox=_build_refresh_hold,
            )
            committed_entries.extend(entries)
            custody_req_holder[0] = req_id
            return reply_val

        def _refusal(exc: Exception) -> dict[str, Any]:
            if isinstance(exc, SteeringDecisionRefused):
                if exc.outcome == "hold_expired":
                    wake_scanner[0] = True
                return self._steering_refusal_reply(exc)
            self._logger.error(
                "Unexpected error while extending steering hold. "
                "event=team_steering_extend_failed team=%s root_task_id=%s person_steering_id=%s",
                self._team_id,
                root_task_id,
                person_steering_id,
                exc_info=exc,
            )
            raise AnswerUnknown("Could not extend steering hold due to an unexpected store error.") from exc

        reply = await asyncio.to_thread(once.run, _attempt, _refusal)
        if committed_entries:
            await self._person_steering.publish_all(committed_entries)
        if reply.get("outcome") == "ok":
            self._person_steering.signal_scanner_wakeup()
            await self._sync_request_view(custody_req_holder[0])
        elif wake_scanner[0]:
            self._person_steering.signal_scanner_wakeup()
        return reply

    async def _handle_decided(
        self,
        *,
        once: CommandOnce,
        person_steering_id: str,
        root_task_id: str,
        actions: Sequence[Mapping[str, Any]],
        note: Optional[str],
    ) -> dict[str, Any]:
        if not await self._lead_attachments_owned(root_task_id, actions):
            return await asyncio.to_thread(
                once.final,
                _message_reply(
                    "not_own_request",
                    "A file attached to steering guidance is not owned by this request's person.",
                ),
            )

        now = _utc(self._clock())
        committed_entries: list[DurableOutboxEntry] = []
        committed_stops: list[CustodyStopResult] = []
        custody_req_holder: list[Optional[str]] = [None]
        wake_scanner: list[bool] = [False]

        def _validate_and_build_dispatch(
            rec: TeamTaskCustodyRecord,
            session: SteeringSessionRecord,
            item: Mapping[str, Any],
        ) -> SteeringDecisionDispatch:
            action = item["action"]
            action_type = str(action["type"])
            if rec.is_terminal:
                return SteeringDecisionDispatch(
                    task_id=rec.task_id,
                    action_type=action_type,
                    holder_agent_id=rec.holder_agent_id,
                    reachable=True,
                )
            if action_type == "stop":
                raw_reason = action.get("reason")
                reason = (
                    str(raw_reason).strip()[:500]
                    if isinstance(raw_reason, str) and raw_reason.strip()
                    else "Stopped by lead steering decision."
                )
                stop_id = steering_stop_id(session.person_steering_id, rec.task_id)
                if rec.state == STATE_CLAIMED and rec.holder_agent_id:
                    reachable = self._person_steering.is_agent_reachable(rec.holder_agent_id)

                    def _build_stop(
                        row: TeamTaskCustodyRecord,
                        *,
                        _stop_id: str = stop_id,
                        _reason: str = reason,
                    ) -> NewDurableOutboxEntry:
                        return self._custody_service.build_forward_stop_entry(
                            row,
                            stop_id=_stop_id,
                            cascade=True,
                            reason=_reason,
                        )

                    return SteeringDecisionDispatch(
                        task_id=rec.task_id,
                        action_type="stop",
                        holder_agent_id=rec.holder_agent_id,
                        reachable=reachable,
                        stop_outbox_builder=_build_stop,
                    )
                return SteeringDecisionDispatch(
                    task_id=rec.task_id,
                    action_type="stop",
                    holder_agent_id=rec.holder_agent_id,
                    reachable=True,
                )

            if rec.state != STATE_CLAIMED or not rec.holder_agent_id:
                return SteeringDecisionDispatch(
                    task_id=rec.task_id,
                    action_type=action_type,
                    holder_agent_id=None,
                    reachable=False,
                )

            holder = rec.holder_agent_id
            reachable = self._person_steering.is_agent_reachable(holder)
            d_steer_id = decision_steer_id(session.person_steering_id, rec.task_id)

            if action_type == "guidance":
                attachments = [
                    dict(att) for att in (action.get("attachments") or ()) if isinstance(att, Mapping)
                ]
                entry = self._person_steering.build_guidance_entry(
                    task_id=rec.task_id,
                    holder_agent_id=holder,
                    steer_id=d_steer_id,
                    person_steering_id=session.person_steering_id,
                    source=LEAD_GUIDANCE_SOURCE,
                    text=str(action["text"]),
                    attachments=attachments,
                )
            elif action_type == "person_as_is":
                entry = self._person_steering.build_guidance_entry(
                    task_id=rec.task_id,
                    holder_agent_id=holder,
                    steer_id=d_steer_id,
                    person_steering_id=session.person_steering_id,
                    source=PERSON_GUIDANCE_SOURCE,
                    text=session.text,
                    attachments=session.attachments,
                    replied_message=session.replied_message,
                    knowledge_view=session.knowledge_view,
                    referenced_conversations=session.referenced_conversations,
                )
            elif action_type == "release":
                entry = self._person_steering.build_release_entry(
                    task_id=rec.task_id,
                    holder_agent_id=holder,
                    steer_id=d_steer_id,
                    person_steering_id=session.person_steering_id,
                )
            else:
                raise SteeringDecisionRefused(
                    "not_own_request",
                    f"Unsupported steering action type {action_type!r} for task {rec.task_id!r}.",
                )

            return SteeringDecisionDispatch(
                task_id=rec.task_id,
                action_type=action_type,
                holder_agent_id=holder,
                reachable=reachable,
                dispatch_steer_id=d_steer_id,
                outbox_entry=entry,
            )

        def _attempt() -> dict[str, Any]:
            reply_val, entries, req_id = self._repository.decide_steering_session(
                team_id=self._team_id,
                person_steering_id=person_steering_id,
                root_task_id=root_task_id,
                actions=actions,
                note=note,
                now=now,
                command_outcome=once.outcome,
                validate_and_build_dispatch=_validate_and_build_dispatch,
                collected_stops=committed_stops,
            )
            committed_entries.extend(entries)
            custody_req_holder[0] = req_id
            return reply_val

        def _refusal(exc: Exception) -> dict[str, Any]:
            if isinstance(exc, SteeringDecisionRefused):
                if exc.outcome == "hold_expired":
                    wake_scanner[0] = True
                return self._steering_refusal_reply(exc)
            self._logger.error(
                "Unexpected error while applying steering decision. "
                "event=team_steering_decide_failed team=%s root_task_id=%s person_steering_id=%s",
                self._team_id,
                root_task_id,
                person_steering_id,
                exc_info=exc,
            )
            raise AnswerUnknown("Could not apply steering decision due to an unexpected store error.") from exc

        reply = await asyncio.to_thread(once.run, _attempt, _refusal)
        if committed_entries:
            await self._person_steering.publish_all(committed_entries)
        for stop_res in committed_stops:
            if stop_res.action == "withdrawn" and stop_res.record is not None:
                await self._custody_service.finalize_stop_result(
                    stop_res,
                    stop_id=steering_stop_id(person_steering_id, stop_res.record.task_id),
                    now=now,
                )
        if reply.get("outcome") == "ok":
            await self._sync_request_view(custody_req_holder[0])
        elif wake_scanner[0]:
            self._person_steering.signal_scanner_wakeup()
        return reply

    @staticmethod
    def _steering_refusal_reply(exc: SteeringDecisionRefused) -> dict[str, Any]:
        if exc.outcome == "tasks_not_covered":
            return {
                "outcome": "tasks_not_covered",
                "task_ids": list(exc.task_ids)[:100],
                "message": _short_text(exc.message),
            }
        return _message_reply(exc.outcome, exc.message)

    # -- intent.set -------------------------------------------------------------------

    async def handle_intent_set(self, verified: VerifiedFrame) -> dict[str, Any]:
        """Handle ``intent.set`` atomically (implicit v0 per C06), broadcasting ``ledger.fact(intent_changed)``."""

        lead_agent_id, token_root_id, actor_key = verify_lead_root_authority(verified)
        body = verified.require_body(IntentSetBody)
        target_root = str(body.root_task_id).strip()
        seen_version = int(body.seen_version)
        text = str(body.text)

        once = CommandOnce.for_frame(
            self._repository,
            verified,
            team_id=self._team_id,
            person_id=actor_key,
            clock=self._clock,
            key_taken=lambda _e: _message_reply(
                "not_own_request", "That request_id belongs to another request."
            ),
            not_stored=_message_reply(
                "not_found", "Could not store request intent outcome."
            ),
            logger=self._logger,
        )
        stored = await asyncio.to_thread(once.stored_reply)
        if stored is not None:
            body_model("intent.set.reply")[0].validate_python(stored)
            return stored

        if target_root != token_root_id:
            self._logger.info(
                "Refused intent.set for non-owning root_task_id. "
                "event=team_intent_set_not_own team=%s lead=%s target_root=%s token_root=%s",
                self._team_id,
                lead_agent_id,
                target_root,
                token_root_id,
            )
            reply = await asyncio.to_thread(
                once.final,
                _message_reply("not_own_request", "A lead may set intent only for its own request."),
            )
            body_model("intent.set.reply")[0].validate_python(reply)
            return reply

        now = _utc(self._clock())
        committed_entries: list[DurableOutboxEntry] = []
        custody_req_holder: list[Optional[str]] = [None]

        def _build_intent_fact(
            recipient_agent_id: str,
            target_task_id: str,
            version: int,
            normalized_text: str,
        ) -> Optional[NewDurableOutboxEntry]:
            outbox, installation = self._person_steering.outbox_and_installation()
            return self._ledger_facts.prepare_entry(
                outbox,
                installation=installation,
                recipient_agent_id=recipient_agent_id,
                fact_id=normalize_fact_id(
                    "intent_changed",
                    target_root,
                    str(version),
                    target_task_id,
                    recipient_agent_id,
                ),
                task_id=target_task_id,
                fact=intent_changed_fact(
                    root_task_id=target_root,
                    version=version,
                    text=normalized_text,
                ),
            )

        def _attempt() -> dict[str, Any]:
            reply_val, entries, req_id = self._repository.set_request_intent(
                team_id=self._team_id,
                root_task_id=target_root,
                seen_version=seen_version,
                text=text,
                updated_by_agent_id=lead_agent_id,
                now=now,
                command_outcome=once.outcome,
                build_intent_fact_outbox=_build_intent_fact,
            )
            committed_entries.extend(entries)
            custody_req_holder[0] = req_id
            return reply_val

        def _refusal(exc: Exception) -> dict[str, Any]:
            if isinstance(exc, IntentSetRefused):
                if exc.outcome == "changed_since_read":
                    return {
                        "outcome": "changed_since_read",
                        "current_version": int(exc.current_version or 0),
                        "message": _short_text(exc.message),
                    }
                return _message_reply(exc.outcome, exc.message)
            self._logger.error(
                "Unexpected error while setting request intent. "
                "event=team_intent_set_failed team=%s root_task_id=%s",
                self._team_id,
                target_root,
                exc_info=exc,
            )
            raise AnswerUnknown("Could not update request intent due to an unexpected store error.") from exc

        reply = await asyncio.to_thread(once.run, _attempt, _refusal)
        if committed_entries:
            await self._person_steering.publish_all(committed_entries)
        if reply.get("outcome") == "ok":
            await self._sync_request_view(custody_req_holder[0])
        body_model("intent.set.reply")[0].validate_python(reply)
        return reply


__all__ = [
    "LEAD_GUIDANCE_SOURCE",
    "LEAD_HOST_ROLE",
    "SteeringDecisionService",
    "decision_steer_id",
    "extend_hold_steer_id",
    "steering_stop_id",
    "verify_lead_root_authority",
]

"""Guidance for a thread's running request: hold it, send it, settle it.

A thread (one session conversation) runs one request at a time, and a later
message in a busy thread is guidance for that request. Which request runs is
durable state (``RequestRecord.run_state``), so guidance reaches its request
after the person's reply wait timed out, after a gateway restart and while
the request waits for a credential form.

Each guidance message is saved before it is sent: its request row and a held
copy (``HeldGuidanceRecord``) are written with the person's message. Sending
names the request's own task and correlation id, never an earlier task of the
conversation, and uses the guidance's correlation id as the idempotency key,
so sending it again is a duplicate the team lead ignores. The lead's answer
settles the held copy:

- accepted: the lead saved it with the request's task, which applies it at
  its next safe point (``custom_agents.task_steering_runtime``);
- the lead does not hold the request's task yet (it waits behind other work),
  or no answer came in time, or no lead is reachable: the copy stays held and
  is sent again when the lead reports its state (it does when a turn starts
  or ends and on every presence heartbeat), when a lead becomes available,
  and at least every ``retry_seconds``;
- the request ended first, or the lead refused it: the person is told, and
  the message is not used. Guidance never becomes a new request: the person
  starts new work themselves (New Chat, ``/new``, or a message after the
  request finished).

A late answer, after the sending attempt stopped waiting, settles the held
copy the same way instead of appearing in the chat.

Only a ``TaskSteering(STATUS)`` reply carrying a valid
``SignedGuidanceStatusProofV1`` (``TaskSteering.status_proof``) signed by the
manager runtime's scheduler key (``access_control.identity``) and bound to the
current ``manager_id``, ``held.correlation_id``, ``steering_context_id``,
``target_task_id``, ``delivery_digest`` (SHA-256 of the re-signed
``GatewayContext.task_context`` sent on the current or most recent attempt),
and exact status fields settles held guidance. Unverified or forged replies
are logged (``event=gateway_guidance_answer_ignored``, rate-limited per held
message and reason) and ignored without settling the held copy; during an
active wait attempt, the wait loop discards them and keeps waiting until a
verified reply arrives or the attempt deadline (from ``loop.time()``) expires.
When an attempt times out after receiving only unsigned replies from the
current manager (for example, stale verify keys on the lead), retries for that
held message back off exponentially up to a cap without delaying other
threads (clearing immediately on a verified reply, if the request finishes, or
if ``manager_id`` changes), and when only unsigned refusals came back the person
is told the reply could not be verified rather than promised the message will be
passed.
Because a newer gateway ignores unsigned ``TaskSteering(STATUS)`` replies, the
gateway and manager runtime must upgrade together (an older lead without
status proofs leaves guidance held and blocks later messages until the request
finishes).

Known limit: each status proof binds the specific delivery's
``delivery_digest`` and the gateway accepts only the current or last attempt's
proof, so a proof signed on an earlier delivery attempt (such as an earlier
``STALE``/``TARGET_TASK_NOT_FOUND``) cannot be replayed onto a newer resend.
However, while a delivery remains the latest attempt (before a newer resend
replaces ``delivery_digest`` or the message settles), another NATS process
that overheard that delivery can replay the overheard guidance to the lead to
obtain fresh proofs for that same delivery for up to the gateway task
context's 7-day lifetime (``DEFAULT_CONTEXT_LIFETIME``), not merely the
24-hour proof lifetime.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from access_control.identity import ContextVerifier, IdentityRejected, guidance_delivery_digest
from access_control.ownership import steering_context_id
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.local_responses import GatewayLocalResponseFactory
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.ports import GatewayClock, GatewayEventOutput
from assistant_gateway.application.request_context import (
    GatewayRequestContextService,
    GatewayRequestRoute,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.response_models import GatewayResponse
from assistant_gateway.domain.request_state import (
    GUIDANCE_STATUS_REQUEST_FINISHED,
    REQUEST_KIND_TASK_STEERING,
    RUN_STATE_RUNNING,
    HeldGuidanceRecord,
    RequestRecord,
)
from assistant_gateway.ports.repositories import SessionRepository
from custom_messages.contracts.access_v2 import GuidanceStatusProofV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import DELIVERY_MODE_INTERACTIVE, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import (
    RequesterType,
    RoutingType,
    TaskSteeringStatus,
    TaskSteeringStatusCode,
    TaskSteeringType,
)

GUIDANCE_MESSAGE_TYPE = "task_steering"
GUIDANCE_ANSWER_IGNORED_EVENT = "gateway_guidance_answer_ignored"

GUIDANCE_REASON_WRONG_CONTENT_TYPE = "wrong_content_type"
GUIDANCE_REASON_WRONG_SENDER = "wrong_sender"
GUIDANCE_REASON_CORRELATION_MISMATCH = "correlation_mismatch"
GUIDANCE_REASON_PROOF_MISSING = "proof_missing"
GUIDANCE_REASON_VERIFIER_MISSING = "verifier_missing"
GUIDANCE_REASON_PROOF_INVALID = "proof_invalid"
GUIDANCE_REASON_AGENT_MISMATCH = "agent_mismatch"
GUIDANCE_REASON_CONTEXT_MISMATCH = "context_mismatch"
GUIDANCE_REASON_TARGET_TASK_MISMATCH = "target_task_mismatch"
GUIDANCE_REASON_DELIVERY_MISMATCH = "delivery_mismatch"
GUIDANCE_REASON_STATUS_MISMATCH = "status_mismatch"

NOT_STARTED_TEXT = (
    "Your request in this thread has not started yet. "
    "This message will be passed to it when it starts."
)
UNCONFIRMED_TEXT = (
    "Your request in this thread is still running. This message will be passed to it."
)
UNVERIFIED_REFUSAL_TEXT = (
    "Your request in this thread is still running, but the team lead's reply could not be "
    "verified. Your message is being held and has not been passed to the request."
)
NO_LEAD_TEXT = (
    "The team lead is not available right now. "
    "This message will be passed to your running request when it is back."
)
REQUEST_FINISHED_TEXT = (
    "Your request in this thread finished before this message reached it, "
    "so the message was not used. Send it again to start a new request."
)


class GuidanceDelivery(StrEnum):
    """How one attempt to send held guidance ended."""

    ACCEPTED = "accepted"
    REFUSED = "refused"
    REQUEST_FINISHED = "request_finished"
    NOT_STARTED = "not_started"
    UNCONFIRMED = "unconfirmed"
    NO_LEAD = "no_lead"


# Outcomes that keep the copy held for another attempt, with the reply then.
_HELD_REPLIES = {
    GuidanceDelivery.NOT_STARTED: NOT_STARTED_TEXT,
    GuidanceDelivery.UNCONFIRMED: UNCONFIRMED_TEXT,
    GuidanceDelivery.NO_LEAD: NO_LEAD_TEXT,
}


@dataclass(frozen=True)
class GatewayThreadGuidanceSettings:
    """Stable routing and timing for guidance delivery."""

    response_route: str
    # How long one attempt waits for the lead's answer before it keeps the
    # message held; the answer may still arrive later.
    status_timeout_seconds: float = 5.0
    retry_seconds: float = 15.0
    # Capped exponential backoff when an attempt receives only unsigned replies
    # from the current manager (for example, stale verify keys on the lead).
    unsigned_retry_initial_seconds: float = 60.0
    unsigned_retry_max_seconds: float = 300.0
    # Rate limit for repeated ignored-answer warnings on one held message/reason.
    ignored_warning_interval_seconds: float = 300.0


@dataclass(frozen=True)
class _Attempt:
    outcome: GuidanceDelivery
    status_envelope: MessageEnvelope | None = None
    target_task_id: str | None = None
    ignored_count: int = 0
    only_unsigned_from_manager: bool = False
    only_unsigned_refusals_from_manager: bool = False
    backed_off: bool = False


@dataclass(frozen=True)
class _UnsignedBackoff:
    manager_id: str
    failures: int
    next_retry_at: float
    only_unsigned_refusals: bool


@dataclass
class _IgnoredReplies:
    count: int = 0
    saw_non_unsigned: bool = False
    saw_unsigned_accepted: bool = False

    def record(self, reply: MessageEnvelope, reject_reason: str | None) -> bool:
        """Record one ignored reply; return True on the first ignored reply in this attempt."""

        self.count += 1
        if reject_reason != GUIDANCE_REASON_PROOF_MISSING:
            self.saw_non_unsigned = True
        elif (
            isinstance(reply.msg_content, TaskSteering)
            and reply.msg_content.status == TaskSteeringStatus.ACCEPTED
        ):
            self.saw_unsigned_accepted = True
        return self.count == 1

    def unconfirmed_attempt(self, target_task_id: str | None) -> _Attempt:
        only_unsigned = self.count > 0 and not self.saw_non_unsigned
        return _Attempt(
            GuidanceDelivery.UNCONFIRMED,
            target_task_id=target_task_id,
            ignored_count=self.count,
            only_unsigned_from_manager=only_unsigned,
            only_unsigned_refusals_from_manager=only_unsigned and not self.saw_unsigned_accepted,
        )


def _monotonic_now() -> float:
    try:
        return asyncio.get_running_loop().time()
    except RuntimeError:
        return time.monotonic()


def _envelope_delivery_digest(envelope: MessageEnvelope) -> str | None:
    meta = envelope.msg_meta
    gateway_context = meta.gateway_context if meta is not None else None
    task_context = gateway_context.task_context if gateway_context is not None else None
    if task_context is None:
        return None
    return guidance_delivery_digest(task_context)


class GatewayThreadGuidance:
    """Hold, send and settle guidance for each thread's running request."""

    def __init__(
        self,
        *,
        settings: GatewayThreadGuidanceSettings,
        requests: GatewayRequestService,
        sessions: SessionRepository,
        manager: GatewayManagerClient,
        request_context: GatewayRequestContextService,
        local_responses: GatewayLocalResponseFactory,
        render_envelope: Callable[[MessageEnvelope], str],
        event_output: GatewayEventOutput,
        clock: GatewayClock,
        context_verifier: ContextVerifier | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._requests = requests
        self._sessions = sessions
        self._manager = manager
        self._request_context = request_context
        self._local_responses = local_responses
        self._render_envelope = render_envelope
        self._event_output = event_output
        self._clock = clock
        self._context_verifier = context_verifier
        self._logger = logger or logging.getLogger(__name__)
        self._wake = asyncio.Event()
        # One sending attempt per guidance at a time in this process; a second
        # would register the same reply correlation. Repeats across processes
        # are harmless duplicates for the lead.
        self._in_flight: set[str] = set()
        # Latest delivery digest per held guidance correlation id so late
        # status replies match only the most recent attempt.
        self._last_delivery_digest: dict[str, str] = {}
        # Per-message capped backoff after attempts that got only unsigned
        # replies from the current manager.
        self._unsigned_backoff: dict[str, _UnsignedBackoff] = {}
        # Rate-limit timestamps for ignored-answer warnings by (correlation_id, reason).
        self._last_ignored_warning_at: dict[tuple[str, str], float] = {}

    # Building held guidance -------------------------------------------------

    def held_record(
        self,
        *,
        correlation_id: str,
        running: RequestRecord,
        text: str,
        attachments: tuple[UserTaskAttachment, ...],
        replied_message: RepliedMessage | None,
    ) -> HeldGuidanceRecord:
        """The held copy of one message for ``running``; the caller saves it with the message."""

        steering = TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            conversation_id=running.conversation_id,
            guidance_text=text,
            attachments=list(attachments),
            replied_message=replied_message,
            idempotency_key=correlation_id,
        )
        return HeldGuidanceRecord(
            correlation_id=correlation_id,
            target_correlation_id=running.correlation_id,
            session_key=running.session_key,
            conversation_id=running.conversation_id,
            steering_json=steering.model_dump_json(),
            created_at=self._clock.now_utc().isoformat(),
        )

    # Sending ----------------------------------------------------------------

    async def deliver(self, correlation_id: str) -> GatewayResponse:
        """Send a message just saved as guidance; the reply tells the person what happened.

        Older guidance still held for the same request is sent first, so the
        lead receives a thread's messages in the order they were written.
        """

        held = await asyncio.to_thread(self._requests.get_held_guidance, correlation_id)
        if held is None:
            raise RuntimeError(f"Guidance {correlation_id} was not saved before sending.")
        for earlier in await self._earlier_held(held):
            await self._send_and_settle(earlier, notify=True)
        attempt = await self._send_and_settle(held, notify=False)
        return self._reply(held, attempt)

    async def _earlier_held(self, held: HeldGuidanceRecord) -> list[HeldGuidanceRecord]:
        records = await asyncio.to_thread(self._requests.held_guidance)
        earlier: list[HeldGuidanceRecord] = []
        for record in records:
            if record.correlation_id == held.correlation_id:
                break
            if record.target_correlation_id == held.target_correlation_id:
                earlier.append(record)
        return earlier

    async def retry_held(self) -> None:
        """Send every held message again, oldest first, and settle what it can."""

        records = await asyncio.to_thread(self._requests.held_guidance)
        self._prune_tracking({record.correlation_id for record in records})
        for held in records:
            if held.correlation_id not in self._in_flight:
                await self._send_and_settle(held, notify=True)

    async def _send_and_settle(self, held: HeldGuidanceRecord, *, notify: bool) -> _Attempt:
        attempt = await self._attempt(held)
        await self._settle(held, attempt, notify=notify)
        return attempt

    async def _attempt(self, held: HeldGuidanceRecord) -> _Attempt:
        if held.correlation_id in self._in_flight:
            return _Attempt(GuidanceDelivery.UNCONFIRMED)
        # Reserve before the first await. Direct sends, retries and presence
        # wakeups must not register the same reply wait concurrently.
        self._in_flight.add(held.correlation_id)
        try:
            # The durable held copies decide order across gateway processes
            # too. A timeout or an older in-flight send never lets newer
            # instructions pass it; acceptance removes the older copy.
            earlier = await self._earlier_held(held)
            if earlier:
                blocked_by_unsigned_refusal = any(
                    (backoff := self._unsigned_backoff.get(item.correlation_id)) is not None
                    and backoff.only_unsigned_refusals
                    for item in earlier
                )
                return _Attempt(
                    GuidanceDelivery.UNCONFIRMED,
                    only_unsigned_refusals_from_manager=blocked_by_unsigned_refusal,
                    backed_off=blocked_by_unsigned_refusal,
                )
            return await self._send_attempt(held)
        finally:
            self._in_flight.discard(held.correlation_id)

    async def _send_attempt(self, held: HeldGuidanceRecord) -> _Attempt:
        target = await asyncio.to_thread(self._requests.get, held.target_correlation_id)
        if target is None or target.run_state != RUN_STATE_RUNNING:
            return _Attempt(GuidanceDelivery.REQUEST_FINISHED)
        manager_id = self._manager.manager_id
        if not manager_id:
            return _Attempt(GuidanceDelivery.NO_LEAD, target_task_id=target.active_task_id)
        backoff = self._active_backoff(held.correlation_id, manager_id)
        if backoff is not None:
            return _Attempt(
                GuidanceDelivery.UNCONFIRMED,
                target_task_id=target.active_task_id,
                only_unsigned_from_manager=True,
                only_unsigned_refusals_from_manager=backoff.only_unsigned_refusals,
                backed_off=True,
            )
        envelope = await asyncio.to_thread(self._envelope, held, target, manager_id)
        if envelope is None:
            return _Attempt(GuidanceDelivery.REQUEST_FINISHED)
        attempt = await self._publish_and_wait(held, envelope, target, manager_id)
        if attempt.outcome == GuidanceDelivery.UNCONFIRMED and attempt.only_unsigned_from_manager:
            self._record_unsigned_backoff(
                held.correlation_id,
                manager_id,
                only_unsigned_refusals=attempt.only_unsigned_refusals_from_manager,
            )
        else:
            self._unsigned_backoff.pop(held.correlation_id, None)
        return attempt

    def _active_backoff(self, correlation_id: str, manager_id: str) -> _UnsignedBackoff | None:
        backoff = self._unsigned_backoff.get(correlation_id)
        if backoff is None:
            return None
        if backoff.manager_id != manager_id:
            self._unsigned_backoff.pop(correlation_id, None)
            return None
        return backoff if _monotonic_now() < backoff.next_retry_at else None

    def _record_unsigned_backoff(
        self,
        correlation_id: str,
        manager_id: str,
        *,
        only_unsigned_refusals: bool,
    ) -> None:
        previous = self._unsigned_backoff.get(correlation_id)
        failures = (
            previous.failures + 1
            if previous is not None and previous.manager_id == manager_id
            else 1
        )
        initial = max(0.0, float(self._settings.unsigned_retry_initial_seconds))
        ceiling = max(initial, float(self._settings.unsigned_retry_max_seconds))
        delay = min(initial * (2 ** (failures - 1)), ceiling)
        self._unsigned_backoff[correlation_id] = _UnsignedBackoff(
            manager_id=manager_id,
            failures=failures,
            next_retry_at=_monotonic_now() + delay,
            only_unsigned_refusals=only_unsigned_refusals,
        )

    def _forget_held(self, correlation_id: str) -> None:
        self._last_delivery_digest.pop(correlation_id, None)
        self._unsigned_backoff.pop(correlation_id, None)
        stale_keys = [key for key in self._last_ignored_warning_at if key[0] == correlation_id]
        for key in stale_keys:
            self._last_ignored_warning_at.pop(key, None)

    def _prune_tracking(self, active_ids: set[str]) -> None:
        keep = active_ids | self._in_flight
        stale = (
            set(self._last_delivery_digest)
            | set(self._unsigned_backoff)
            | {key[0] for key in self._last_ignored_warning_at}
        ) - keep
        for correlation_id in stale:
            self._forget_held(correlation_id)

    async def _publish_and_wait(
        self,
        held: HeldGuidanceRecord,
        envelope: MessageEnvelope,
        target: RequestRecord,
        manager_id: str,
    ) -> _Attempt:
        steering = envelope.msg_content
        assert isinstance(steering, TaskSteering)
        expected_context_id = steering_context_id(steering)
        expected_delivery_digest = _envelope_delivery_digest(envelope)
        if expected_delivery_digest is not None:
            self._last_delivery_digest[held.correlation_id] = expected_delivery_digest
        self._logger.info(
            "Gateway sending guidance to the thread's running request. "
            "event=gateway_task_steering_publish correlation_id=%s target_correlation_id=%s "
            "target_task_id=%s session_key=%s steering_type=%s attachment_count=%d",
            held.correlation_id,
            target.correlation_id,
            target.active_task_id or "-",
            held.session_key,
            steering.steering_type.value,
            len(steering.attachments),
        )
        ignored = _IgnoredReplies()
        try:
            async with self._manager.response_channel(held.correlation_id) as replies:
                await self._manager.publish_operational(envelope)
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self._settings.status_timeout_seconds
                while True:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        return ignored.unconfirmed_attempt(target.active_task_id)
                    reply = await asyncio.wait_for(replies.get(), timeout=remaining)
                    attempt, reject_reason, reject_error = self._verify_and_classify(
                        reply,
                        held,
                        manager_id,
                        target_task_id=target.active_task_id,
                        expected_steering_context_id=expected_context_id,
                        expected_delivery_digest=expected_delivery_digest,
                    )
                    if attempt is not None:
                        return _Attempt(
                            attempt.outcome,
                            status_envelope=attempt.status_envelope,
                            target_task_id=attempt.target_task_id,
                            ignored_count=ignored.count,
                        )
                    if ignored.record(reply, reject_reason):
                        self._log_ignored_answer(
                            reply,
                            held,
                            reason=reject_reason or GUIDANCE_REASON_PROOF_INVALID,
                            error=reject_error,
                        )
        except TimeoutError:
            return ignored.unconfirmed_attempt(target.active_task_id)
        except Exception as exc:  # noqa: BLE001 - the copy stays held and is sent again
            self._logger.warning(
                "Guidance could not be sent; it stays held. "
                "event=gateway_held_guidance_send_failed correlation_id=%s error_type=%s",
                held.correlation_id,
                type(exc).__name__,
            )
            return ignored.unconfirmed_attempt(target.active_task_id)

    def _envelope(
        self,
        held: HeldGuidanceRecord,
        target: RequestRecord,
        manager_id: str,
    ) -> MessageEnvelope | None:
        """The guidance addressed to the request's own task (storage reads: worker thread)."""

        session = self._sessions.get_session(held.session_key)
        if session is None:
            self._logger.warning(
                "Held guidance belongs to a thread that no longer exists. "
                "event=gateway_held_guidance_session_missing correlation_id=%s session_key=%s",
                held.correlation_id,
                held.session_key,
            )
            return None
        route = GatewayRequestRoute(
            channel_name=session.channel_name,
            user_id=session.user_id,
            chat_id=session.chat_id,
            thread_id=session.thread_id,
            canonical_user_id=session.owner_canonical_user_id,
        )
        presentation = self._request_context.requester_presentation_for_session(session, route)
        # A running request's active task is always its own task: the store
        # never moves a running request to another task (update_request_coordination),
        # so a delegated task's setup page or steering reply cannot redirect the
        # guidance, its signed context or its files to that task, whose files the
        # lead refuses (tests/test_guidance_files_after_setup_page.py).
        steering = TaskSteering.model_validate_json(held.steering_json).model_copy(
            update={
                "target_task_id": target.active_task_id,
                "target_correlation_id": target.correlation_id,
                "target_agent_id": manager_id,
            }
        )
        return MessageEnvelope(
            msg_content=steering,
            msg_meta=MessageMeta(
                from_agent_name=presentation.display_name,
                msg_correlation_id=held.correlation_id,
                conversation_id=held.conversation_id,
                request_timezone=presentation.timezone,
                requester_type=RequesterType.USER_REQUESTER,
                is_response_requested=True,
                gateway_context=self._request_context.build_gateway_context(
                    session_key=session.session_key,
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                    route=route,
                    manager_agent_id=manager_id,
                    # A fresh context naming the request's task and
                    # conversation, with an id bound to this message's key,
                    # text, replied message and files, vouches for this
                    # guidance message; the same id on every resend
                    # (access_control.ownership.task_guidance_access,
                    # sent_files_access).
                    root_task_id=target.active_task_id,
                    conversation_id=held.conversation_id,
                    context_id=steering_context_id(steering),
                ),
            ),
            msg_header=MessageHeader(
                from_agent_id=self._settings.response_route,
                to_routing_path=RoutingType.ALL_AGENTS_ROUTE,
                response_routing_key=self._settings.response_route,
                agent_signature="",
                idempotency_key=held.correlation_id,
            ),
        )

    def _verify_and_classify(
        self,
        status_envelope: MessageEnvelope,
        held: HeldGuidanceRecord,
        manager_id: str | None,
        *,
        target_task_id: str | None,
        expected_steering_context_id: str | None = None,
        expected_delivery_digest: str | None = None,
    ) -> tuple[_Attempt | None, str | None, str | None]:
        """Verify that ``status_envelope`` carries a valid current-lead proof for ``held``."""

        content = status_envelope.msg_content
        if not isinstance(content, TaskSteering) or content.steering_type != TaskSteeringType.STATUS:
            return None, GUIDANCE_REASON_WRONG_CONTENT_TYPE, None
        if not manager_id or status_envelope.msg_header.from_agent_id != manager_id:
            return None, GUIDANCE_REASON_WRONG_SENDER, None
        correlation_id = status_envelope.msg_meta.msg_correlation_id if status_envelope.msg_meta else None
        if correlation_id != held.correlation_id:
            return None, GUIDANCE_REASON_CORRELATION_MISMATCH, None
        if content.status_proof is None:
            return None, GUIDANCE_REASON_PROOF_MISSING, None
        if self._context_verifier is None:
            return None, GUIDANCE_REASON_VERIFIER_MISSING, None
        try:
            proof = self._context_verifier.verify_guidance_status(
                content.status_proof,
                team_id=self._request_context.settings.team_id,
                now=self._clock.now_utc(),
            )
        except (IdentityRejected, ValueError) as exc:
            return None, GUIDANCE_REASON_PROOF_INVALID, str(exc)
        expected_context_id = (
            expected_steering_context_id
            if expected_steering_context_id is not None
            else steering_context_id(TaskSteering.model_validate_json(held.steering_json))
        )
        mismatch = _proof_binding_mismatch(
            proof,
            content,
            held=held,
            manager_id=manager_id,
            target_task_id=target_task_id,
            expected_context_id=expected_context_id,
            expected_delivery_digest=expected_delivery_digest,
        )
        if mismatch is not None:
            return None, mismatch, None
        outcome = _lead_answer_outcome(content)
        return _Attempt(outcome, status_envelope=status_envelope, target_task_id=target_task_id), None, None

    def _log_ignored_answer(
        self,
        status_envelope: MessageEnvelope,
        held: HeldGuidanceRecord,
        *,
        reason: str,
        error: str | None = None,
    ) -> None:
        interval = max(0.0, float(self._settings.ignored_warning_interval_seconds))
        now = _monotonic_now()
        key = (held.correlation_id, reason)
        last = self._last_ignored_warning_at.get(key)
        if interval > 0 and last is not None and (now - last) < interval:
            return
        self._last_ignored_warning_at[key] = now
        self._logger.warning(
            "Ignored an unverified guidance status reply; guidance stays held. "
            "event=%s correlation_id=%s held_correlation_id=%s from_agent_id=%s "
            "content_type=%s reason=%s error=%s",
            GUIDANCE_ANSWER_IGNORED_EVENT,
            status_envelope.msg_meta.msg_correlation_id if status_envelope.msg_meta else None,
            held.correlation_id,
            status_envelope.msg_header.from_agent_id,
            type(status_envelope.msg_content).__name__,
            reason,
            error or "none",
        )

    # Settling ---------------------------------------------------------------

    async def _settle(self, held: HeldGuidanceRecord, attempt: _Attempt, *, notify: bool) -> None:
        status = _released_status(attempt)
        if status is None:
            if attempt.backed_off:
                return
            self._logger.info(
                "Guidance stays held for its running request. event=gateway_guidance_held "
                "correlation_id=%s target_correlation_id=%s reason=%s ignored_count=%d",
                held.correlation_id,
                held.target_correlation_id,
                attempt.outcome.value,
                attempt.ignored_count,
            )
            return
        released = await asyncio.to_thread(
            self._requests.release_guidance, held.correlation_id, status=status
        )
        self._forget_held(held.correlation_id)
        if not released:
            return  # Another answer or process settled it first.
        self._logger.info(
            "Guidance settled. event=gateway_guidance_settled correlation_id=%s "
            "target_correlation_id=%s outcome=%s status=%s ignored_count=%d",
            held.correlation_id,
            held.target_correlation_id,
            attempt.outcome.value,
            status,
            attempt.ignored_count,
        )
        if notify and attempt.outcome != GuidanceDelivery.ACCEPTED:
            await self._notify(held, self._unused_notice(held, attempt))

    def _unused_notice(self, held: HeldGuidanceRecord, attempt: _Attempt) -> str:
        quoted = _excerpt(TaskSteering.model_validate_json(held.steering_json).guidance_text)
        if attempt.outcome == GuidanceDelivery.REQUEST_FINISHED:
            return (
                f"Your request in this thread finished before your message “{quoted}” "
                "reached it, so the message was not used. Send it again to start a new request."
            )
        reason = self._render_envelope(attempt.status_envelope) if attempt.status_envelope else ""
        return f"Your message “{quoted}” was not passed to your request. {reason}".strip()

    async def _notify(self, held: HeldGuidanceRecord, text: str) -> None:
        session = await asyncio.to_thread(self._sessions.get_session, held.session_key)
        if session is None:
            return
        try:
            await self._event_output.emit(
                GatewayDeliveryEvent(
                    text=text,
                    session_key=session.session_key,
                    channel_name=session.channel_name,
                    user_id=session.user_id,
                    chat_id=session.chat_id,
                    thread_id=session.thread_id,
                    conversation_id=held.conversation_id,
                    scheduled_job_id=None,
                    correlation_id=held.correlation_id,
                    original_message_id=None,
                    message_type=GUIDANCE_MESSAGE_TYPE,
                )
            )
        except Exception:  # noqa: BLE001 - the outcome is already recorded
            self._logger.exception(
                "Could not tell the person their message was not used. "
                "event=gateway_guidance_notice_failed correlation_id=%s session_key=%s",
                held.correlation_id,
                held.session_key,
            )

    def _reply(self, held: HeldGuidanceRecord, attempt: _Attempt) -> GatewayResponse:
        if attempt.status_envelope is not None and attempt.outcome in {
            GuidanceDelivery.ACCEPTED,
            GuidanceDelivery.REFUSED,
        }:
            return GatewayResponse(
                correlation_id=held.correlation_id,
                conversation_id=held.conversation_id,
                task_id=attempt.target_task_id,
                message_type=GUIDANCE_MESSAGE_TYPE,
                text=self._render_envelope(attempt.status_envelope),
                raw_envelope=attempt.status_envelope,
            )
        if (
            attempt.outcome == GuidanceDelivery.UNCONFIRMED
            and attempt.only_unsigned_refusals_from_manager
        ):
            text = UNVERIFIED_REFUSAL_TEXT
        else:
            text = _HELD_REPLIES.get(attempt.outcome, REQUEST_FINISHED_TEXT)
        return self._local_responses.create(
            text=text,
            message_type=GUIDANCE_MESSAGE_TYPE,
            correlation_id=held.correlation_id,
            conversation_id=held.conversation_id,
        )

    # Late answers and retries ---------------------------------------------------

    async def handle_late_status(self, envelope: MessageEnvelope) -> bool:
        """Settle a guidance answer that arrived after its attempt stopped waiting."""

        content = envelope.msg_content
        if not isinstance(content, TaskSteering) or content.steering_type != TaskSteeringType.STATUS:
            return False
        correlation_id = envelope.msg_meta.msg_correlation_id if envelope.msg_meta else None
        if not correlation_id:
            return False
        held = await asyncio.to_thread(self._requests.get_held_guidance, correlation_id)
        if held is None:
            record = await asyncio.to_thread(self._requests.get, correlation_id)
            # A repeated answer to settled guidance is not news for the person.
            return record is not None and record.request_kind == REQUEST_KIND_TASK_STEERING
        target = await asyncio.to_thread(self._requests.get, held.target_correlation_id)
        attempt, reject_reason, reject_error = self._verify_and_classify(
            envelope,
            held,
            self._manager.manager_id,
            target_task_id=target.active_task_id if target is not None else None,
            expected_delivery_digest=self._last_delivery_digest.get(held.correlation_id),
        )
        if attempt is None:
            self._log_ignored_answer(
                envelope,
                held,
                reason=reject_reason or GUIDANCE_REASON_PROOF_INVALID,
                error=reject_error,
            )
            return True
        self._unsigned_backoff.pop(held.correlation_id, None)
        await self._settle(held, attempt, notify=True)
        return True

    def wake(self) -> None:
        """Try held guidance again now (a request ended or a lead became available)."""

        self._wake.set()

    def lead_reported(
        self,
        status: AgentStatus,
        reported_at: datetime | None,
        source: str,
    ) -> None:
        """Presence observer: the lead's report may mean it now holds a waiting request."""

        del reported_at, source
        if status.self_id and status.self_id == self._manager.manager_id:
            self._wake.set()

    async def run(self, stop_event: asyncio.Event) -> None:
        """Retry held guidance when woken, and at least every ``retry_seconds``."""

        while not stop_event.is_set():
            try:
                await self.retry_held()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the loop keeps holding guidance
                self._logger.warning(
                    "Gateway held-guidance loop failed. event=gateway_held_guidance_loop_failed "
                    "error_type=%s",
                    type(exc).__name__,
                )
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self._settings.retry_seconds)
            except TimeoutError:
                pass
            self._wake.clear()


def _proof_binding_mismatch(
    proof: GuidanceStatusProofV1,
    content: TaskSteering,
    *,
    held: HeldGuidanceRecord,
    manager_id: str,
    target_task_id: str | None,
    expected_context_id: str,
    expected_delivery_digest: str | None,
) -> str | None:
    """Return the first field mismatch between a verified proof and the held guidance or reply."""

    if proof.agent_id != manager_id:
        return GUIDANCE_REASON_AGENT_MISMATCH
    if proof.correlation_id != held.correlation_id:
        return GUIDANCE_REASON_CORRELATION_MISMATCH
    if proof.steering_context_id != expected_context_id:
        return GUIDANCE_REASON_CONTEXT_MISMATCH
    if proof.target_task_id != target_task_id or content.target_task_id != target_task_id:
        return GUIDANCE_REASON_TARGET_TASK_MISMATCH
    if not expected_delivery_digest or proof.delivery_digest != expected_delivery_digest:
        return GUIDANCE_REASON_DELIVERY_MISMATCH
    if (
        proof.status != content.status
        or proof.status_code != content.status_code
        or proof.status_reason != content.status_reason
    ):
        return GUIDANCE_REASON_STATUS_MISMATCH
    return None


def _lead_answer_outcome(content: TaskSteering) -> GuidanceDelivery:
    if content.status == TaskSteeringStatus.ACCEPTED:
        return GuidanceDelivery.ACCEPTED
    if content.status == TaskSteeringStatus.STALE:
        if content.status_code == TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND:
            # The lead does not hold the request's task: it waits behind other
            # work, or it ended and left the lead's task list. The request's
            # final reply settles the second case.
            return GuidanceDelivery.NOT_STARTED
        if content.status_code == TaskSteeringStatusCode.TARGET_TASK_TERMINAL:
            return GuidanceDelivery.REQUEST_FINISHED
        return GuidanceDelivery.REFUSED
    if content.status in {TaskSteeringStatus.REJECTED, TaskSteeringStatus.EXPIRED}:
        return GuidanceDelivery.REFUSED
    return GuidanceDelivery.UNCONFIRMED


def _released_status(attempt: _Attempt) -> str | None:
    """The guidance row's final status, or None while the copy stays held."""

    if attempt.outcome == GuidanceDelivery.REQUEST_FINISHED:
        return GUIDANCE_STATUS_REQUEST_FINISHED
    if attempt.outcome in {GuidanceDelivery.ACCEPTED, GuidanceDelivery.REFUSED}:
        content = attempt.status_envelope.msg_content if attempt.status_envelope else None
        assert isinstance(content, TaskSteering)
        return content.status.value
    return None


def _excerpt(text: str | None, limit: int = 80) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


__all__ = [
    "GUIDANCE_ANSWER_IGNORED_EVENT",
    "GUIDANCE_MESSAGE_TYPE",
    "GUIDANCE_REASON_AGENT_MISMATCH",
    "GUIDANCE_REASON_CONTEXT_MISMATCH",
    "GUIDANCE_REASON_CORRELATION_MISMATCH",
    "GUIDANCE_REASON_DELIVERY_MISMATCH",
    "GUIDANCE_REASON_PROOF_INVALID",
    "GUIDANCE_REASON_PROOF_MISSING",
    "GUIDANCE_REASON_STATUS_MISMATCH",
    "GUIDANCE_REASON_TARGET_TASK_MISMATCH",
    "GUIDANCE_REASON_VERIFIER_MISSING",
    "GUIDANCE_REASON_WRONG_CONTENT_TYPE",
    "GUIDANCE_REASON_WRONG_SENDER",
    "GatewayThreadGuidance",
    "GatewayThreadGuidanceSettings",
    "GuidanceDelivery",
    "NO_LEAD_TEXT",
    "NOT_STARTED_TEXT",
    "REQUEST_FINISHED_TEXT",
    "UNCONFIRMED_TEXT",
    "UNVERIFIED_REFUSAL_TEXT",
]

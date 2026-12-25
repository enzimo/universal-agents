"""Guidance for a thread's running request: hold it, send it, settle it.

A thread (one session conversation) runs one request at a time, and a later
message in a busy thread is guidance for that request. Which request runs is
durable state (``RequestRecord.run_state``), so guidance reaches its request
after the person's reply wait timed out, after a gateway restart and while
the request waits for a credential form.

Each guidance message is saved before it is sent: its request row and a held
copy (``HeldGuidanceRecord``) are written with the person's message. Sending
calls signed protocol 1 ``svc.team.tasks.steer`` with ``steer_id`` equal to the
held guidance's correlation id, so sending it again is an idempotent duplicate
at ``team_services`` (``storage.operation_outcomes``). The reply settles the
held copy:

- ``ok`` (``state == "accepted"``): ``team_services`` durably recorded the
  guidance and queued signed ``task.steer`` to the lead's control queue, which
  applies it at its next safe point and forwards it to delegated subtask
  holders (``custom_agents.protocol1_control_work``);
- ``not_started`` (or timeout / unavailable): the lead does not hold the
  request's task yet (it waits behind other work) or ``team_services`` did not
  answer in time; the copy stays held and is sent again when the lead's record
  changes, when a request ends, or at least every ``retry_seconds``;
- ``request_finished``: the request ended first; the person is told and the
  message is not used. Guidance never becomes a new request: the person starts
  new work themselves (New Chat, ``/new``, or a message after the request
  finished);
- ``feature_off`` or ``not_allowed``: a signed refusal from ``team_services``
  tells the person and settles the held copy as rejected. Local format/bounds
  validation failures also settle the held copy as rejected before sending;
- unsigned ``UA-Refused`` transport headers (``TeamCommandRefused``, per
  ``contracts/messages/v1/README.md`` "Refused requests"): never treated as a
  final decision. Codes known to be temporary (``TRANSIENT_REFUSAL_CODES``:
  ``handler_failed``, ``revocations_not_current``) stay on the plain retry
  cadence without backoff, logging ``ERROR`` every
  ``transient_refusal_alert_after`` consecutive refusals and ``WARNING``
  otherwise.
  Non-transient codes (every other code, such as ``invalid_body``,
  ``not_allowed``, ``wrong_sender``, ``unsupported``, ``unknown_key``,
  ``bad_authority``, or codes added later) keep the copy held
  (``GuidanceDelivery.UNCONFIRMED``), log a warning below
  ``refusal_alert_after``, and at or above ``refusal_alert_after`` log an
  ``ERROR`` alert, enter per-message monotonic exponential backoff (so a
  persistent non-transient mismatch cannot wedge or silently hammer the retry
  loop), and tell the person once that the message hasn't reached their
  running request yet and later messages in the thread will wait until it goes
  through or the request finishes, followed by a one-line confirmation if the
  stuck message is later accepted.
  Because held guidance for a running request is delivered in write order
  (``_earlier_held``), later messages for that same running request wait behind
  an earlier held message until it is accepted or the running request finishes
  (checked before backoff so all waiting messages settle immediately when the
  request ends).
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.local_responses import GatewayLocalResponseFactory
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.ports import GatewayClock, GatewayEventOutput
from assistant_gateway.application.request_context import (
    GatewayAuthorityTokenUnavailable,
    GatewayRequestContextService,
    GatewayRequestRoute,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.response_models import GatewayResponse
from assistant_gateway.application.team_commands import (
    DEFAULT_REFUSAL_ALERT_AFTER,
    DEFAULT_TRANSIENT_REFUSAL_ALERT_AFTER,
    TRANSIENT_REFUSAL_CODES,
    GatewayTeamCommandService,
    TeamCommandRefused,
)
from ua_kernel.team_services_errors import TeamServicesUnavailable
from ua_kernel.gateway_domain.message_types import TASK_STEERING_MESSAGE_TYPE
from ua_kernel.gateway_domain.protocol1_ports import GatewayProtocol1WorkPort
from ua_kernel.gateway_domain.request_state import (
    GUIDANCE_STATUS_REQUEST_FINISHED,
    RUN_STATE_RUNNING,
    HeldGuidanceRecord,
    RequestRecord,
)
from ua_kernel.gateway_domain.repositories import SessionRepository, TranscriptRepository
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.conversation_reference_v1 import (
    ConversationReferenceV1,
    ConversationReferenceValidationError,
    encode_referenced_conversations,
)
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeView,
    KnowledgeViewValidationError,
    encode_knowledge_view,
)
from custom_messages.contracts.replied_message_v1 import (
    REPLIED_MESSAGE_AUTHOR_NAME_MAX_CHARS,
    REPLIED_MESSAGE_MAX_CHARS,
    VALID_REPLIED_MESSAGE_AUTHORS,
    RepliedMessage,
    encode_replied_message,
)
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import (
    TaskSteeringStatus,
    TaskSteeringType,
)

GUIDANCE_MESSAGE_TYPE = TASK_STEERING_MESSAGE_TYPE

ACCEPTED_TEXT = "👍"
NOT_STARTED_TEXT = (
    "Your request in this thread has not started yet. "
    "This message will be passed to it when it starts."
)
UNCONFIRMED_TEXT = (
    "Your request in this thread is still running. This message will be passed to it."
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


DEFAULT_GUIDANCE_STATUS_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class GatewayThreadGuidanceSettings:
    """Internal timing and alert thresholds for guidance delivery (not operator config knobs)."""

    retry_seconds: float = 15.0
    refusal_alert_after: int = DEFAULT_REFUSAL_ALERT_AFTER
    transient_refusal_alert_after: int = DEFAULT_TRANSIENT_REFUSAL_ALERT_AFTER
    max_refusal_backoff_seconds: float = 300.0


@dataclass
class _RefusalBackoff:
    """Per-message non-transient unsigned ``UA-Refused`` count and backoff deadline."""

    consecutive_count: int = 0
    next_retry_at: float | None = None


@dataclass
class _GuidanceLogState:
    """Per-guidance log deduplication state so unchanged retries log at DEBUG."""

    published: bool = False
    last_publish_task_id: str | None = None
    last_held_reason: str | None = None
    reason_changed_since_publish: bool = False


@dataclass(frozen=True)
class _Attempt:
    outcome: GuidanceDelivery
    target_task_id: str | None = None
    message: str | None = None
    status_value: str | None = None


@functools.lru_cache(maxsize=1)
def _tasks_steer_limits() -> tuple[int, int]:
    """Read protocol 1 ``tasks.steer`` text and attachment limits lazily so CLI gateway imports stay fast."""

    from custom_messages.wire.models import TasksSteerBody

    properties = TasksSteerBody.model_json_schema()["properties"]
    return int(properties["text"]["maxLength"]), int(properties["attachments"]["maxItems"])


def _validate_steer_payload(
    steering: TaskSteering,
) -> tuple[str | None, dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
    """Validate protocol 1 ``tasks.steer`` bounds before sending so invalid guidance settles as refused."""

    max_text_chars, max_attachments = _tasks_steer_limits()
    text = str(steering.guidance_text or "")
    if not text:
        return "Mid-turn guidance cannot be empty, so this message was not sent.", None, None, []
    if len(text) > max_text_chars:
        return (
            f"Mid-turn guidance is too long ({len(text)} characters; maximum is "
            f"{max_text_chars}), so this message was not sent.",
            None,
            None,
            [],
        )
    if len(steering.attachments) > max_attachments:
        return (
            f"Mid-turn guidance cannot include more than {max_attachments} "
            "attachments, so this message was not sent.",
            None,
            None,
            [],
        )
    encoded_replied: dict[str, Any] | None = None
    if steering.replied_message is not None:
        replied = steering.replied_message
        if replied.author not in VALID_REPLIED_MESSAGE_AUTHORS:
            return "The replied message author is not supported, so this guidance was not sent.", None, None, []
        if not replied.text or len(replied.text) > REPLIED_MESSAGE_MAX_CHARS:
            return (
                f"The replied message text exceeds the {REPLIED_MESSAGE_MAX_CHARS}-character limit, "
                "so this guidance was not sent.",
                None,
                None,
                [],
            )
        if replied.author_name and len(replied.author_name) > REPLIED_MESSAGE_AUTHOR_NAME_MAX_CHARS:
            return (
                f"The replied message author name exceeds {REPLIED_MESSAGE_AUTHOR_NAME_MAX_CHARS} characters, "
                "so this guidance was not sent.",
                None,
                None,
                [],
            )
        if replied.quoted_text and len(replied.quoted_text) > REPLIED_MESSAGE_MAX_CHARS:
            return (
                f"The quoted message text exceeds the {REPLIED_MESSAGE_MAX_CHARS}-character limit, "
                "so this guidance was not sent.",
                None,
                None,
                [],
            )
        encoded_replied = encode_replied_message(replied)
        if encoded_replied is None:
            return "The replied message could not be encoded, so this guidance was not sent.", None, None, []
        if replied.sent_at and "sent_at" not in encoded_replied:
            return "The replied message timestamp could not be read, so this guidance was not sent.", None, None, []
    encoded_view: dict[str, Any] | None = None
    if steering.knowledge_view is not None:
        try:
            encoded_view = encode_knowledge_view(steering.knowledge_view)
        except KnowledgeViewValidationError as exc:
            return f"{exc} This guidance was not sent.", None, None, []
    encoded_refs: list[dict[str, Any]] = []
    if steering.referenced_conversations:
        try:
            encoded_refs = encode_referenced_conversations(steering.referenced_conversations)
        except ConversationReferenceValidationError as exc:
            return f"{exc} This guidance was not sent.", None, None, []
    return None, encoded_replied, encoded_view, encoded_refs


class GatewayThreadGuidance:
    """Hold, send and settle guidance for each thread's running request via ``svc.team.tasks.steer``."""

    def __init__(
        self,
        *,
        settings: GatewayThreadGuidanceSettings,
        requests: GatewayRequestService,
        sessions: SessionRepository,
        manager: GatewayManagerClient,
        request_context: GatewayRequestContextService,
        local_responses: GatewayLocalResponseFactory,
        event_output: GatewayEventOutput,
        clock: GatewayClock,
        team_commands: GatewayTeamCommandService,
        protocol1_work: GatewayProtocol1WorkPort | None = None,
        before_send_steer: Callable[[str, str], Any] | None = None,
        transcripts: TranscriptRepository | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._requests = requests
        self._sessions = sessions
        self._manager = manager
        self._request_context = request_context
        self._local_responses = local_responses
        self._event_output = event_output
        self._clock = clock
        self._team_commands = team_commands
        self._protocol1_work = protocol1_work
        self._before_send_steer = before_send_steer
        self._transcripts = transcripts
        self._monotonic = monotonic
        self._logger = logger or logging.getLogger(__name__)
        self._wake = asyncio.Event()
        # One sending attempt per guidance at a time in this process.
        self._in_flight: set[str] = set()
        # Per-guidance unsigned UA-Refused backoff/alert state (cleared on signed reply or release).
        self._refusal_state: dict[str, _RefusalBackoff] = {}
        self._transient_refusal_counts: dict[str, int] = {}
        # Per-guidance memory that the person already got a stuck notice (cleared only on release or pruning).
        self._stuck_notified: set[str] = set()
        # Per-guidance publish/held log deduplication state (cleared on settle or pruning in retry_held).
        self._log_state: dict[str, _GuidanceLogState] = {}

    # Building held guidance -------------------------------------------------

    def held_record(
        self,
        *,
        correlation_id: str,
        running: RequestRecord,
        text: str,
        attachments: tuple[UserTaskAttachment, ...],
        replied_message: RepliedMessage | None,
        knowledge_view: KnowledgeView | None = None,
        referenced_conversations: tuple[ConversationReferenceV1, ...] = (),
    ) -> HeldGuidanceRecord:
        """The held copy of one message for ``running``; the caller saves it with the message."""

        steering = TaskSteering(
            steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
            conversation_id=running.conversation_id,
            guidance_text=text,
            attachments=list(attachments),
            replied_message=replied_message,
            knowledge_view=knowledge_view,
            referenced_conversations=list(referenced_conversations),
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

    def _prune_stale_state(self, active_ids: set[str]) -> None:
        keep = active_ids | self._in_flight
        for mapping in (
            self._refusal_state,
            self._transient_refusal_counts,
            self._log_state,
        ):
            for stale_id in [k for k in mapping if k not in keep]:
                mapping.pop(stale_id, None)
        self._stuck_notified.intersection_update(keep)

    async def retry_held(self) -> None:
        """Send every held message again, oldest first, and settle what it can."""

        records = await asyncio.to_thread(self._requests.held_guidance)
        self._prune_stale_state({held.correlation_id for held in records})
        for held in records:
            if held.correlation_id not in self._in_flight:
                await self._send_and_settle(held, notify=True)

    async def _send_and_settle(self, held: HeldGuidanceRecord, *, notify: bool) -> _Attempt:
        # CON-8: Hold _in_flight across BOTH _attempt and _settle so retry_held() cannot race
        # release_guidance() and emit a duplicate refusal/finished notice.
        if held.correlation_id in self._in_flight:
            return _Attempt(GuidanceDelivery.UNCONFIRMED)
        self._in_flight.add(held.correlation_id)
        try:
            attempt = await self._attempt(held)
            await self._settle(held, attempt, notify=notify)
            if notify and attempt.outcome == GuidanceDelivery.UNCONFIRMED:
                state = self._refusal_state.get(held.correlation_id)
                alert_after = max(1, int(self._settings.refusal_alert_after))
                if (
                    state is not None
                    and held.correlation_id not in self._stuck_notified
                    and state.consecutive_count >= alert_after
                ):
                    self._stuck_notified.add(held.correlation_id)
                    await self._notify(held, self._stuck_notice(held))
            return attempt
        finally:
            self._in_flight.discard(held.correlation_id)

    async def _attempt(self, held: HeldGuidanceRecord) -> _Attempt:
        if await self._earlier_held(held):
            return _Attempt(GuidanceDelivery.UNCONFIRMED)
        return await self._send_attempt(held)

    def _in_refusal_backoff(self, correlation_id: str) -> bool:
        state = self._refusal_state.get(correlation_id)
        return state is not None and state.next_retry_at is not None and self._monotonic() < state.next_retry_at

    def _record_transient_refusal(
        self,
        correlation_id: str,
        *,
        target_task_id: str | None,
        code: str,
    ) -> None:
        """Record a transient unsigned ``UA-Refused`` header without backing off."""

        count = self._transient_refusal_counts.get(correlation_id, 0) + 1
        self._transient_refusal_counts[correlation_id] = count
        alert_after = max(1, int(self._settings.transient_refusal_alert_after))
        if count % alert_after == 0:
            self._logger.error(
                "Guidance keeps receiving a transient unsigned refusal header; keeping it held on plain retry cadence. "
                "event=gateway_held_guidance_repeated_transient_refusal correlation_id=%s target_task_id=%s "
                "code=%s consecutive_refusals=%d",
                correlation_id,
                target_task_id,
                code,
                count,
            )
            return
        self._logger.warning(
            "Guidance received a transient unsigned refusal header; keeping it held. "
            "event=gateway_held_guidance_send_failed correlation_id=%s target_task_id=%s "
            "error_type=TeamCommandRefused code=%s consecutive_refusals=%d",
            correlation_id,
            target_task_id,
            code,
            count,
        )

    def _record_unsigned_refusal(
        self,
        correlation_id: str,
        *,
        target_task_id: str | None,
        code: str,
    ) -> None:
        """Record an unsigned ``UA-Refused`` header without treating it as a decision."""

        state = self._refusal_state.get(correlation_id)
        if state is None:
            state = _RefusalBackoff()
            self._refusal_state[correlation_id] = state
        state.consecutive_count += 1
        alert_after = max(1, int(self._settings.refusal_alert_after))
        if state.consecutive_count < alert_after:
            self._logger.warning(
                "Guidance received an unsigned refusal header; keeping it held. "
                "event=gateway_held_guidance_send_failed correlation_id=%s target_task_id=%s "
                "error_type=TeamCommandRefused code=%s consecutive_refusals=%d",
                correlation_id,
                target_task_id,
                code,
                state.consecutive_count,
            )
            return
        exponent = min(state.consecutive_count - alert_after + 1, 30)
        delay = min(
            max(0.0, float(self._settings.max_refusal_backoff_seconds)),
            max(0.0, float(self._settings.retry_seconds)) * (2**exponent),
        )
        state.next_retry_at = self._monotonic() + delay
        self._logger.error(
            "Guidance keeps receiving an unsigned refusal header; keeping it held and backing off. "
            "event=gateway_held_guidance_repeated_refusal correlation_id=%s target_task_id=%s "
            "code=%s consecutive_refusals=%d backoff_seconds=%.1f",
            correlation_id,
            target_task_id,
            code,
            state.consecutive_count,
            delay,
        )

    async def _send_attempt(self, held: HeldGuidanceRecord) -> _Attempt:
        target = await asyncio.to_thread(self._requests.get, held.target_correlation_id)
        if target is None or target.run_state != RUN_STATE_RUNNING:
            return _Attempt(GuidanceDelivery.REQUEST_FINISHED)
        if not target.active_task_id:
            return _Attempt(GuidanceDelivery.NOT_STARTED)
        if self._in_refusal_backoff(held.correlation_id):
            return _Attempt(GuidanceDelivery.UNCONFIRMED, target_task_id=target.active_task_id)

        session = await asyncio.to_thread(self._sessions.get_session, held.session_key)
        if session is None:
            self._logger.warning(
                "Held guidance belongs to a thread that no longer exists. "
                "event=gateway_held_guidance_session_missing correlation_id=%s session_key=%s",
                held.correlation_id,
                held.session_key,
            )
            return _Attempt(GuidanceDelivery.REQUEST_FINISHED)

        route = GatewayRequestRoute(
            channel_name=session.channel_name,
            user_id=session.user_id,
            chat_id=session.chat_id,
            thread_id=session.thread_id,
            canonical_user_id=session.owner_canonical_user_id,
        )
        person_id = str(
            session.owner_canonical_user_id
            or self._request_context.canonical_user_id(route)
            or ""
        ).strip()
        if not person_id:
            return _Attempt(
                GuidanceDelivery.REFUSED,
                target_task_id=target.active_task_id,
                message="Mid-turn guidance could not be sent without a verified person.",
                status_value=TaskSteeringStatus.REJECTED.value,
            )

        try:
            steering = TaskSteering.model_validate_json(held.steering_json)
        except (ValidationError, ValueError) as exc:
            self._logger.warning(
                "Held guidance payload is malformed; settling as refused. "
                "event=gateway_held_guidance_invalid correlation_id=%s target_task_id=%s error_type=%s",
                held.correlation_id,
                target.active_task_id,
                type(exc).__name__,
            )
            return _Attempt(
                GuidanceDelivery.REFUSED,
                target_task_id=target.active_task_id,
                message="This guidance message could not be read, so it was not sent.",
                status_value=TaskSteeringStatus.REJECTED.value,
            )

        validation_error, encoded_replied, encoded_knowledge_view, encoded_refs = _validate_steer_payload(steering)
        if validation_error is not None:
            self._logger.warning(
                "Held guidance failed protocol 1 bounds validation; settling as refused. "
                "event=gateway_held_guidance_invalid correlation_id=%s target_task_id=%s reason=%s",
                held.correlation_id,
                target.active_task_id,
                validation_error,
            )
            return _Attempt(
                GuidanceDelivery.REFUSED,
                target_task_id=target.active_task_id,
                message=validation_error,
                status_value=TaskSteeringStatus.REJECTED.value,
            )

        try:
            person_ref = await self._team_commands.resolve_person_ref(
                person_id, kind="tasks.steer"
            )
        except (TeamServicesUnavailable, GatewayAuthorityTokenUnavailable) as exc:
            self._logger.warning(
                "Held guidance could not resolve person reference yet; keeping it held. "
                "event=gateway_held_guidance_person_ref_unavailable correlation_id=%s target_task_id=%s error=%s",
                held.correlation_id,
                target.active_task_id,
                exc,
            )
            return _Attempt(GuidanceDelivery.UNCONFIRMED, target_task_id=target.active_task_id)

        wire_attachments: list[dict[str, Any]] = []
        if steering.attachments:
            if self._protocol1_work is None:
                self._logger.warning(
                    "Held guidance attachments could not be uploaded because protocol 1 work bridge is absent. "
                    "event=gateway_held_guidance_blob_bridge_missing correlation_id=%s target_task_id=%s",
                    held.correlation_id,
                    target.active_task_id,
                )
                return _Attempt(GuidanceDelivery.UNCONFIRMED, target_task_id=target.active_task_id)
            try:
                wire_attachments = await self._protocol1_work.upload_guidance_attachments(
                    steering.attachments,
                    request_id=held.correlation_id,
                    person_ref=person_ref,
                )
            except Exception as exc:  # noqa: BLE001 - keep the guidance held for retry_held()
                self._logger.warning(
                    "Held guidance attachments could not be uploaded to UA1_BLOBS; keeping guidance held. "
                    "event=gateway_held_guidance_blob_upload_failed correlation_id=%s target_task_id=%s "
                    "error_type=%s",
                    held.correlation_id,
                    target.active_task_id,
                    type(exc).__name__,
                )
                return _Attempt(GuidanceDelivery.UNCONFIRMED, target_task_id=target.active_task_id)

        body: dict[str, Any] = {
            "task_id": target.active_task_id,
            "text": str(steering.guidance_text or ""),
        }
        if wire_attachments:
            body["attachments"] = wire_attachments
        if encoded_replied is not None:
            body["replied_message"] = encoded_replied
        if encoded_knowledge_view is not None:
            body["knowledge_view"] = encoded_knowledge_view
        if encoded_refs:
            body["referenced_conversations"] = encoded_refs

        if self._before_send_steer is not None and held.conversation_id:
            # Phase 4 Step 7 R2 (C06): Withdraw open change reviews in this thread BEFORE passing
            # the person's message to tasks.steer so access.resolved(withdrawn_by_message) precedes it.
            try:
                await self._before_send_steer(held.conversation_id, person_id)
            except Exception as exc:  # noqa: BLE001 - message delivery still proceeds
                self._logger.warning(
                    "Could not withdraw open change reviews before sending thread guidance. "
                    "event=gateway_thread_guidance_change_review_withdraw_failed correlation_id=%s "
                    "conversation_id=%s error_type=%s",
                    held.correlation_id,
                    held.conversation_id,
                    type(exc).__name__,
                )

        self._log_steering_publish(
            held,
            target_correlation_id=target.correlation_id,
            target_task_id=target.active_task_id,
            steering_type=steering.steering_type.value,
            attachment_count=len(wire_attachments),
        )
        try:
            reply = await self._team_commands.request(
                "tasks.steer",
                body,
                person_id=person_id,
                request_id=held.correlation_id,
                person_ref=person_ref,
                attempts=1,
            )
        except TeamCommandRefused as exc:
            if exc.code in TRANSIENT_REFUSAL_CODES:
                self._record_transient_refusal(
                    held.correlation_id,
                    target_task_id=target.active_task_id,
                    code=exc.code,
                )
            else:
                self._record_unsigned_refusal(
                    held.correlation_id,
                    target_task_id=target.active_task_id,
                    code=exc.code,
                )
            return _Attempt(GuidanceDelivery.UNCONFIRMED, target_task_id=target.active_task_id)
        except (ValidationError, ValueError) as exc:
            self._logger.warning(
                "Guidance failed local contract validation; settling as refused. "
                "event=gateway_held_guidance_invalid correlation_id=%s target_task_id=%s error_type=%s",
                held.correlation_id,
                target.active_task_id,
                type(exc).__name__,
            )
            return _Attempt(
                GuidanceDelivery.REFUSED,
                target_task_id=target.active_task_id,
                message="This guidance message could not be sent because its content did not meet the message format limits.",
                status_value=TaskSteeringStatus.REJECTED.value,
            )
        except (
            TeamServicesUnavailable,
            GatewayAuthorityTokenUnavailable,
            TimeoutError,
        ) as exc:
            self._logger.warning(
                "Guidance could not be confirmed by team services; it stays held. "
                "event=gateway_held_guidance_send_failed correlation_id=%s error_type=%s",
                held.correlation_id,
                type(exc).__name__,
            )
            return _Attempt(GuidanceDelivery.UNCONFIRMED, target_task_id=target.active_task_id)
        except Exception as exc:  # noqa: BLE001 - the copy stays held and is sent again
            self._logger.warning(
                "Guidance could not be sent; it stays held. "
                "event=gateway_held_guidance_send_failed correlation_id=%s error_type=%s",
                held.correlation_id,
                type(exc).__name__,
            )
            return _Attempt(GuidanceDelivery.UNCONFIRMED, target_task_id=target.active_task_id)

        self._refusal_state.pop(held.correlation_id, None)
        self._transient_refusal_counts.pop(held.correlation_id, None)
        return _classify_steer_reply(reply, target_task_id=target.active_task_id)

    # Settling ---------------------------------------------------------------

    def _log_steering_publish(
        self,
        held: HeldGuidanceRecord,
        *,
        target_correlation_id: str,
        target_task_id: str,
        steering_type: str,
        attachment_count: int,
    ) -> None:
        state = self._log_state.setdefault(held.correlation_id, _GuidanceLogState())
        emit_info = (
            not state.published
            or state.last_publish_task_id != target_task_id
            or state.reason_changed_since_publish
        )
        state.published = True
        state.last_publish_task_id = target_task_id
        state.reason_changed_since_publish = False
        log_fn = self._logger.info if emit_info else self._logger.debug
        log_fn(
            "Gateway sending guidance via svc.team.tasks.steer. "
            "event=gateway_task_steering_publish correlation_id=%s target_correlation_id=%s "
            "target_task_id=%s session_key=%s steering_type=%s attachment_count=%d",
            held.correlation_id,
            target_correlation_id,
            target_task_id,
            held.session_key,
            steering_type,
            attachment_count,
        )

    def _log_guidance_held(self, held: HeldGuidanceRecord, reason: str) -> None:
        state = self._log_state.setdefault(held.correlation_id, _GuidanceLogState())
        prev_reason = state.last_held_reason
        reason_changed = prev_reason != reason
        if prev_reason is not None and reason_changed:
            state.reason_changed_since_publish = True
        state.last_held_reason = reason
        log_fn = self._logger.info if reason_changed else self._logger.debug
        log_fn(
            "Guidance stays held for its running request. event=gateway_guidance_held "
            "correlation_id=%s target_correlation_id=%s reason=%s",
            held.correlation_id,
            held.target_correlation_id,
            reason,
        )

    async def _settle(
        self,
        held: HeldGuidanceRecord,
        attempt: _Attempt,
        *,
        notify: bool,
    ) -> None:
        status = _released_status(attempt)
        if status is None:
            self._log_guidance_held(held, attempt.outcome.value)
            return
        released = await asyncio.to_thread(
            self._requests.release_guidance, held.correlation_id, status=status
        )
        self._refusal_state.pop(held.correlation_id, None)
        self._transient_refusal_counts.pop(held.correlation_id, None)
        self._log_state.pop(held.correlation_id, None)
        was_stuck_notified = held.correlation_id in self._stuck_notified
        self._stuck_notified.discard(held.correlation_id)
        if not released:
            return
        if attempt.outcome != GuidanceDelivery.ACCEPTED and self._transcripts is not None:
            try:
                await asyncio.to_thread(
                    self._transcripts.clear_transcript_message_knowledge_view_summary_by_correlation,
                    session_key=held.session_key,
                    correlation_id=held.correlation_id,
                )
            except Exception:
                self._logger.warning(
                    "Failed to clear display-only knowledge view summary on unused guidance. "
                    "event=gateway_knowledge_view_summary_clear_failed session_key=%s correlation_id=%s",
                    held.session_key,
                    held.correlation_id,
                    exc_info=True,
                )
        self._logger.info(
            "Guidance settled. event=gateway_guidance_settled correlation_id=%s "
            "target_correlation_id=%s outcome=%s status=%s",
            held.correlation_id,
            held.target_correlation_id,
            attempt.outcome.value,
            status,
        )
        if notify:
            if attempt.outcome != GuidanceDelivery.ACCEPTED:
                await self._notify(held, self._unused_notice(held, attempt))
            elif was_stuck_notified:
                await self._notify(held, self._delivered_after_stuck_notice(held))

    def _stuck_notice(self, held: HeldGuidanceRecord) -> str:
        quoted = _quoted_guidance(held)
        if quoted:
            return (
                f"Your message “{quoted}” hasn't reached your running request yet. "
                "We'll keep trying; any later messages in this thread will wait until it goes through "
                "or the request finishes."
            )
        return (
            "Your earlier message hasn't reached your running request yet. "
            "We'll keep trying; any later messages in this thread will wait until it goes through "
            "or the request finishes."
        )

    def _delivered_after_stuck_notice(self, held: HeldGuidanceRecord) -> str:
        quoted = _quoted_guidance(held)
        if quoted:
            return f"Your message “{quoted}” has now reached your request."
        return "Your earlier message has now reached your request."

    def _unused_notice(self, held: HeldGuidanceRecord, attempt: _Attempt) -> str:
        # COR-3: Guard malformed steering_json so settling corrupt rows still notifies cleanly
        # without aborting deliver() or retry_held().
        quoted = _quoted_guidance(held)
        if attempt.outcome == GuidanceDelivery.REQUEST_FINISHED:
            if quoted:
                return (
                    f"Your request in this thread finished before your message “{quoted}” "
                    "reached it, so the message was not used. Send it again to start a new request."
                )
            return (
                "Your request in this thread finished before your earlier message reached it, "
                "so the message was not used. Send it again to start a new request."
            )
        reason = str(attempt.message or "").strip()
        if quoted:
            return f"Your message “{quoted}” was not passed to your request. {reason}".strip()
        return f"Your earlier message was not passed to your request. {reason}".strip()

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
        has_view = False
        has_refs = False
        try:
            parsed_steering = TaskSteering.model_validate_json(held.steering_json)
            has_view = parsed_steering.knowledge_view is not None
            has_refs = bool(parsed_steering.referenced_conversations)
        except (ValidationError, ValueError):
            has_view = False
            has_refs = False
        accepted_outcomes = {
            GuidanceDelivery.ACCEPTED,
            GuidanceDelivery.NOT_STARTED,
            GuidanceDelivery.UNCONFIRMED,
            GuidanceDelivery.NO_LEAD,
        }
        view_sent = has_view and attempt.outcome in accepted_outcomes
        refs_sent = has_refs and attempt.outcome in accepted_outcomes
        if attempt.outcome == GuidanceDelivery.ACCEPTED:
            response = self._local_responses.create(
                text=ACCEPTED_TEXT,
                message_type=GUIDANCE_MESSAGE_TYPE,
                correlation_id=held.correlation_id,
                conversation_id=held.conversation_id,
                task_id=attempt.target_task_id,
            )
            if view_sent or refs_sent:
                return replace(
                    response,
                    knowledge_view_sent=view_sent,
                    referenced_conversations_sent=refs_sent,
                )
            return response
        if attempt.outcome == GuidanceDelivery.REFUSED:
            return self._local_responses.create(
                text=str(attempt.message or "Mid-turn guidance was not applied."),
                message_type=GUIDANCE_MESSAGE_TYPE,
                correlation_id=held.correlation_id,
                conversation_id=held.conversation_id,
                task_id=attempt.target_task_id,
            )
        text = _HELD_REPLIES.get(attempt.outcome, REQUEST_FINISHED_TEXT)
        response = self._local_responses.create(
            text=text,
            message_type=GUIDANCE_MESSAGE_TYPE,
            correlation_id=held.correlation_id,
            conversation_id=held.conversation_id,
            task_id=attempt.target_task_id,
        )
        if view_sent or refs_sent:
            return replace(
                response,
                knowledge_view_sent=view_sent,
                referenced_conversations_sent=refs_sent,
            )
        return response

    # Retries ----------------------------------------------------------------

    def wake(self) -> None:
        """Try held guidance again now (a request ended or a lead became available)."""

        self._wake.set()

    def lead_reported(self, status: AgentStatus) -> None:
        """A member's record changed (``assistant_gateway.team_view``): when it is the lead's, it may now hold a
        waiting request."""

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


def _classify_steer_reply(
    reply: dict[str, Any],
    *,
    target_task_id: str | None,
) -> _Attempt:
    outcome = str(reply.get("outcome") or "")
    message = str(reply.get("message") or "").strip() or None
    if outcome == "ok" and reply.get("state") == "accepted":
        return _Attempt(
            GuidanceDelivery.ACCEPTED,
            target_task_id=target_task_id,
            message=ACCEPTED_TEXT,
            status_value=TaskSteeringStatus.ACCEPTED.value,
        )
    if outcome == "not_started":
        return _Attempt(
            GuidanceDelivery.NOT_STARTED,
            target_task_id=target_task_id,
            message=message,
        )
    if outcome == "request_finished":
        return _Attempt(
            GuidanceDelivery.REQUEST_FINISHED,
            target_task_id=target_task_id,
            message=message,
        )
    if outcome in {"feature_off", "not_allowed"}:
        return _Attempt(
            GuidanceDelivery.REFUSED,
            target_task_id=target_task_id,
            message=message or "Mid-turn guidance was not applied.",
            status_value=TaskSteeringStatus.REJECTED.value,
        )
    return _Attempt(
        GuidanceDelivery.UNCONFIRMED,
        target_task_id=target_task_id,
        message=message,
    )


def _released_status(attempt: _Attempt) -> str | None:
    """The guidance row's final status, or None while the copy stays held."""

    if attempt.outcome == GuidanceDelivery.REQUEST_FINISHED:
        return GUIDANCE_STATUS_REQUEST_FINISHED
    if attempt.outcome == GuidanceDelivery.ACCEPTED:
        return attempt.status_value or TaskSteeringStatus.ACCEPTED.value
    if attempt.outcome == GuidanceDelivery.REFUSED:
        return attempt.status_value or TaskSteeringStatus.REJECTED.value
    return None


def _excerpt(text: str | None, limit: int = 80) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _quoted_guidance(held: HeldGuidanceRecord) -> str | None:
    try:
        return _excerpt(TaskSteering.model_validate_json(held.steering_json).guidance_text)
    except (ValidationError, ValueError):
        return None


__all__ = [
    "ACCEPTED_TEXT",
    "DEFAULT_GUIDANCE_STATUS_TIMEOUT_SECONDS",
    "GUIDANCE_MESSAGE_TYPE",
    "GatewayThreadGuidance",
    "GatewayThreadGuidanceSettings",
    "GuidanceDelivery",
    "NO_LEAD_TEXT",
    "NOT_STARTED_TEXT",
    "REQUEST_FINISHED_TEXT",
    "UNCONFIRMED_TEXT",
]

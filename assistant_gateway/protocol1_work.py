"""Gateway-side protocol 1 durable work bridge (task.request outbox + edge-queue task.result receiver).

This module translates between the gateway's application state (sessions, requests,
scheduled targets, and ``GatewayManagerClient``) and protocol 1 durable frames:

- **Outbound ``task.request``:** carries only the gateway-signed root-task authority
  token, ``work.delivery_ref`` (opaque ``dr_`` token), ``work.delivery_mode``,
  ``work.reply_to = {"target": "edge", "id": <edge>}``, ``work.conversation_id``,
  ``work.follows_task_id``, ``work.time_zone``, and ``work.parallel_thread``. No chat
  fields (``session_key``, ``channel_name``, ``user_id``, ``chat_id``, ``thread_id``,
  ``original_message_id``) ever leave the gateway.
- **Lead-change resends (#164):** each dispatch calls ``Protocol1DurableOutbox.enqueue_and_publish``,
  which generates a fresh ``message_id`` and therefore a distinct contract ``idempotency_key``
  (``[/body/task_id, /message_id]``) addressed to ``work.agent.<manager_id>``, while retries of
  the same dispatch republish the exact saved bytes unchanged.
- **Inbound ``task.result`` on ``UA1_EDGE_WORK_<team>``:** verified by
  ``Protocol1DurableReceiver`` bound to ``edge~<team>~<edge>``. The gateway resolves
  ``body.delivery_ref`` strictly from its own ``gateway_requests``,
  ``gateway_scheduled_targets``, and ``gateway_sessions`` (``GatewayDeliveryProjection``).
  An unknown reference or person mismatch is logged and refused with ``delivery.refused``,
  never guessed or sent to a default session. Verified results feed directly into
  ``GatewayManagerClient.handle_response``, keeping ``response_channel``,
  ``ReplyLeftovers`` (setup-incident fix 1), late interactive replies, quiet hours,
  deferred deliveries, and scheduled deliveries unchanged.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from assistant_gateway.application.delivery_projection import (
    DeliveryPersonMismatch,
    GatewayDeliveryProjection,
    ResolvedProtocol1Delivery,
    UnknownDeliveryRefError,
)
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.request_service import GatewayRequestService
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import (
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, VerifiedFrame
from custom_messages.wire.queues import edge_consumer
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.durable_outbox import (
    Protocol1DurableOutbox,
    PublishAttemptResult,
    jetstream_for_host,
)
from custom_transport.protocol1.durable_receiver import (
    DeliveryRefused,
    DurableConsumerSpec,
    DurableDelivery,
    Protocol1DurableReceiver,
)
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import utc_now
from custom_transport.protocol1.contract_files import transport as contract_transport
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus

_LOGGER = logging.getLogger(__name__)

# Valid protocol 1 work_context.delivery_mode enum values (common.schema.json).
PROTOCOL1_DELIVERY_MODES = frozenset(
    {
        "interactive",
        "cron",
        "deferred",
        "heartbeat",
        "memory_review",
        "internal_improvement",
        "knowledge_curation",
    }
)


def _encode_replied_message(replied: RepliedMessage) -> dict[str, Any]:
    encoded: dict[str, Any] = {
        "author": replied.author,
        "text": replied.text,
        "shortened": bool(replied.shortened),
    }
    if replied.author_name:
        encoded["author_name"] = replied.author_name
    if replied.quoted_text:
        encoded["quoted_text"] = replied.quoted_text
    if replied.sent_at:
        parsed = datetime.fromisoformat(replied.sent_at.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        encoded["sent_at"] = format_timestamp(parsed.astimezone(timezone.utc))
    return encoded


def build_task_request_body(
    *,
    task_id: str,
    instructions: str,
    delivery_ref: str,
    reply_edge: str,
    delivery_mode: str = DELIVERY_MODE_INTERACTIVE,
    conversation_id: Optional[str] = None,
    follows_task_id: Optional[str] = None,
    time_zone: Optional[str] = None,
    parallel_thread: bool = False,
    topology: str = "hub_and_spoke",
    replied_message: Optional[RepliedMessage] = None,
    attachments: Sequence[Mapping[str, Any]] = (),
    root_request_blob: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a protocol 1 ``task.request`` body for a person's request (no chat fields)."""

    if not delivery_ref or not delivery_ref.strip():
        raise ValueError("task.request requires a non-empty opaque delivery_ref")
    if not reply_edge or not reply_edge.strip():
        raise ValueError("task.request requires a non-empty reply_edge id")
    normalized_mode = str(delivery_mode or DELIVERY_MODE_INTERACTIVE).strip().lower()
    if normalized_mode not in PROTOCOL1_DELIVERY_MODES:
        raise ValueError(f"Unsupported protocol 1 delivery_mode {delivery_mode!r}")

    work: dict[str, Any] = {
        "origin": "person_request",
        "reply_to": {"target": "edge", "id": reply_edge},
        "root_task_id": task_id,
        "delivery_ref": delivery_ref,
        "delivery_mode": normalized_mode,
        "topology": topology,
    }
    if conversation_id:
        work["conversation_id"] = conversation_id
    if follows_task_id:
        work["follows_task_id"] = follows_task_id
    if time_zone:
        work["time_zone"] = time_zone
    if parallel_thread:
        work["parallel_thread"] = True
    if root_request_blob is not None:
        work["root_request"] = dict(root_request_blob)

    body: dict[str, Any] = {
        "task_id": task_id,
        "work": work,
        "instructions": instructions,
    }
    if replied_message is not None:
        body["replied_message"] = _encode_replied_message(replied_message)
    if attachments:
        body["attachments"] = [dict(item) for item in attachments]
    return body


def _extract_answer_text(answer: Mapping[str, Any]) -> str:
    form = str(answer.get("form") or "")
    if form == "text":
        return str(answer.get("text") or "")
    note = str(answer.get("note") or "").strip()
    if note:
        return note
    return ""


def _render_failure_message(failure: Mapping[str, Any]) -> str:
    message = str(failure.get("message") or "").strip()
    if message:
        return message
    category = str(failure.get("category") or "error")
    if category == "provider_limited":
        return "The model provider is temporarily rate-limited or unavailable. Please try again shortly."
    if category == "deadline_reached":
        return "The request reached its deadline before finishing."
    if category == "budget_exhausted":
        return "The request stopped because it reached its execution budget."
    if category == "not_allowed":
        return "This request could not be completed because the required access was not allowed."
    if category == "worker_lost":
        return "The worker handling this task stopped before completing it."
    return "The task failed before producing an answer."


def _render_completed(outcome: Mapping[str, Any], summary: str) -> tuple[str, ProgressState, Optional[str]]:
    answer = outcome.get("answer")
    text = _extract_answer_text(answer) if isinstance(answer, Mapping) else ""
    return text or summary, ProgressState.COMPLETED, None


def _render_partial(outcome: Mapping[str, Any], summary: str) -> tuple[str, ProgressState, Optional[str]]:
    answer = outcome.get("answer")
    text = _extract_answer_text(answer) if isinstance(answer, Mapping) else ""
    missing = str(outcome.get("missing") or "").strip()
    if text and missing:
        return f"{text}\n\n(Incomplete: {missing})", ProgressState.PARTIAL, None
    return text or missing or summary, ProgressState.PARTIAL, None


def _render_failed(outcome: Mapping[str, Any], summary: str) -> tuple[str, ProgressState, Optional[str]]:
    failure = outcome.get("failure")
    err = _render_failure_message(failure) if isinstance(failure, Mapping) else (summary or "Task failed.")
    return err, ProgressState.FAILED, err


def _render_cancelled(outcome: Mapping[str, Any], summary: str) -> tuple[str, ProgressState, Optional[str]]:
    reason = str(outcome.get("reason") or "stopped")
    return summary or f"Task was cancelled ({reason}).", ProgressState.CANCELLED, None


def _render_paused(outcome: Mapping[str, Any], summary: str) -> tuple[str, ProgressState, Optional[str]]:
    detail = str(outcome.get("detail") or "").strip()
    trigger = str(outcome.get("trigger") or "paused")
    return detail or summary or f"Task paused ({trigger}).", ProgressState.PAUSED, None


def _render_yielded(outcome: Mapping[str, Any], summary: str) -> tuple[str, ProgressState, Optional[str]]:
    reason = str(outcome.get("reason") or "").strip()
    return reason or summary or "Task yielded.", ProgressState.PAUSED, None


def _render_rejected(outcome: Mapping[str, Any], summary: str) -> tuple[str, ProgressState, Optional[str]]:
    detail = str(outcome.get("detail") or "").strip()
    reason = str(outcome.get("reason") or "not_allowed")
    err = detail or summary or f"Task was rejected ({reason})."
    return err, ProgressState.FAILED, err


_OUTCOME_RENDERERS: Mapping[str, Callable[[Mapping[str, Any], str], tuple[str, ProgressState, Optional[str]]]] = {
    "completed": _render_completed,
    "partial": _render_partial,
    "failed": _render_failed,
    "cancelled": _render_cancelled,
    "paused": _render_paused,
    "yielded": _render_yielded,
    "rejected": _render_rejected,
}


def render_task_result_outcome(body: Mapping[str, Any]) -> tuple[str, ProgressState, Optional[str]]:
    """Map protocol 1 ``task.result.outcome`` to ``(rendered_text, progress_state, error)``."""

    outcome = body.get("outcome")
    if not isinstance(outcome, Mapping):
        return "", ProgressState.FAILED, "Task result had no outcome."
    state = str(outcome.get("state") or "")
    summary = str(body.get("summary") or "").strip()
    renderer = _OUTCOME_RENDERERS.get(state)
    if renderer is None:
        return summary, ProgressState.FAILED, f"Unknown task outcome state {state!r}."
    return renderer(outcome, summary)


# Request kinds originating from timers/schedules/background triggers (parity row 12 / C26).
_TIMER_REQUEST_KINDS = frozenset(
    {
        "cron",
        "heartbeat",
        "automation",
        "deferred",
        "memory_review",
        "internal_improvement",
        "knowledge_curation",
        "autonomous",
    }
)
_MAX_UNRECORDED_DELIVERIES = 1024


def _resolve_envelope_origin(resolved: ResolvedProtocol1Delivery) -> tuple[RequesterType, str]:
    """Derive ``(requester_type, delivery_mode)`` strictly from gateway records (C26)."""

    if resolved.request_record is not None:
        kind = str(resolved.request_record.request_kind or "").strip().lower()
        if kind in _TIMER_REQUEST_KINDS:
            return RequesterType.TIMER_REQUESTER, kind
        return RequesterType.USER_REQUESTER, DELIVERY_MODE_INTERACTIVE
    if resolved.scheduled_job_id:
        return RequesterType.TIMER_REQUESTER, "cron"
    return RequesterType.AGENT_REQUESTER, "autonomous"


def decode_task_result_envelope(
    verified: VerifiedFrame,
    *,
    resolved: ResolvedProtocol1Delivery,
    answer_text_override: Optional[str] = None,
) -> MessageEnvelope:
    """Translate a verified protocol 1 ``task.result`` frame into a gateway-internal ``MessageEnvelope``.

    Every chat field on the returned ``GatewayContext`` comes strictly from ``resolved.session``
    and ``resolved.request_record`` on the gateway side, never from the wire frame.
    ``requester_type`` and ``delivery_mode`` also come strictly from gateway records (C26).
    """

    body = verified.raw.get("body")
    if not isinstance(body, Mapping):
        raise ValueError("task.result frame body must be a mapping")
    task_id = str(body["task_id"])
    rendered_text, progress_state, error_text = render_task_result_outcome(body)
    if answer_text_override is not None:
        rendered_text = answer_text_override

    issued_at_iso = str(verified.raw.get("issued_at") or format_timestamp(utc_now()))
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(progress_state, issued_at_iso)],
        answer=TaskAnswer(answer=rendered_text) if rendered_text else None,
        errors=[error_text] if error_text else None,
    )
    session = resolved.session
    requester_type, delivery_mode = _resolve_envelope_origin(resolved)
    gateway_context = GatewayContext(
        session_key=session.session_key,
        delivery_ref=resolved.delivery_ref,
        channel_name=session.channel_name,
        user_id=session.user_id,
        canonical_user_id=resolved.owner_canonical_user_id,
        chat_id=session.chat_id,
        thread_id=session.thread_id,
        delivery_mode=delivery_mode,
        scheduled_job_id=resolved.scheduled_job_id,
        original_message_id=resolved.original_message_id,
    )
    issuer_agent = verified.frame.issuer.agent
    sender_id = issuer_agent if isinstance(issuer_agent, str) and issuer_agent else verified.frame.issuer.runtime
    return MessageEnvelope(
        msg_content=task,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=resolved.session_key,
            agent_signature="",
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            msg_correlation_id=resolved.correlation_id,
            conversation_id=resolved.conversation_id,
            requester_type=requester_type,
            is_response_requested=False,
            gateway_context=gateway_context,
        ),
    )


@dataclass(frozen=True)
class GatewayTaskRequestDispatch:
    """Inputs for one protocol 1 ``task.request`` dispatch from the gateway to the team lead."""

    task_id: str
    manager_id: str
    instructions: str
    delivery_ref: str
    person_ref: str
    request_id: str
    correlation_id: str
    delivery_mode: str = DELIVERY_MODE_INTERACTIVE
    conversation_id: Optional[str] = None
    follows_task_id: Optional[str] = None
    time_zone: Optional[str] = None
    parallel_thread: bool = False
    replied_message: Optional[RepliedMessage] = None
    attachments: Sequence[Mapping[str, Any]] = ()
    reply_edge: Optional[str] = None
    root_request_blob: Optional[Mapping[str, Any]] = None


class GatewayProtocol1WorkBridge:
    """Own protocol 1 durable ``task.request`` sending and ``edge~<team>~<edge>`` receiving."""

    def __init__(
        self,
        *,
        team_id: str,
        edge_ids: Sequence[str],
        outbox: Protocol1DurableOutbox,
        replay_ledger: Protocol1ReplayLedger,
        projection: GatewayDeliveryProjection,
        requests: GatewayRequestService,
        manager_client: GatewayManagerClient,
        identity_provider: Callable[[], HostIdentity],
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        if not edge_ids:
            raise ValueError("GatewayProtocol1WorkBridge requires at least one configured edge id")
        self.team_id = team_id
        self.edge_ids = tuple(edge_ids)
        self._outbox = outbox
        self._replay_ledger = replay_ledger
        self._projection = projection
        self._requests = requests
        self._manager_client = manager_client
        self._identity_provider = identity_provider
        self._clock = clock
        self._logger = logger
        # Keys of frames whose chat delivery already succeeded while the subsequent
        # replay-ledger write failed, so redeliveries never send a duplicate reply (C27).
        self._delivered_unrecorded: dict[tuple[str, str, str, int, str], None] = {}

    @property
    def primary_edge(self) -> str:
        return self.edge_ids[0]

    async def send_task_request(self, dispatch: GatewayTaskRequestDispatch) -> PublishAttemptResult:
        """Sign and enqueue a protocol 1 ``task.request`` (copy-first) and publish to ``manager_id``.

        Resending to a new lead after a lead change (#164) produces a fresh ``message_id`` and
        distinct ``idempotency_key`` so neither JetStream nor the new lead drops it as a duplicate.
        """

        identity = self._identity_provider()
        reply_edge = dispatch.reply_edge or self.primary_edge
        if reply_edge not in self.edge_ids:
            raise ValueError(
                f"reply_edge {reply_edge!r} is not owned by this gateway's edges {self.edge_ids!r}"
            )
        body = build_task_request_body(
            task_id=dispatch.task_id,
            instructions=dispatch.instructions,
            delivery_ref=dispatch.delivery_ref,
            reply_edge=reply_edge,
            delivery_mode=dispatch.delivery_mode,
            conversation_id=dispatch.conversation_id,
            follows_task_id=dispatch.follows_task_id,
            time_zone=dispatch.time_zone,
            parallel_thread=dispatch.parallel_thread,
            replied_message=dispatch.replied_message,
            attachments=dispatch.attachments,
            root_request_blob=dispatch.root_request_blob,
        )
        authority = root_task_token(
            identity,
            team=self.team_id,
            person_ref=dispatch.person_ref,
            root_task_id=dispatch.task_id,
            request_id=dispatch.request_id,
            issued=self._clock(),
        )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "agent",
            "id": dispatch.manager_id,
        }
        return await self._outbox.enqueue_and_publish(
            kind="task.request",
            team=self.team_id,
            body=body,
            audience=audience,
            authority=authority,
            correlation={
                "correlation_id": dispatch.correlation_id,
                "task_id": dispatch.task_id,
                "manager_id": dispatch.manager_id,
                "reply_edge": reply_edge,
            },
        )

    async def handle_edge_delivery(self, delivery: DurableDelivery) -> ReplayStatus:
        """Admit one verified protocol 1 frame from ``UA1_EDGE_WORK_<team>``."""

        kind = delivery.verified.frame.kind
        if kind == "task.result":
            return await self._handle_task_result(delivery)
        self._logger.warning(
            "Gateway edge receiver refused unsupported protocol 1 kind on this step. "
            "event=gateway_edge_unsupported_kind kind=%s message_id=%s",
            kind,
            delivery.verified.frame.message_id,
        )
        raise DeliveryRefused("edge_not_allowed")

    @staticmethod
    def _delivery_key(delivery: DurableDelivery) -> tuple[str, str, str, int, str]:
        admission = delivery.admission
        return (
            admission.receiver_scope,
            admission.installation,
            admission.runtime,
            admission.membership_epoch,
            admission.message_id,
        )

    def _record_delivered_replay(
        self,
        delivery: DurableDelivery,
        *,
        task_id: str,
        delivery_ref: Optional[str],
    ) -> ReplayStatus:
        """Persist replay after successful user delivery; never trigger redelivery spam on write failure (C27)."""

        key = self._delivery_key(delivery)
        try:
            status = self._replay_ledger.record_standalone(delivery.admission)
        except Exception as exc:  # noqa: BLE001 - user delivery already succeeded; log and ack
            if len(self._delivered_unrecorded) >= _MAX_UNRECORDED_DELIVERIES:
                oldest = next(iter(self._delivered_unrecorded))
                self._delivered_unrecorded.pop(oldest, None)
            self._delivered_unrecorded[key] = None
            self._logger.error(
                "Gateway delivered protocol 1 task.result but failed to write its replay record; "
                "acknowledging to prevent duplicate delivery to the person. "
                "event=gateway_task_result_replay_write_failed task_id=%s message_id=%s delivery_ref=%s error=%s",
                task_id or "-",
                delivery.verified.frame.message_id,
                delivery_ref or "-",
                exc,
            )
            return ReplayStatus.NEW
        self._delivered_unrecorded.pop(key, None)
        return status

    async def _handle_task_result(self, delivery: DurableDelivery) -> ReplayStatus:
        verified = delivery.verified
        body = verified.raw.get("body")
        if not isinstance(body, Mapping):
            raise DeliveryRefused("task_unknown")
        task_id = str(body.get("task_id") or "")
        raw_delivery_ref = body.get("delivery_ref")
        delivery_ref = str(raw_delivery_ref) if isinstance(raw_delivery_ref, str) and raw_delivery_ref else None
        key = self._delivery_key(delivery)
        if key in self._delivered_unrecorded:
            return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

        conversation_id = body.get("conversation_id")
        request_record = self._requests.get_by_task_id(task_id) if task_id else None
        try:
            resolved = self._projection.resolve_protocol1_delivery(
                delivery_ref=delivery_ref,
                task_id=task_id or None,
                conversation_id=(
                    str(conversation_id) if isinstance(conversation_id, str) and conversation_id else None
                ),
                request_record=request_record,
                message_id=verified.frame.message_id,
            )
        except (UnknownDeliveryRefError, DeliveryPersonMismatch) as exc:
            self._logger.warning(
                "Gateway refused protocol 1 task.result because its delivery reference could not be resolved safely. "
                "event=gateway_task_result_delivery_refused task_id=%s message_id=%s delivery_ref=%s error=%s",
                task_id or "-",
                verified.frame.message_id,
                delivery_ref or "-",
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc

        envelope = decode_task_result_envelope(verified, resolved=resolved)
        await self._manager_client.handle_response(envelope)
        return self._record_delivered_replay(delivery, task_id=task_id, delivery_ref=delivery_ref)

    def build_edge_receivers(
        self,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
    ) -> tuple[Protocol1DurableReceiver, ...]:
        """Build one ``Protocol1DurableReceiver`` per configured gateway edge on ``UA1_EDGE_WORK_<team>``."""

        transport = contract_transport()
        receivers: list[Protocol1DurableReceiver] = []
        for edge_id in self.edge_ids:
            qc = edge_consumer(transport, self.team_id, edge_id)
            spec = DurableConsumerSpec.from_queue_consumer(
                qc,
                name=f"p1:edge:{self.team_id}:{edge_id}",
            )
            receivers.append(
                Protocol1DurableReceiver(
                    spec=spec,
                    js=js,
                    live=live,
                    receiver=Receiver(installation, self.team_id, "edge", edge_id, runtime_id),
                    handler=self.handle_edge_delivery,
                    replay_ledger=self._replay_ledger,
                    dead_letter_setter=dead_letter_setter,
                    outbox=self._outbox,
                    logger=self._logger,
                )
            )
        return tuple(receivers)

    async def run(self, host: Any, stop: asyncio.Event) -> None:
        """Start all configured edge receivers and the outbox drainer until ``stop`` is set."""

        assert host.live is not None
        js = jetstream_for_host(host)
        receivers = self.build_edge_receivers(
            js=js,
            live=host.live,
            dead_letter_setter=DeadLetterSetter(host.live),
            installation=host.identity.installation,
            runtime_id=host.identity.runtime,
        )
        for receiver in receivers:
            await receiver.start()
        drain_task = asyncio.create_task(
            self._outbox.run_drainer(stop),
            name=f"gateway_p1_outbox_drain_{self.team_id}",
        )
        try:
            await stop.wait()
        finally:
            drain_task.cancel()
            await asyncio.gather(drain_task, return_exceptions=True)
            for receiver in receivers:
                await receiver.stop()


def create_gateway_protocol1_work_bridge(
    *,
    team_id: str,
    edge_ids: Sequence[str],
    outbox_repository: Protocol1DurableOutboxRepository,
    replay_ledger: Protocol1ReplayLedger,
    js: Any,
    owner_scope: str,
    projection: GatewayDeliveryProjection,
    requests: GatewayRequestService,
    manager_client: GatewayManagerClient,
    identity_provider: Callable[[], HostIdentity],
    partitions: Optional[int] = None,
    clock: Callable[[], datetime] = utc_now,
    logger: logging.Logger = _LOGGER,
) -> GatewayProtocol1WorkBridge:
    """Convenience constructor wiring a ``Protocol1DurableOutbox`` into ``GatewayProtocol1WorkBridge``."""

    outbox = Protocol1DurableOutbox(
        outbox_repository,
        js,
        owner_scope=owner_scope,
        identity_provider=identity_provider,
        clock=clock,
        partitions=partitions,
        logger=logger,
    )
    return GatewayProtocol1WorkBridge(
        team_id=team_id,
        edge_ids=edge_ids,
        outbox=outbox,
        replay_ledger=replay_ledger,
        projection=projection,
        requests=requests,
        manager_client=manager_client,
        identity_provider=identity_provider,
        clock=clock,
        logger=logger,
    )


__all__ = [
    "GatewayProtocol1WorkBridge",
    "GatewayTaskRequestDispatch",
    "PROTOCOL1_DELIVERY_MODES",
    "build_task_request_body",
    "create_gateway_protocol1_work_bridge",
    "decode_task_result_envelope",
    "render_task_result_outcome",
]

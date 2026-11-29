"""Agent-side protocol 1 durable work bridge (inbox/control pull, gone-lead drain, task.result outbox).

This module implements the agent side of protocol 1 durable work for step 6a:

- **Control before inbox (decision 54):** Every agent binds two pull consumers owned by
  ``InstallationAuthority`` in its partition stream ``UA1_PART_<team>~<partition>``:
  ``control~<agent>`` (always ready, ``ready=None``, started first) and ``agent~<agent>``
  (gated by the agent's local admission readiness, ``FetchPolicy.CONTINUOUS``).
- **Gone-lead consumer drain (decision 92):** When a replacement lead recovers work from a
  gone lead on the same host, it drains ``control~<old_lead>`` then ``agent~<old_lead>``
  until empty, accepting ``old_lead`` as an owned taken-over audience while signing any
  outbound ``delivery.refused`` with the live replacement lead's own session.
- **Transactional admission (C03):** Decoded ``task.request`` frames carry only opaque
  ``delivery_ref``, ``delivery_mode``, ``parallel_thread``, ``conversation_id``,
  ``follows_task_id``, ``time_zone``, ``reply_to``, and the verified ``AuthorityTokenRecord``
  (zero chat fields). Admission handlers commit domain state and the ``ReplayAdmission``
  in one transaction on ``RuntimeStateRepository``.
- **Outbound ``task.result``:** Signed once with the agent's protocol 1 session via
  ``Protocol1DurableOutbox`` (copy-first to ``work.team`` before primary ``work.edge.<edge>``),
  carrying ``delivery_ref``, ``conversation_id``, and ``outcome.custody_token = max(1, custody_version)``.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import (
    DELIVERY_MODE_INTERACTIVE,
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.frame import Receiver, VerifiedFrame
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_messages.wire.queues import QueueConsumer, agent_consumers
from custom_transport.base import FetchPolicy
from custom_transport.protocol1.contract_files import transport as contract_transport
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
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)

_LOGGER = logging.getLogger(__name__)

# Contract text bounds (contracts/messages/v1/schemas/common.schema.json).
_SHORT_TEXT_MAX = 500
_NOTE_TEXT_MAX = 2000
_LONG_TEXT_MAX = 32768

_EDGE_ROUTE_PREFIX = "edge:"
_VALID_CANCEL_REASONS = frozenset(
    {"stopped", "parent_ended", "request_closed", "conflict_not_decided", "custody_moved"}
)
_VALID_PAUSE_TRIGGERS = frozenset(
    {
        "tool_call_budget_exceeded",
        "context_budget_exceeded",
        "delegated_subtask_timeout",
        "specialist_runtime_budget_pause",
        "provider_overloaded",
    }
)
_SIMPLE_FAILURE_CATEGORIES = frozenset(
    {"admission_refused", "budget_exhausted", "deadline_reached", "not_allowed", "error"}
)


class UnknownPersonRefError(RuntimeError):
    """A verified authority token's ``person_ref`` did not match any active team person."""


@dataclass(frozen=True)
class DecodedProtocol1TaskRequest:
    """Decoded agent-side representation of a verified protocol 1 ``task.request`` frame."""

    envelope: MessageEnvelope
    task_id: str
    root_task_id: str
    origin: str
    reply_target: str
    reply_id: str
    delivery_ref: Optional[str]
    delivery_mode: str
    conversation_id: Optional[str]
    parallel_thread: bool
    person_ref: Optional[str]
    canonical_user_id: Optional[str]
    taken_over_from_agent_id: Optional[str] = None

    @property
    def reply_edge(self) -> Optional[str]:
        return self.reply_id if self.reply_target == "edge" else None


def _decode_replied_message(raw: Any) -> Optional[RepliedMessage]:
    if not isinstance(raw, Mapping):
        return None
    author = str(raw.get("author") or "")
    text = str(raw.get("text") or "")
    if not author or not text:
        return None
    return RepliedMessage(
        author=author,
        author_name=str(raw["author_name"]) if raw.get("author_name") else None,
        text=text,
        quoted_text=str(raw["quoted_text"]) if raw.get("quoted_text") else None,
        sent_at=str(raw["sent_at"]) if raw.get("sent_at") else None,
        shortened=bool(raw.get("shortened", False)),
    )


def _requester_type_for_origin(origin: str) -> RequesterType:
    if origin == "person_request":
        return RequesterType.USER_REQUESTER
    if origin in {"schedule_run", "heartbeat"}:
        return RequesterType.TIMER_REQUESTER
    return RequesterType.AGENT_REQUESTER


def _optional_str(mapping: Mapping[str, Any], key: str) -> Optional[str]:
    raw = mapping.get(key)
    return str(raw) if isinstance(raw, str) and raw else None


def _parse_work_reply_to(work: Mapping[str, Any]) -> tuple[str, str]:
    reply_to = work.get("reply_to")
    if not isinstance(reply_to, Mapping):
        raise ValueError("task.request work context must include reply_to")
    reply_target = str(reply_to.get("target") or "")
    reply_id = str(reply_to.get("id") or "")
    if not reply_target or not reply_id:
        raise ValueError("task.request work.reply_to requires target and id")
    return reply_target, reply_id


def _resolve_task_authority(
    verified: VerifiedFrame,
    *,
    task_id: str,
    person_resolver: Optional[Callable[[str], Optional[str]]],
) -> tuple[Optional[AuthorityTokenRecord], Optional[str], Optional[str]]:
    raw_authority = verified.raw.get("authority")
    task_context = (
        AuthorityTokenRecord.model_validate(raw_authority)
        if isinstance(raw_authority, Mapping)
        else None
    )
    if verified.authority is None or not verified.authority.token.person:
        return task_context, None, None
    person_ref = str(verified.authority.token.person)
    if person_resolver is None:
        return task_context, person_ref, None
    canonical_user_id = person_resolver(person_ref)
    if not canonical_user_id:
        raise UnknownPersonRefError(f"Unknown person_ref {person_ref!r} on task {task_id!r}")
    return task_context, person_ref, canonical_user_id


def decode_task_request_envelope(
    verified: VerifiedFrame,
    *,
    receiver_agent_id: str,
    person_resolver: Optional[Callable[[str], Optional[str]]] = None,
    taken_over_from_agent_id: Optional[str] = None,
) -> DecodedProtocol1TaskRequest:
    """Translate a verified protocol 1 ``task.request`` into an agent-internal ``MessageEnvelope``.

    Zero chat fields (``session_key``, ``channel_name``, ``user_id``, ``chat_id``,
    ``thread_id``, ``original_message_id``) are populated on ``GatewayContext``.
    ``canonical_user_id`` is derived strictly from the verified authority token's
    ``person`` reference via ``person_resolver``.
    """

    body = verified.raw.get("body")
    if not isinstance(body, Mapping):
        raise ValueError("task.request frame body must be a mapping")
    work = body.get("work")
    if not isinstance(work, Mapping):
        raise ValueError("task.request body must include work context")

    task_id = str(body["task_id"])
    instructions = str(body["instructions"])
    origin = str(work.get("origin") or "person_request")
    root_task_id = str(work.get("root_task_id") or task_id)
    reply_target, reply_id = _parse_work_reply_to(work)
    delivery_ref = _optional_str(work, "delivery_ref")
    if origin == "person_request" and (reply_target != "edge" or not delivery_ref):
        raise ValueError("person_request task.request requires reply_to.target=='edge' and delivery_ref")

    delivery_mode = str(work.get("delivery_mode") or DELIVERY_MODE_INTERACTIVE)
    conversation_id = _optional_str(work, "conversation_id")
    follows_task_id = _optional_str(work, "follows_task_id")
    time_zone = _optional_str(work, "time_zone")
    parallel_thread = bool(work.get("parallel_thread", False))
    task_context, person_ref, canonical_user_id = _resolve_task_authority(
        verified,
        task_id=task_id,
        person_resolver=person_resolver,
    )

    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement=instructions,
        replied_message=_decode_replied_message(body.get("replied_message")),
    )
    gateway_context = GatewayContext(
        delivery_ref=delivery_ref,
        delivery_mode=delivery_mode,
        parallel_thread=parallel_thread,
        task_context=task_context,
        canonical_user_id=canonical_user_id,
    )
    issuer_agent = verified.frame.issuer.agent
    sender_id = issuer_agent if isinstance(issuer_agent, str) and issuer_agent else verified.frame.issuer.runtime
    response_routing = f"{_EDGE_ROUTE_PREFIX}{reply_id}" if reply_target == "edge" else reply_id
    envelope = MessageEnvelope(
        msg_content=task,
        msg_header=MessageHeader(
            message_id=verified.frame.message_id,
            idempotency_key=verified.frame.idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=receiver_agent_id,
            response_routing_key=response_routing,
            agent_signature="",
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            conversation_id=conversation_id,
            followup_to_task_id=follows_task_id,
            request_timezone=time_zone,
            requester_type=_requester_type_for_origin(origin),
            is_response_requested=True,
            gateway_context=gateway_context,
        ),
    )
    return DecodedProtocol1TaskRequest(
        envelope=envelope,
        task_id=task_id,
        root_task_id=root_task_id,
        origin=origin,
        reply_target=reply_target,
        reply_id=reply_id,
        delivery_ref=delivery_ref,
        delivery_mode=delivery_mode,
        conversation_id=conversation_id,
        parallel_thread=parallel_thread,
        person_ref=person_ref,
        canonical_user_id=canonical_user_id,
        taken_over_from_agent_id=taken_over_from_agent_id,
    )


def _latest_progress_state(task: Task) -> ProgressState:
    if task.task_state:
        last_state = task.task_state[-1][0]
        if isinstance(last_state, ProgressState):
            return last_state
        try:
            return ProgressState(str(last_state))
        except ValueError:
            pass
    if task.errors:
        return ProgressState.FAILED
    return ProgressState.COMPLETED


def _answer_text_from_task(task: Task) -> str:
    if task.answer is None:
        return ""
    if isinstance(task.answer, str):
        return task.answer
    return str(getattr(task.answer, "answer", "") or "")


def _build_answer_object(
    *,
    text: str,
    answer_text_blob: Optional[Mapping[str, Any]] = None,
    fallback_text: str = "Completed.",
) -> dict[str, Any]:
    if answer_text_blob is not None:
        return {"form": "file", "text_file": dict(answer_text_blob)}
    resolved = text.strip() if text else ""
    if not resolved:
        resolved = fallback_text
    if len(resolved) > _LONG_TEXT_MAX:
        raise ValueError(
            f"Inline task.result answer text ({len(resolved)} chars) exceeds {_LONG_TEXT_MAX}; "
            "store oversized answers in UA1_BLOBS and pass answer_text_blob."
        )
    return {"form": "text", "text": resolved}


def _completed_outcome(
    text: str,
    custody_token: int,
    answer_text_blob: Optional[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    outcome: dict[str, Any] = {
        "state": "completed",
        "custody_token": custody_token,
        "answer": _build_answer_object(text=text, answer_text_blob=answer_text_blob),
    }
    if artifacts:
        outcome["artifacts"] = [dict(item) for item in artifacts]
    return outcome


def _partial_outcome(
    task: Task,
    text: str,
    custody_token: int,
    answer_text_blob: Optional[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    missing: Optional[str],
) -> dict[str, Any]:
    missing_text = (missing or (task.errors[0] if task.errors else "") or "Task finished partially.").strip()
    outcome: dict[str, Any] = {
        "state": "partial",
        "custody_token": custody_token,
        "answer": _build_answer_object(
            text=text,
            answer_text_blob=answer_text_blob,
            fallback_text="Partial result.",
        ),
        "missing": missing_text[:_NOTE_TEXT_MAX],
    }
    if artifacts:
        outcome["artifacts"] = [dict(item) for item in artifacts]
    return outcome


def _failed_outcome(task: Task, text: str, custody_token: int, failure_category: str) -> dict[str, Any]:
    category = failure_category if failure_category in _SIMPLE_FAILURE_CATEGORIES else "error"
    message = "; ".join(str(e) for e in (task.errors or []) if str(e).strip()) or text.strip()
    failure: dict[str, Any] = {"category": category}
    if message:
        failure["message"] = message[:_NOTE_TEXT_MAX]
    return {"state": "failed", "custody_token": custody_token, "failure": failure}


def _build_outcome(
    *,
    task: Task,
    state: ProgressState,
    custody_token: int,
    answer_text_blob: Optional[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    missing: Optional[str],
    cancel_reason: str,
    pause_trigger: str,
    pause_detail: Optional[str],
    failure_category: str,
) -> dict[str, Any]:
    text = _answer_text_from_task(task)
    if state is ProgressState.COMPLETED:
        return _completed_outcome(text, custody_token, answer_text_blob, artifacts)
    if state is ProgressState.PARTIAL:
        return _partial_outcome(task, text, custody_token, answer_text_blob, artifacts, missing)
    if state is ProgressState.CANCELLED:
        reason = cancel_reason if cancel_reason in _VALID_CANCEL_REASONS else "stopped"
        return {"state": "cancelled", "custody_token": custody_token, "reason": reason}
    if state is ProgressState.PAUSED:
        trigger = pause_trigger if pause_trigger in _VALID_PAUSE_TRIGGERS else "provider_overloaded"
        outcome: dict[str, Any] = {"state": "paused", "custody_token": custody_token, "trigger": trigger}
        detail = (pause_detail or text or "").strip()
        if detail:
            outcome["detail"] = detail[:_NOTE_TEXT_MAX]
        return outcome
    return _failed_outcome(task, text, custody_token, failure_category)


def build_task_result_body(
    *,
    task: Task,
    delivery_ref: Optional[str],
    conversation_id: Optional[str] = None,
    custody_version: int = 1,
    sequence: int = 1,
    summary: Optional[str] = None,
    answer_text_blob: Optional[Mapping[str, Any]] = None,
    artifacts: Sequence[Mapping[str, Any]] = (),
    missing: Optional[str] = None,
    cancel_reason: str = "stopped",
    pause_trigger: str = "provider_overloaded",
    pause_detail: Optional[str] = None,
    failure_category: str = "error",
    require_delivery_ref: bool = True,
) -> dict[str, Any]:
    """Build a contract-valid protocol 1 ``task.result`` body from an agent's terminal ``Task``.

    Populates ``outcome.custody_token = max(1, custody_version)`` from local custody state
    (plan section 4) and requires ``delivery_ref`` whenever sending to a gateway edge (C25).
    """

    if require_delivery_ref and (not delivery_ref or not delivery_ref.strip()):
        raise ValueError("task.result to a gateway edge requires a non-empty delivery_ref")
    custody_token = max(1, int(custody_version))
    seq = max(1, int(sequence))
    state = _latest_progress_state(task)
    outcome = _build_outcome(
        task=task,
        state=state,
        custody_token=custody_token,
        answer_text_blob=answer_text_blob,
        artifacts=artifacts,
        missing=missing,
        cancel_reason=cancel_reason,
        pause_trigger=pause_trigger,
        pause_detail=pause_detail,
        failure_category=failure_category,
    )
    body: dict[str, Any] = {
        "task_id": task.task_id,
        "sequence": seq,
        "outcome": outcome,
    }
    if delivery_ref and delivery_ref.strip():
        body["delivery_ref"] = delivery_ref.strip()
    if conversation_id and conversation_id.strip():
        body["conversation_id"] = conversation_id.strip()
    if summary and summary.strip():
        body["summary"] = summary.strip()[:_SHORT_TEXT_MAX]
    return body


TaskRequestAdmissionHandler = Callable[
    [DecodedProtocol1TaskRequest, ReplayAdmission],
    Awaitable[ReplayStatus],
]
ControlDeliveryHandler = Callable[[DurableDelivery], Awaitable[ReplayStatus]]


def _split_agent_consumers(consumers: Sequence[QueueConsumer]) -> tuple[QueueConsumer, QueueConsumer]:
    control_consumer: Optional[QueueConsumer] = None
    inbox_consumer: Optional[QueueConsumer] = None
    for qc in consumers:
        if qc.name.startswith("control~"):
            control_consumer = qc
        elif qc.name.startswith("agent~"):
            inbox_consumer = qc
    if control_consumer is None or inbox_consumer is None:
        raise ValueError(f"Expected control~ and agent~ consumers, got {[c.name for c in consumers]!r}")
    return control_consumer, inbox_consumer


class AgentProtocol1WorkBridge:
    """Own one agent's protocol 1 ``control~`` + ``agent~`` receivers, gone-lead drain, and outbox."""

    def __init__(
        self,
        *,
        team_id: str,
        agent_id: str,
        outbox: Protocol1DurableOutbox,
        replay_ledger: Protocol1ReplayLedger,
        identity_provider: Callable[[], HostIdentity],
        on_task_request: TaskRequestAdmissionHandler,
        on_control_delivery: Optional[ControlDeliveryHandler] = None,
        inbox_ready: Optional[Callable[[], bool]] = None,
        person_resolver: Optional[Callable[[str], Optional[str]]] = None,
        gone_agent_ids: Sequence[str] = (),
        partition_count_provider: Optional[Callable[[], int]] = None,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self.team_id = team_id
        self.agent_id = agent_id
        self._outbox = outbox
        self._replay_ledger = replay_ledger
        self._identity_provider = identity_provider
        self._on_task_request = on_task_request
        self._on_control_delivery = on_control_delivery
        self._inbox_ready = inbox_ready
        self._person_resolver = person_resolver
        self._gone_agent_ids = tuple(
            aid for aid in dict.fromkeys(gone_agent_ids) if aid and aid != agent_id
        )
        self._partition_count_provider = partition_count_provider
        self._clock = clock
        self._logger = logger

    def _partition_count_for(self, host: Any) -> int:
        if self._partition_count_provider is not None:
            return int(self._partition_count_provider())
        live = getattr(host, "live", None)
        trust = getattr(live, "trust", None)
        store = getattr(trust, "store", None)
        count = getattr(store, "partition_count", None)
        return int(count) if isinstance(count, int) and count >= 1 else DEFAULT_PARTITION_COUNT

    async def handle_inbox_delivery(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        """Admit one verified protocol 1 frame from ``agent~<agent>`` (or a taken-over gone lead)."""

        kind = delivery.verified.frame.kind
        if kind == "task.request":
            return await self._handle_task_request(
                delivery,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        self._logger.warning(
            "Agent inbox receiver refused unsupported protocol 1 kind on this step. "
            "event=agent_inbox_unsupported_kind agent_id=%s kind=%s message_id=%s",
            self.agent_id,
            kind,
            delivery.verified.frame.message_id,
        )
        raise DeliveryRefused("task_unknown")

    async def handle_control_delivery(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        """Admit one verified protocol 1 frame from ``control~<agent>`` (always-ready queue)."""

        if self._on_control_delivery is not None:
            return await self._on_control_delivery(delivery)
        kind = delivery.verified.frame.kind
        if kind == "delivery.refused":
            body = delivery.verified.raw.get("body")
            self._logger.warning(
                "Agent received delivery.refused on control queue. "
                "event=agent_delivery_refused_received agent_id=%s taken_over_from=%s "
                "refused_message_id=%s refused_kind=%s reason=%s task_id=%s",
                self.agent_id,
                taken_over_from_agent_id or "-",
                body.get("refused_message_id") if isinstance(body, Mapping) else "-",
                body.get("refused_kind") if isinstance(body, Mapping) else "-",
                body.get("reason") if isinstance(body, Mapping) else "-",
                body.get("task_id") if isinstance(body, Mapping) else "-",
            )
            return self._replay_ledger.record_standalone(delivery.admission)
        self._logger.warning(
            "Agent control receiver refused unsupported protocol 1 kind on this step. "
            "event=agent_control_unsupported_kind agent_id=%s kind=%s message_id=%s",
            self.agent_id,
            kind,
            delivery.verified.frame.message_id,
        )
        raise DeliveryRefused("task_unknown")

    async def _handle_task_request(
        self,
        delivery: DurableDelivery,
        *,
        taken_over_from_agent_id: Optional[str] = None,
    ) -> ReplayStatus:
        body = delivery.verified.raw.get("body")
        task_id = str(body.get("task_id") or "") if isinstance(body, Mapping) else ""
        try:
            decoded = decode_task_request_envelope(
                delivery.verified,
                receiver_agent_id=self.agent_id,
                person_resolver=self._person_resolver,
                taken_over_from_agent_id=taken_over_from_agent_id,
            )
        except (ValueError, UnknownPersonRefError) as exc:
            self._logger.warning(
                "Agent refused protocol 1 task.request because its work context or person could not be admitted. "
                "event=agent_task_request_refused agent_id=%s task_id=%s message_id=%s error=%s",
                self.agent_id,
                task_id or "-",
                delivery.verified.frame.message_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id or None) from exc
        return await self._on_task_request(decoded, delivery.admission)

    async def send_task_result(
        self,
        *,
        task: Task,
        reply_edge: str,
        delivery_ref: str,
        conversation_id: Optional[str] = None,
        custody_version: int = 1,
        sequence: int = 1,
        summary: Optional[str] = None,
        answer_text_blob: Optional[Mapping[str, Any]] = None,
        artifacts: Sequence[Mapping[str, Any]] = (),
        missing: Optional[str] = None,
        cancel_reason: str = "stopped",
        pause_trigger: str = "provider_overloaded",
        pause_detail: Optional[str] = None,
        failure_category: str = "error",
    ) -> PublishAttemptResult:
        """Sign once with this agent's session, enqueue (copy-first to ``work.team``), and publish ``task.result``."""

        if not reply_edge or not reply_edge.strip():
            raise ValueError("send_task_result requires a non-empty reply_edge")
        identity = self._identity_provider()
        body = build_task_result_body(
            task=task,
            delivery_ref=delivery_ref,
            conversation_id=conversation_id,
            custody_version=custody_version,
            sequence=sequence,
            summary=summary,
            answer_text_blob=answer_text_blob,
            artifacts=artifacts,
            missing=missing,
            cancel_reason=cancel_reason,
            pause_trigger=pause_trigger,
            pause_detail=pause_detail,
            failure_category=failure_category,
            require_delivery_ref=True,
        )
        audience = {
            "installation": identity.installation,
            "team": self.team_id,
            "target": "edge",
            "id": reply_edge.strip(),
        }
        return await self._outbox.enqueue_and_publish(
            kind="task.result",
            team=self.team_id,
            body=body,
            audience=audience,
            agent=self.agent_id,
            correlation={
                "task_id": task.task_id,
                "agent_id": self.agent_id,
                "reply_edge": reply_edge.strip(),
            },
        )

    def _build_pair(
        self,
        *,
        target_agent_id: str,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        partition_count: int,
        taken_over: bool,
    ) -> tuple[Protocol1DurableReceiver, Protocol1DurableReceiver]:
        transport = contract_transport()
        control_qc, inbox_qc = _split_agent_consumers(
            agent_consumers(transport, self.team_id, target_agent_id, partition_count)
        )
        receiver = Receiver(installation, self.team_id, "agent", target_agent_id, runtime_id)
        taken_over_from = target_agent_id if taken_over else None

        async def _control_handler(delivery: DurableDelivery) -> ReplayStatus:
            return await self.handle_control_delivery(
                delivery,
                taken_over_from_agent_id=taken_over_from,
            )

        async def _inbox_handler(delivery: DurableDelivery) -> ReplayStatus:
            return await self.handle_inbox_delivery(
                delivery,
                taken_over_from_agent_id=taken_over_from,
            )

        # Decision 54: control is always ready (ready=None); inbox is gated by local admission readiness.
        control_spec = DurableConsumerSpec.from_queue_consumer(
            control_qc,
            name=f"p1:control:{self.team_id}:{target_agent_id}",
            policy=FetchPolicy.CONTINUOUS,
            ready=None,
        )
        inbox_spec = DurableConsumerSpec.from_queue_consumer(
            inbox_qc,
            name=f"p1:inbox:{self.team_id}:{target_agent_id}",
            policy=FetchPolicy.CONTINUOUS,
            ready=None if taken_over else self._inbox_ready,
        )
        control_rx = Protocol1DurableReceiver(
            spec=control_spec,
            js=js,
            live=live,
            receiver=receiver,
            handler=_control_handler,
            replay_ledger=self._replay_ledger,
            dead_letter_setter=dead_letter_setter,
            outbox=self._outbox,
            signer_agent_id=self.agent_id,
            logger=self._logger,
        )
        inbox_rx = Protocol1DurableReceiver(
            spec=inbox_spec,
            js=js,
            live=live,
            receiver=receiver,
            handler=_inbox_handler,
            replay_ledger=self._replay_ledger,
            dead_letter_setter=dead_letter_setter,
            outbox=self._outbox,
            signer_agent_id=self.agent_id,
            logger=self._logger,
        )
        return control_rx, inbox_rx

    def build_receivers(
        self,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        partition_count: int = DEFAULT_PARTITION_COUNT,
    ) -> tuple[Protocol1DurableReceiver, Protocol1DurableReceiver]:
        """Build ``(control_receiver, inbox_receiver)`` for this agent (decision 54)."""

        return self._build_pair(
            target_agent_id=self.agent_id,
            js=js,
            live=live,
            dead_letter_setter=dead_letter_setter,
            installation=installation,
            runtime_id=runtime_id,
            partition_count=partition_count,
            taken_over=False,
        )

    async def drain_gone_agent_consumers(
        self,
        old_agent_id: str,
        *,
        js: Any,
        live: Any,
        dead_letter_setter: DeadLetterSetter,
        installation: str,
        runtime_id: str,
        partition_count: int = DEFAULT_PARTITION_COUNT,
        batch: int = 10,
        timeout: float = 0.25,
    ) -> tuple[int, int]:
        """Drain a gone lead's ``control~<old>`` then ``agent~<old>`` consumers until empty (decision 92)."""

        if not old_agent_id or old_agent_id == self.agent_id:
            return 0, 0
        control_rx, inbox_rx = self._build_pair(
            target_agent_id=old_agent_id,
            js=js,
            live=live,
            dead_letter_setter=dead_letter_setter,
            installation=installation,
            runtime_id=runtime_id,
            partition_count=partition_count,
            taken_over=True,
        )
        control_drained = await control_rx.drain_until_empty(batch=batch, timeout=timeout)
        inbox_drained = await inbox_rx.drain_until_empty(batch=batch, timeout=timeout)
        self._logger.info(
            "Drained taken-over gone-agent protocol 1 consumers. "
            "event=agent_gone_lead_consumers_drained team_id=%s old_agent_id=%s new_agent_id=%s "
            "control_drained=%d inbox_drained=%d",
            self.team_id,
            old_agent_id,
            self.agent_id,
            control_drained,
            inbox_drained,
        )
        return control_drained, inbox_drained

    async def run(self, host: Any, stop: asyncio.Event) -> None:
        """Drain any gone-lead consumers, start control before inbox (decision 54), and drain outbox."""

        assert host.live is not None
        js = jetstream_for_host(host)
        setter = DeadLetterSetter(host.live)
        partition_count = self._partition_count_for(host)
        installation = host.identity.installation
        runtime_id = host.identity.runtime

        drain_task = asyncio.create_task(
            self._outbox.run_drainer(stop),
            name=f"agent_p1_outbox_drain_{self.team_id}_{self.agent_id}",
        )
        control_rx, inbox_rx = self.build_receivers(
            js=js,
            live=host.live,
            dead_letter_setter=setter,
            installation=installation,
            runtime_id=runtime_id,
            partition_count=partition_count,
        )
        started_control = False
        started_inbox = False
        try:
            for old_agent_id in self._gone_agent_ids:
                if stop.is_set():
                    break
                await self.drain_gone_agent_consumers(
                    old_agent_id,
                    js=js,
                    live=host.live,
                    dead_letter_setter=setter,
                    installation=installation,
                    runtime_id=runtime_id,
                    partition_count=partition_count,
                )
            if not stop.is_set():
                # Decision 54: start control queue before inbox queue.
                await control_rx.start()
                started_control = True
                await inbox_rx.start()
                started_inbox = True
                await stop.wait()
        finally:
            if started_inbox:
                await inbox_rx.stop()
            if started_control:
                await control_rx.stop()
            drain_task.cancel()
            await asyncio.gather(drain_task, return_exceptions=True)


def create_agent_protocol1_work_bridge(
    *,
    team_id: str,
    agent_id: str,
    outbox_repository: Protocol1DurableOutboxRepository,
    replay_ledger: Protocol1ReplayLedger,
    js: Any,
    owner_scope: str,
    identity_provider: Callable[[], HostIdentity],
    on_task_request: TaskRequestAdmissionHandler,
    on_control_delivery: Optional[ControlDeliveryHandler] = None,
    inbox_ready: Optional[Callable[[], bool]] = None,
    person_resolver: Optional[Callable[[str], Optional[str]]] = None,
    gone_agent_ids: Sequence[str] = (),
    partitions: Optional[int] = None,
    clock: Callable[[], datetime] = utc_now,
    logger: logging.Logger = _LOGGER,
) -> AgentProtocol1WorkBridge:
    """Convenience constructor wiring a ``Protocol1DurableOutbox`` into ``AgentProtocol1WorkBridge``."""

    outbox = Protocol1DurableOutbox(
        outbox_repository,
        js,
        owner_scope=owner_scope,
        identity_provider=identity_provider,
        clock=clock,
        partitions=partitions,
        logger=logger,
    )
    return AgentProtocol1WorkBridge(
        team_id=team_id,
        agent_id=agent_id,
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=identity_provider,
        on_task_request=on_task_request,
        on_control_delivery=on_control_delivery,
        inbox_ready=inbox_ready,
        person_resolver=person_resolver,
        gone_agent_ids=gone_agent_ids,
        partition_count_provider=(lambda: int(partitions)) if partitions is not None else None,
        clock=clock,
        logger=logger,
    )


__all__ = [
    "AgentProtocol1WorkBridge",
    "ControlDeliveryHandler",
    "DecodedProtocol1TaskRequest",
    "TaskRequestAdmissionHandler",
    "UnknownPersonRefError",
    "build_task_result_body",
    "create_agent_protocol1_work_bridge",
    "decode_task_request_envelope",
]

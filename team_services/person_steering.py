"""Durable person-steering hold state machine for ``team_services`` (Phase 4 Step 5, 11A.4, A6, B4).

Coordinates the full lifecycle of a person's ``tasks.steer`` command without wire changes:

- **Waiting-question passthrough (C01):** When the root request is waiting on a person's
  answer (``waits_on_requester=True``), stores the command and forwards ``task.steer``
  straight to the lead with ``holds_sent=0`` and no hold session/timer, leaving any open
  hold session intact (for example when the lead asked a question during an extension).
- **Direct-subtask hold fan-out (11A.4, C08, C13):** For normal steering, atomically
  persists the steering session + targets + outbox entries before returning ``accepted``
  with accurate ``holds_sent`` (surviving both lead and ``team_services`` restarts — B4).
  Fans out ``task.steer(action={"type": "hold"})`` ONLY to active reachable direct
  subtasks (``parent_task_id == root_task_id``) of THAT request, setting envelope
  ``lifetime_seconds`` so ``frame.expires_at`` carries ``hold_until`` (C13). Offline
  workers are tracked as ``unreachable`` without a hold frame.
- **``decisions_ahead.forward_steering_to_holders``:** When set on a subtask (or root),
  skips holding that subtask, sends ``task.steer(guidance, source="person_as_is")``
  directly to its holder, and emits ``ledger.fact(decision_ahead_used)`` to the lead.
- **Account collection & early wake:** Ingests ``task.account`` (``immediate`` and
  ``safe_point``) copies from ``work.team``; starts the lead steering turn as soon as all
  reachable held targets report ``safe_point`` OR after ``steering_account_wait_seconds``.
- **Hold expiry scanner:** Durable background loop + startup ``prepare()`` sweep that
  triggers due account waits and releases expired holds with
  ``task.steer(guidance, source="person_after_timeout")`` + ``ledger.fact(hold_timed_out)``.
- **Refusals (C02):** ``notify_refused`` tells the person ONLY when the root holder itself
  refuses its own ``tasks.steer`` delivery, never on worker subtask frames.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from custom_messages.contracts.conversation_reference_v1 import (
    ConversationReferenceValidationError,
    encode_referenced_conversations,
)
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeViewValidationError,
    encode_knowledge_view,
)
from custom_messages.contracts.routing_v1 import (
    PERSON_GUIDANCE_SOURCE,
    TIMEOUT_GUIDANCE_SOURCE,
)
from custom_messages.wire.frame import wire_dump, wire_optional
from custom_messages.wire.models import TasksSteerBody
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from default_values import AGENT_DEFAULTS
from storage.operation_outcomes import CommandOutcome
from storage.protocol1_durable_repository import DurableOutboxEntry, NewDurableOutboxEntry
from storage.team_custody_repository import (
    PersonSteerRecord,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)
from storage.team_steering_sql import (
    STEERING_STATE_COLLECTING,
    STEERING_STATE_PASSED_ON,
    STEERING_STATE_WITH_LEAD,
    SteeringSessionPlan,
    SteeringSessionRecord,
    SteeringTargetInsert,
    SteeringTargetRecord,
    TARGET_MODE_DIRECT_DECISION_AHEAD,
    TARGET_MODE_HELD,
    TARGET_MODE_UNREACHABLE,
)
from custom_messages.decisions_ahead import DECISION_FORWARD_STEERING
from team_services.decisions_ahead import (
    find_decision_ahead,
    parse_decisions_ahead,
)
from storage.ledger_facts import (
    TeamLedgerFactPublisher,
    decision_ahead_used_fact,
    hold_timed_out_fact,
    normalize_fact_id,
)
from storage.protocol1_durable_types import OperationFamily

_LOGGER = logging.getLogger(__name__)

STEER_KIND = "task.steer"
NOTIFY_KIND = "person.notify"
GUIDANCE_ACTION = "guidance"
HOLD_ACTION = "hold"
RELEASE_ACTION = "release"
EXCERPT_MAX_CHARS = 300
DEFAULT_SCAN_INTERVAL_SECONDS = 5.0

_REFUSAL_TEXT = {
    "task_closed": (
        "Your message was not added to your running request: the request finished, or stopped "
        "accepting new messages, before your message reached it."
    ),
    "not_holder": (
        "Your message was not added to your running request: another agent took the request over "
        "before your message reached it."
    ),
    "task_unknown": (
        "Your message was not added to your running request: the agent working on it could not "
        "open the message or one of its files."
    ),
    "stale_custody": (
        "Your message was not added to your running request: the request moved to another agent "
        "before your message reached it."
    ),
}
_REFUSAL_FALLBACK = "Your message was not added to your running request."
_RESEND_TEXT = "If it still matters, send it again as a new message."
_NOTICE_NOTE = "Your message did not reach your running request."


def guidance_excerpt(text: str) -> str:
    """The short excerpt of a guidance's text kept for a refusal notice."""

    collapsed = " ".join(str(text or "").split()).strip()
    if len(collapsed) <= EXCERPT_MAX_CHARS:
        return collapsed
    return collapsed[: EXCERPT_MAX_CHARS - 1] + "…"


def refusal_notice_id(steer_id: str) -> str:
    """The person notice's id for a refused guidance: one per guidance, stable across repeats."""

    digest = hashlib.sha256(f"steer_refused\0{steer_id}".encode("utf-8")).hexdigest()[:32]
    return f"steer_refused:{digest}"


def refusal_notice_text(reason: str, excerpt: str) -> str:
    lead = _REFUSAL_TEXT.get(reason, _REFUSAL_FALLBACK)
    return f"{lead} {_RESEND_TEXT}\n\nYour message: \u201c{excerpt}\u201d"


def hold_steer_id(person_steering_id: str, task_id: str) -> str:
    """Deterministic contract-valid ``steer_id`` for an initial subtask ``task.steer(hold)``."""

    return normalize_fact_id("hold", person_steering_id, task_id)


def direct_forward_steer_id(person_steering_id: str, task_id: str) -> str:
    """Deterministic contract-valid ``steer_id`` for ``decisions_ahead`` direct forwarding."""

    return normalize_fact_id("direct", person_steering_id, task_id)


def timeout_release_steer_id(person_steering_id: str, task_id: str) -> str:
    """Deterministic contract-valid ``steer_id`` for ``person_after_timeout`` release."""

    return normalize_fact_id("timeout", person_steering_id, task_id)


def _hold_lifetime_seconds(now: datetime, hold_until: datetime) -> int:
    """Envelope ``lifetime_seconds`` so ``frame.expires_at`` mirrors ``hold_until`` (C13)."""

    delta = (hold_until - now).total_seconds()
    return max(1, int(math.ceil(delta)))


async def verify_attachments_owned_by_person(
    attachments: Sequence[Mapping[str, Any]],
    *,
    person_ref: Optional[str],
    attachment_owned_by: Optional[Callable[..., Any]],
    team_id: str,
    task_id: str,
    unchecked_event: str,
    refused_event: str,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Fail-closed check that every steering attachment belongs to the request's person (C21).

    Shared by both ``tasks.steer`` and ``steering.decide`` so person-data boundaries never drift:
    when attachments are present and no ownership checker or ``person_ref`` is configured, refuses
    with a warning rather than failing open.
    """

    items = [item for item in attachments if isinstance(item, Mapping)]
    if not items:
        return True
    if attachment_owned_by is None or not person_ref:
        logger.warning(
            "Refused steering attachments because ownership cannot be verified here. "
            "event=%s team=%s task_id=%s",
            unchecked_event,
            team_id,
            task_id,
        )
        return False
    for item in items:
        blob = item.get("blob")
        if not isinstance(blob, Mapping) or not await attachment_owned_by(blob, person_ref=person_ref):
            logger.warning(
                "Refused steering attachment that does not belong to the request's person or is gone. "
                "event=%s team=%s task_id=%s attachment_id=%s",
                refused_event,
                team_id,
                task_id,
                item.get("attachment_id"),
            )
            return False
    return True


class PersonSteeringService:
    """Manages person steering acceptance, subtask hold fan-out, account collection, and timeout expiry."""

    def __init__(
        self,
        *,
        team_id: str,
        repository: TeamCustodyRepository,
        outbox_fn: Callable[[], Optional[Protocol1DurableOutbox]],
        installation_fn: Callable[[], Optional[str]],
        steering_account_wait_seconds: int = AGENT_DEFAULTS.steering_account_wait_seconds.value,
        steering_hold_seconds: int = AGENT_DEFAULTS.steering_hold_seconds.value,
        is_agent_reachable: Optional[Callable[[str], bool]] = None,
        team_view: Optional[Any] = None,
        poll_interval_seconds: float = DEFAULT_SCAN_INTERVAL_SECONDS,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._repository = repository
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._steering_account_wait_seconds = max(1, int(steering_account_wait_seconds))
        self._steering_hold_seconds = max(2, int(steering_hold_seconds))
        self._is_agent_reachable = is_agent_reachable or (lambda _agent_id: True)
        self._team_view = team_view
        self._poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self._clock = clock
        self._logger = logger
        self._ledger_facts = TeamLedgerFactPublisher(team_id=team_id, logger=logger)
        self._wake_event: Optional[asyncio.Event] = None

    @property
    def steering_account_wait_seconds(self) -> int:
        return self._steering_account_wait_seconds

    @property
    def steering_hold_seconds(self) -> int:
        return self._steering_hold_seconds

    def is_agent_reachable(self, agent_id: str) -> bool:
        try:
            return bool(self._is_agent_reachable(agent_id))
        except Exception:
            self._logger.warning(
                "Reachability check failed for agent; treating as reachable. "
                "event=team_steering_reachability_check_failed team=%s agent_id=%s",
                self._team_id,
                agent_id,
                exc_info=True,
            )
            return True

    def family(self) -> OperationFamily:
        """Expose durable startup recovery, timer scanner loop, and upkeep pruning."""

        return OperationFamily(handlers={}, prepare=self.prepare, run=self.run, upkeep=self.maintain)

    def signal_scanner_wakeup(self) -> None:
        if self._wake_event is not None:
            self._wake_event.set()

    def outbox_and_installation(self) -> tuple[Protocol1DurableOutbox, str]:
        """Return the ready ``(outbox, installation)`` pair or raise if ``team_services`` is not serving."""

        return self._outbox_and_installation()

    def _outbox_and_installation(self) -> tuple[Protocol1DurableOutbox, str]:
        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            raise RuntimeError("team_services outbox is not ready to send person guidance")
        return outbox, installation

    def _build_guidance_entry(
        self,
        *,
        outbox: Protocol1DurableOutbox,
        installation: str,
        task_id: str,
        holder_agent_id: str,
        steer_id: str,
        person_steering_id: str,
        source: str,
        text: str,
        attachments: Sequence[Mapping[str, Any]] = (),
        replied_message: Optional[Mapping[str, Any]] = None,
        knowledge_view: Optional[Mapping[str, Any]] = None,
        referenced_conversations: Sequence[Mapping[str, Any]] = (),
    ) -> NewDurableOutboxEntry:
        action: dict[str, Any] = {"type": GUIDANCE_ACTION, "source": source, "text": text}
        if attachments:
            action["attachments"] = [dict(item) for item in attachments]
        if replied_message is not None:
            action["replied_message"] = dict(replied_message)
        if knowledge_view is not None:
            if source not in {PERSON_GUIDANCE_SOURCE, TIMEOUT_GUIDANCE_SOURCE}:
                raise ValueError(
                    f"task.steer knowledge_view is allowed only for person_as_is or person_after_timeout, not {source!r}"
                )
            action["knowledge_view"] = dict(knowledge_view)
        if referenced_conversations:
            if source not in {PERSON_GUIDANCE_SOURCE, TIMEOUT_GUIDANCE_SOURCE}:
                raise ValueError(
                    "task.steer referenced_conversations is allowed only for person_as_is or "
                    f"person_after_timeout, not {source!r}"
                )
            action["referenced_conversations"] = [dict(item) for item in referenced_conversations]
        return outbox.prepare_entry(
            kind=STEER_KIND,
            team=self._team_id,
            body={
                "task_id": task_id,
                "steer_id": steer_id,
                "person_steering_id": person_steering_id,
                "action": action,
            },
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "agent",
                "id": holder_agent_id,
            },
            correlation={
                "task_id": task_id,
                "steer_id": steer_id,
                "person_steering_id": person_steering_id,
                "holder": holder_agent_id,
            },
        )

    def _build_hold_entry(
        self,
        *,
        outbox: Protocol1DurableOutbox,
        installation: str,
        task_id: str,
        holder_agent_id: str,
        steer_id: str,
        person_steering_id: str,
        now: datetime,
        hold_until: datetime,
    ) -> NewDurableOutboxEntry:
        return outbox.prepare_entry(
            kind=STEER_KIND,
            team=self._team_id,
            body={
                "task_id": task_id,
                "steer_id": steer_id,
                "person_steering_id": person_steering_id,
                "action": {"type": HOLD_ACTION},
            },
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "agent",
                "id": holder_agent_id,
            },
            lifetime_seconds=_hold_lifetime_seconds(now, hold_until),
            issued_at=now,
            correlation={
                "task_id": task_id,
                "steer_id": steer_id,
                "person_steering_id": person_steering_id,
                "holder": holder_agent_id,
            },
        )

    def build_hold_entry(
        self,
        *,
        task_id: str,
        holder_agent_id: str,
        steer_id: str,
        person_steering_id: str,
        now: datetime,
        hold_until: datetime,
    ) -> NewDurableOutboxEntry:
        """Build a signed ``task.steer(hold)`` outbox entry using the exact ``now`` and ``hold_until`` (C03, C13)."""

        outbox, installation = self._outbox_and_installation()
        return self._build_hold_entry(
            outbox=outbox,
            installation=installation,
            task_id=task_id,
            holder_agent_id=holder_agent_id,
            steer_id=steer_id,
            person_steering_id=person_steering_id,
            now=now,
            hold_until=hold_until,
        )

    def build_guidance_entry(
        self,
        *,
        task_id: str,
        holder_agent_id: str,
        steer_id: str,
        person_steering_id: str,
        source: str,
        text: str,
        attachments: Sequence[Mapping[str, Any]] = (),
        replied_message: Optional[Mapping[str, Any]] = None,
        knowledge_view: Optional[Mapping[str, Any]] = None,
        referenced_conversations: Sequence[Mapping[str, Any]] = (),
    ) -> NewDurableOutboxEntry:
        """Build a signed ``task.steer(guidance)`` outbox entry."""

        outbox, installation = self._outbox_and_installation()
        return self._build_guidance_entry(
            outbox=outbox,
            installation=installation,
            task_id=task_id,
            holder_agent_id=holder_agent_id,
            steer_id=steer_id,
            person_steering_id=person_steering_id,
            source=source,
            text=text,
            attachments=attachments,
            replied_message=replied_message,
            knowledge_view=knowledge_view,
            referenced_conversations=referenced_conversations,
        )

    def build_release_entry(
        self,
        *,
        task_id: str,
        holder_agent_id: str,
        steer_id: str,
        person_steering_id: str,
    ) -> NewDurableOutboxEntry:
        """Build a signed ``task.steer(release)`` outbox entry."""

        outbox, installation = self._outbox_and_installation()
        return outbox.prepare_entry(
            kind=STEER_KIND,
            team=self._team_id,
            body={
                "task_id": task_id,
                "steer_id": steer_id,
                "person_steering_id": person_steering_id,
                "action": {"type": RELEASE_ACTION},
            },
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "agent",
                "id": holder_agent_id,
            },
            correlation={
                "task_id": task_id,
                "steer_id": steer_id,
                "person_steering_id": person_steering_id,
                "holder": holder_agent_id,
            },
        )

    def build_lead_guidance_for_session(self, session: SteeringSessionRecord) -> NewDurableOutboxEntry:
        """Build the lead-wake ``task.steer(guidance, source='person_as_is')`` frame for ``session``."""

        return self._build_lead_guidance_for_session(session)

    def _build_lead_guidance_for_session(self, session: SteeringSessionRecord) -> NewDurableOutboxEntry:
        outbox, installation = self._outbox_and_installation()
        return self._build_guidance_entry(
            outbox=outbox,
            installation=installation,
            task_id=session.root_task_id,
            holder_agent_id=session.lead_agent_id,
            steer_id=session.person_steering_id,
            person_steering_id=session.person_steering_id,
            source=PERSON_GUIDANCE_SOURCE,
            text=session.text,
            attachments=session.attachments,
            replied_message=session.replied_message,
            knowledge_view=session.knowledge_view,
            referenced_conversations=session.referenced_conversations,
        )

    # -- accepting tasks.steer ----------------------------------------------------------

    def accept_guidance(
        self,
        *,
        row: TeamTaskCustodyRecord,
        body: TasksSteerBody,
        command_outcome: CommandOutcome,
        waits_on_requester: bool = False,
    ) -> tuple[dict[str, Any], list[DurableOutboxEntry], Optional[str]]:
        """Atomically persist person steering, hold fan-out / decisions_ahead dispatches, and command outcome.

        Returns ``(reply, committed_outbox_entries, custody_request_id)``.
        """

        outbox, installation = self._outbox_and_installation()
        steer_id = str(body.steer_id)
        text = str(body.text)
        raw_attachments = wire_optional(body.attachments)
        attachments = [wire_dump(item) for item in raw_attachments] if raw_attachments else []
        raw_replied = wire_optional(body.replied_message)
        replied_message = wire_dump(raw_replied) if raw_replied is not None else None
        raw_knowledge_view = wire_optional(body.knowledge_view)
        if raw_knowledge_view is not None:
            try:
                knowledge_view = encode_knowledge_view(raw_knowledge_view)
            except KnowledgeViewValidationError:
                self._logger.warning(
                    "Refusing tasks.steer with invalid knowledge_view. "
                    "event=tasks_steer_knowledge_view_invalid team=%s task_id=%s steer_id=%s",
                    self._team_id,
                    row.task_id,
                    steer_id,
                )
                raise
        else:
            knowledge_view = None
        raw_referenced = wire_optional(body.referenced_conversations)
        if raw_referenced is not None:
            try:
                referenced_conversations = encode_referenced_conversations(
                    [wire_dump(item) for item in raw_referenced]
                )
            except ConversationReferenceValidationError:
                self._logger.warning(
                    "Refusing tasks.steer with invalid referenced_conversations. "
                    "event=tasks_steer_referenced_conversations_invalid team=%s task_id=%s steer_id=%s",
                    self._team_id,
                    row.task_id,
                    steer_id,
                )
                raise
        else:
            referenced_conversations = []
        assert row.holder_agent_id is not None  # tasks.steer checked the task is claimed
        now = self._clock()

        def _plan(
            current_root: TeamTaskCustodyRecord,
            direct_subtasks: Sequence[TeamTaskCustodyRecord],
        ) -> SteeringSessionPlan:
            assert current_root.holder_agent_id is not None
            lead_id = current_root.holder_agent_id

            # C01: A message answering the root task's waiting question goes straight to the lead
            # with no hold session and no timer, leaving any open hold session untouched.
            if waits_on_requester:
                lead_entry = self._build_guidance_entry(
                    outbox=outbox,
                    installation=installation,
                    task_id=current_root.task_id,
                    holder_agent_id=lead_id,
                    steer_id=steer_id,
                    person_steering_id=steer_id,
                    source=PERSON_GUIDANCE_SOURCE,
                    text=text,
                    attachments=attachments,
                    replied_message=replied_message,
                    knowledge_view=knowledge_view,
                    referenced_conversations=referenced_conversations,
                )
                return SteeringSessionPlan(
                    create_session=False,
                    state=STEERING_STATE_WITH_LEAD,
                    holds_sent=0,
                    direct_forwarded_count=0,
                    account_wait_until=None,
                    hold_until=None,
                    lead_outbox=lead_entry,
                    targets=(),
                )

            root_decisions = parse_decisions_ahead(current_root.decisions_ahead_json)
            root_forward_decision = find_decision_ahead(root_decisions, DECISION_FORWARD_STEERING)
            hold_until = now + timedelta(seconds=self._steering_hold_seconds)
            account_wait_until = min(
                now + timedelta(seconds=self._steering_account_wait_seconds),
                hold_until,
            )

            targets: list[SteeringTargetInsert] = []
            holds_sent = 0
            direct_forwarded = 0

            for sub in direct_subtasks:
                holder = sub.holder_agent_id
                if not holder:
                    continue
                sub_decisions = parse_decisions_ahead(sub.decisions_ahead_json)
                forward_decision = (
                    find_decision_ahead(sub_decisions, DECISION_FORWARD_STEERING)
                    or root_forward_decision
                )
                reachable = self.is_agent_reachable(holder)
                if forward_decision is not None:
                    d_steer_id = direct_forward_steer_id(steer_id, sub.task_id)
                    direct_entry = self._build_guidance_entry(
                        outbox=outbox,
                        installation=installation,
                        task_id=sub.task_id,
                        holder_agent_id=holder,
                        steer_id=d_steer_id,
                        person_steering_id=steer_id,
                        source=PERSON_GUIDANCE_SOURCE,
                        text=text,
                        attachments=attachments,
                        replied_message=replied_message,
                        knowledge_view=knowledge_view,
                        referenced_conversations=referenced_conversations,
                    )
                    fact_entry = self._ledger_facts.prepare_entry(
                        outbox,
                        installation=installation,
                        recipient_agent_id=lead_id,
                        fact_id=normalize_fact_id(
                            "decision_ahead_used",
                            current_root.task_id,
                            forward_decision.decision_id,
                            steer_id,
                            sub.task_id,
                        ),
                        task_id=current_root.task_id,
                        fact=decision_ahead_used_fact(
                            decision_id=forward_decision.decision_id,
                            produced_message_id=direct_entry.message_id,
                        ),
                    )
                    extra = (fact_entry,) if fact_entry is not None else ()
                    targets.append(
                        SteeringTargetInsert(
                            task_id=sub.task_id,
                            holder_agent_id=holder,
                            delivery_mode=TARGET_MODE_DIRECT_DECISION_AHEAD,
                            reachable=reachable,
                            direct_steer_id=d_steer_id,
                            direct_outbox=direct_entry,
                            extra_outbox=extra,
                        )
                    )
                    direct_forwarded += 1
                    continue

                if reachable:
                    h_steer_id = hold_steer_id(steer_id, sub.task_id)
                    hold_entry = self._build_hold_entry(
                        outbox=outbox,
                        installation=installation,
                        task_id=sub.task_id,
                        holder_agent_id=holder,
                        steer_id=h_steer_id,
                        person_steering_id=steer_id,
                        now=now,
                        hold_until=hold_until,
                    )
                    targets.append(
                        SteeringTargetInsert(
                            task_id=sub.task_id,
                            holder_agent_id=holder,
                            delivery_mode=TARGET_MODE_HELD,
                            reachable=True,
                            hold_steer_id=h_steer_id,
                            hold_outbox=hold_entry,
                        )
                    )
                    holds_sent += 1
                else:
                    targets.append(
                        SteeringTargetInsert(
                            task_id=sub.task_id,
                            holder_agent_id=holder,
                            delivery_mode=TARGET_MODE_UNREACHABLE,
                            reachable=False,
                        )
                    )

            if holds_sent > 0:
                return SteeringSessionPlan(
                    create_session=True,
                    state=STEERING_STATE_COLLECTING,
                    holds_sent=holds_sent,
                    direct_forwarded_count=direct_forwarded,
                    account_wait_until=account_wait_until,
                    hold_until=hold_until,
                    lead_outbox=None,
                    targets=tuple(targets),
                )

            lead_entry = self._build_guidance_entry(
                outbox=outbox,
                installation=installation,
                task_id=current_root.task_id,
                holder_agent_id=lead_id,
                steer_id=steer_id,
                person_steering_id=steer_id,
                source=PERSON_GUIDANCE_SOURCE,
                text=text,
                attachments=attachments,
                replied_message=replied_message,
                knowledge_view=knowledge_view,
                referenced_conversations=referenced_conversations,
            )
            has_unreachable = any(t.delivery_mode == TARGET_MODE_UNREACHABLE for t in targets)
            return SteeringSessionPlan(
                create_session=True,
                state=(
                    STEERING_STATE_PASSED_ON
                    if (direct_forwarded > 0 and not has_unreachable)
                    else STEERING_STATE_WITH_LEAD
                ),
                holds_sent=0,
                direct_forwarded_count=direct_forwarded,
                account_wait_until=None,
                hold_until=hold_until if has_unreachable else None,
                lead_outbox=lead_entry,
                targets=tuple(targets),
            )

        reply, entries, custody_req_id = self._repository.accept_person_steering_session(
            team_id=self._team_id,
            task_id=row.task_id,
            steer_id=steer_id,
            expected_holder_agent_id=row.holder_agent_id,
            person_ref=row.person_ref,
            text=text,
            text_excerpt=guidance_excerpt(text),
            attachments=attachments,
            replied_message=replied_message,
            knowledge_view=knowledge_view,
            referenced_conversations=referenced_conversations,
            command_outcome=command_outcome,
            now=now,
            plan_builder=_plan,
        )
        return reply, entries, custody_req_id

    async def publish(self, entry: DurableOutboxEntry) -> None:
        """Publish a stored frame now; on failure the outbox drainer sends it later (logged)."""

        outbox = self._outbox_fn()
        if outbox is None:
            return
        try:
            await outbox.publish_entry(entry.message_id)
        except Exception:
            outbox.signal_wakeup()
            self._logger.warning(
                "Could not publish a stored person-guidance frame now; the outbox drainer sends it. "
                "event=team_person_steer_publish_deferred team=%s kind=%s message_id=%s task_id=%s",
                self._team_id,
                entry.kind,
                entry.message_id,
                entry.task_id or "-",
                exc_info=True,
            )

    async def publish_all(self, entries: Sequence[DurableOutboxEntry]) -> None:
        for entry in entries:
            await self.publish(entry)

    async def _sync_request_view_best_effort(self, request_id: Optional[str]) -> None:
        if self._team_view is None or not request_id:
            return
        sync_fn = getattr(self._team_view, "sync_request", None)
        if not callable(sync_fn):
            return
        try:
            await sync_fn(request_id, now=self._clock(), force=True)
        except Exception:
            self._logger.warning(
                "TeamView sync_request failed after steering state transition. "
                "event=team_steering_view_sync_failed team=%s request_id=%s",
                self._team_id,
                request_id,
                exc_info=True,
            )

    # -- durable timer scanner (account wait + hold expiry) -----------------------------

    async def scan_due_sessions(self) -> tuple[int, int]:
        """Run one durable pass: check deadlines read-only first, and open write tx only when due (C17)."""

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            return 0, 0
        now = self._clock()
        next_account_wait, next_hold_until = await asyncio.to_thread(
            self._repository.next_steering_deadlines,
            self._team_id,
        )
        account_wait_due = next_account_wait is not None and next_account_wait <= now
        hold_expiry_due = next_hold_until is not None and next_hold_until <= now
        if not account_wait_due and not hold_expiry_due:
            return 0, 0

        woken_entries: list[DurableOutboxEntry] = []
        if account_wait_due:
            woken_entries = await asyncio.to_thread(
                self._repository.trigger_due_steering_account_waits,
                team_id=self._team_id,
                now=now,
                build_lead_steer_outbox=self._build_lead_guidance_for_session,
            )
            if woken_entries:
                await self.publish_all(woken_entries)
                self._logger.info(
                    "Steering account-wait elapsed; triggered lead steering turns. "
                    "event=team_steering_account_wait_elapsed team=%s count=%d",
                    self._team_id,
                    len(woken_entries),
                )

        expired_count = 0
        if hold_expiry_due:
            def _build_timeout_release(
                session: SteeringSessionRecord,
                target: SteeringTargetRecord,
                current_holder: str,
            ) -> tuple[str, NewDurableOutboxEntry]:
                t_steer_id = timeout_release_steer_id(session.person_steering_id, target.task_id)
                entry = self._build_guidance_entry(
                    outbox=outbox,
                    installation=installation,
                    task_id=target.task_id,
                    holder_agent_id=current_holder,
                    steer_id=t_steer_id,
                    person_steering_id=session.person_steering_id,
                    source=TIMEOUT_GUIDANCE_SOURCE,
                    text=session.text,
                    attachments=session.attachments,
                    replied_message=session.replied_message,
                    knowledge_view=session.knowledge_view,
                    referenced_conversations=session.referenced_conversations,
                )
                return t_steer_id, entry

            def _build_timed_out_fact(session: SteeringSessionRecord) -> Optional[NewDurableOutboxEntry]:
                return self._ledger_facts.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=session.lead_agent_id,
                    fact_id=normalize_fact_id("hold_timed_out", session.root_task_id, session.person_steering_id),
                    task_id=session.root_task_id,
                    fact=hold_timed_out_fact(person_steering_id=session.person_steering_id),
                )

            batch = await asyncio.to_thread(
                self._repository.expire_due_steering_holds,
                team_id=self._team_id,
                now=now,
                build_timeout_release_outbox=_build_timeout_release,
                build_hold_timed_out_fact=_build_timed_out_fact,
            )
            if batch.outbox_entries:
                await self.publish_all(batch.outbox_entries)
            for expired in batch.expired_sessions:
                self._logger.warning(
                    "Steering hold expired before lead decided; released held workers with person_after_timeout. "
                    "event=team_steering_hold_timed_out team=%s person_steering_id=%s root_task_id=%s",
                    self._team_id,
                    expired.person_steering_id,
                    expired.root_task_id,
                )
                await self._sync_request_view_best_effort(expired.request_id)
            expired_count = len(batch.expired_sessions)
        return len(woken_entries), expired_count

    async def _next_sleep_seconds(self, *, made_progress: bool = True) -> float:
        """Compute sleep interval until the earliest pending steering deadline, backing off if overdue without progress (C17, C22)."""

        try:
            next_wait, next_hold = await asyncio.to_thread(
                self._repository.next_steering_deadlines,
                self._team_id,
            )
        except Exception:
            return self._poll_interval_seconds
        deadlines = [moment for moment in (next_wait, next_hold) if moment is not None]
        if not deadlines:
            return self._poll_interval_seconds
        earliest = min(deadlines)
        remaining = (earliest - self._clock()).total_seconds()
        if remaining <= 0 and not made_progress:
            # C22: Overdue deadline made no progress (e.g., outbox not ready or failed write);
            # back off to the full poll interval instead of spinning every 50 ms.
            return self._poll_interval_seconds
        return min(self._poll_interval_seconds, max(0.05, remaining))

    async def prepare(self) -> None:
        """Recover any due steering account waits or expired holds immediately on startup (B4)."""

        try:
            await self.scan_due_sessions()
        except Exception:
            self._logger.warning(
                "Startup steering scan failed; background scanner will retry. "
                "event=team_steering_prepare_failed team=%s",
                self._team_id,
                exc_info=True,
            )

    async def maintain(self) -> None:
        """Periodic upkeep: sweep due timers and purge expired terminal steering sessions/intents (C15, C17)."""

        await self.scan_due_sessions()
        await asyncio.to_thread(
            self._repository.purge_expired_steering_state,
            team_id=self._team_id,
            now=self._clock(),
        )

    async def run(self, stop: asyncio.Event) -> None:
        """Background durable timer scanner until ``stop`` is set; backs off on errors/overdue no-ops (C17, C22)."""

        wake = asyncio.Event()
        self._wake_event = wake
        try:
            while not stop.is_set():
                wake.clear()
                had_error = False
                made_progress = False
                try:
                    woken, expired = await self.scan_due_sessions()
                    made_progress = (woken + expired) > 0
                except asyncio.CancelledError:
                    raise
                except Exception:
                    had_error = True
                    self._logger.warning(
                        "Steering timer scanner pass failed; backing off before retry. "
                        "event=team_steering_scanner_failed team=%s backoff_seconds=%.2f",
                        self._team_id,
                        self._poll_interval_seconds,
                        exc_info=True,
                    )
                if wake.is_set() or stop.is_set():
                    continue
                timeout_seconds = (
                    self._poll_interval_seconds
                    if had_error
                    else await self._next_sleep_seconds(made_progress=made_progress)
                )
                stop_wait = asyncio.create_task(stop.wait())
                wake_wait = asyncio.create_task(wake.wait())
                try:
                    done, pending = await asyncio.wait(
                        (stop_wait, wake_wait),
                        timeout=timeout_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                    _ = done
                except asyncio.CancelledError:
                    stop_wait.cancel()
                    wake_wait.cancel()
                    raise
        finally:
            self._wake_event = None

    # -- refusals (C02: root holder tasks.steer delivery only) --------------------------

    async def notify_refused(
        self,
        *,
        refused_message_id: str,
        reason: str,
        sender_agent_id: Optional[str] = None,
    ) -> bool:
        """Tell the person a root holder refused their accepted guidance; False for worker frames or repeats (C02)."""

        record = await asyncio.to_thread(
            self._repository.person_steer_for_message, self._team_id, refused_message_id
        )
        if record is None:
            return False
        if sender_agent_id != record.holder_agent_id:
            self._logger.warning(
                "Ignored a task.steer refusal from a sender other than the recorded holder. "
                "event=team_person_steer_refusal_wrong_sender team=%s steer_id=%s task_id=%s "
                "expected_holder=%s sender_agent_id=%s",
                self._team_id,
                record.steer_id,
                record.task_id,
                record.holder_agent_id,
                sender_agent_id,
            )
            return False
        root = await asyncio.to_thread(self._request_root, record.task_id)
        # C02: Never notify the person for subtask/worker refusals; only root-holder deliveries.
        if root is not None and record.task_id != root.task_id:
            return False
        self._logger.warning(
            "A holder refused a person's accepted guidance; telling the person. "
            "event=team_person_steer_refused team=%s steer_id=%s task_id=%s holder=%s reason=%s",
            self._team_id,
            record.steer_id,
            record.task_id,
            record.holder_agent_id,
            reason,
        )
        entry = await asyncio.to_thread(
            self._repository.claim_person_steer_refusal_notice,
            team_id=self._team_id,
            steer_id=record.steer_id,
            now=self._clock(),
            build_notice_outbox=lambda current: self._build_notice(current, root, reason),
        )
        if entry is None:
            return False
        await self.publish(entry)
        return True

    def _request_root(self, task_id: str) -> Optional[TeamTaskCustodyRecord]:
        row = self._repository.get(self._team_id, task_id)
        if row is None or row.task_id == row.root_task_id:
            return row
        return self._repository.get(self._team_id, row.root_task_id)

    def _build_notice(
        self, record: PersonSteerRecord, root: Optional[TeamTaskCustodyRecord], reason: str
    ) -> Optional[NewDurableOutboxEntry]:
        """The notice's frame, built inside the claiming transaction from rows read before it."""

        if root is None or root.requester_target != "edge" or not root.requester_id or not root.delivery_ref:
            self._logger.error(
                "A refused person guidance names no chat to tell the person in; nothing is sent. "
                "event=team_person_steer_refusal_unroutable team=%s steer_id=%s task_id=%s",
                self._team_id,
                record.steer_id,
                record.task_id,
            )
            return None
        outbox, installation = self._outbox_and_installation()
        notice_id = refusal_notice_id(record.steer_id)
        body: dict[str, Any] = {
            "notice_id": notice_id,
            "recipient": {"type": "person", "delivery_ref": root.delivery_ref},
            "task_id": root.task_id,
            "text": refusal_notice_text(reason, record.text_excerpt),
            "urgency": "normal",
            "reason": {"source": "agent", "note": _NOTICE_NOTE},
        }
        if root.conversation_id:
            body["conversation_id"] = root.conversation_id
        return outbox.prepare_entry(
            kind=NOTIFY_KIND,
            team=self._team_id,
            body=body,
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "edge",
                "id": root.requester_id,
            },
            correlation={"notice_id": notice_id, "steer_id": record.steer_id, "task_id": root.task_id},
        )


__all__ = [
    "DEFAULT_SCAN_INTERVAL_SECONDS",
    "EXCERPT_MAX_CHARS",
    "GUIDANCE_ACTION",
    "HOLD_ACTION",
    "PERSON_GUIDANCE_SOURCE",
    "PersonSteeringService",
    "STEER_KIND",
    "TIMEOUT_GUIDANCE_SOURCE",
    "direct_forward_steer_id",
    "guidance_excerpt",
    "hold_steer_id",
    "refusal_notice_id",
    "refusal_notice_text",
    "timeout_release_steer_id",
]

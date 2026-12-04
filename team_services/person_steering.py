"""A person's guidance for a running request, sent by the team services (Step 8 A3, C03).

``tasks.steer`` (``team_services.tasks``) decides whether a person's guidance can go to
the task's holder; this module sends it and follows up a refusal:

- ``send_guidance``: one database transaction (``TeamCustodyRepository.accept_person_steer``)
  stores the command's ``ok`` outcome, a record of the guidance (with a short excerpt of
  its text) and the signed ``task.steer`` frame for ``work.control.<holder>`` in the
  shared outbox, and only then publishes the frame. The frame carries
  ``person_steering_id`` (the command's ``steer_id``), source ``person_as_is``, the
  person's text, their ``UA1_BLOBS`` attachments and the message they replied to,
  unchanged from the command. A crash after the commit loses nothing: the outbox
  drainer sends the stored frame, and a repeat of the command is answered from the
  stored outcome.
- ``notify_refused``: a holder that refuses an accepted guidance (the task finished
  between acceptance and delivery, mid-turn steering was turned off, an attachment
  failed its check, another agent took the task over) answers ``delivery.refused``,
  which reaches the team services on ``work.team`` because the frame names no agent
  (``custom_transport.protocol1.durable_receiver``). The work inbox passes it here: the
  guidance's record names the task, and the request's root custody row names the
  person's chat (``delivery_ref``) and the gateway edge it came from, so the person gets
  one ``person.notify`` with the excerpt, telling them the guidance was not used.
  The notice is stored with the record marked in one transaction, so a repeated
  refusal sends nothing more.

Records are kept ``PERSON_STEER_RETENTION`` (longer than a ``task.steer`` frame lives)
and are deleted with the person's tasks when they leave
(``TeamCustodyRepository.depart_person_tasks``).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox
from storage.operation_outcomes import CommandOutcome
from storage.protocol1_durable_repository import DurableOutboxEntry, NewDurableOutboxEntry
from storage.team_custody_repository import (
    PersonSteerRecord,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
)

_LOGGER = logging.getLogger(__name__)

STEER_KIND = "task.steer"
NOTIFY_KIND = "person.notify"
PERSON_GUIDANCE_SOURCE = "person_as_is"
GUIDANCE_ACTION = "guidance"
# How much of a person's guidance its record keeps for a refusal notice.
EXCERPT_MAX_CHARS = 300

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


class PersonSteeringService:
    """Sends accepted person guidance to holders and tells the person when a holder refuses it."""

    def __init__(
        self,
        *,
        team_id: str,
        repository: TeamCustodyRepository,
        outbox_fn: Callable[[], Optional[Protocol1DurableOutbox]],
        installation_fn: Callable[[], Optional[str]],
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._repository = repository
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._clock = clock
        self._logger = logger

    def _outbox_and_installation(self) -> tuple[Protocol1DurableOutbox, str]:
        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            raise RuntimeError("team_services outbox is not ready to send person guidance")
        return outbox, installation

    # -- sending ------------------------------------------------------------------------

    def accept_guidance(
        self,
        *,
        row: TeamTaskCustodyRecord,
        body: Mapping[str, Any],
        command_outcome: CommandOutcome,
    ) -> tuple[dict[str, Any], DurableOutboxEntry]:
        """Store the guidance's outcome, record and ``task.steer`` frame (sync; module docstring).

        Raises ``PersonSteerRefused`` when ``row``'s holder no longer holds the open task and
        ``OutcomeAlreadyStored`` for a repeat, as ``TeamCustodyRepository.accept_person_steer``.
        """

        outbox, installation = self._outbox_and_installation()
        steer_id = str(body["steer_id"])
        text = str(body["text"])
        assert row.holder_agent_id is not None  # tasks.steer checked the task is claimed

        def _build(current: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            action: dict[str, Any] = {"type": GUIDANCE_ACTION, "source": PERSON_GUIDANCE_SOURCE, "text": text}
            if body.get("attachments"):
                action["attachments"] = [dict(item) for item in body["attachments"]]
            if body.get("replied_message") is not None:
                action["replied_message"] = dict(body["replied_message"])
            assert current.holder_agent_id is not None
            return outbox.prepare_entry(
                kind=STEER_KIND,
                team=self._team_id,
                body={
                    "task_id": current.task_id,
                    "steer_id": steer_id,
                    "person_steering_id": steer_id,
                    "action": action,
                },
                audience={
                    "installation": installation,
                    "team": self._team_id,
                    "target": "agent",
                    "id": current.holder_agent_id,
                },
                correlation={
                    "task_id": current.task_id,
                    "steer_id": steer_id,
                    "person_steering_id": steer_id,
                    "holder": current.holder_agent_id,
                },
            )

        return self._repository.accept_person_steer(
            team_id=self._team_id,
            task_id=row.task_id,
            steer_id=steer_id,
            expected_holder_agent_id=row.holder_agent_id,
            person_ref=row.person_ref,
            text_excerpt=guidance_excerpt(text),
            command_outcome=command_outcome,
            now=self._clock(),
            build_steer_outbox=_build,
        )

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

    # -- refusals -----------------------------------------------------------------------

    async def notify_refused(
        self,
        *,
        refused_message_id: str,
        reason: str,
        sender_agent_id: Optional[str] = None,
    ) -> bool:
        """Tell the person a holder refused their accepted guidance; False when it was not one, or told already."""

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
        self._logger.warning(
            "A holder refused a person's accepted guidance; telling the person. "
            "event=team_person_steer_refused team=%s steer_id=%s task_id=%s holder=%s reason=%s",
            self._team_id,
            record.steer_id,
            record.task_id,
            record.holder_agent_id,
            reason,
        )
        root = await asyncio.to_thread(self._request_root, record.task_id)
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
    "EXCERPT_MAX_CHARS",
    "PersonSteeringService",
    "guidance_excerpt",
    "refusal_notice_id",
    "refusal_notice_text",
]

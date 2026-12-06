"""Team-services durable ``ledger.fact`` builder and transactional outbox publisher (11A.7, A2, C07).

Builds schema-validated ``ledger.fact`` frames for all 10 contract variants
(``custody_confirmed``, ``access_requested``, ``access_decided``, ``decision_ahead_used``,
``colleague_exchange``, ``steering_seen``, ``wait``, ``hold_timed_out``, ``late_work``,
``intent_changed``) and prepares ``NewDurableOutboxEntry`` objects so callers can commit
them inside the exact same SQLite/PostgreSQL transaction as the triggering state change
(C07), then publish best-effort to ``work.control.<agent>`` (with ``wakes_model="never"``).
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Mapping, Optional, cast

from custom_messages.wire.frame import body_model
from custom_transport.protocol1.durable_outbox import (
    Protocol1DurableOutbox,
    PublishAttemptResult,
)
from storage.protocol1_durable_repository import NewDurableOutboxEntry
from team_services.wire_helpers import valid_agent_id, valid_record_id

_LOGGER = logging.getLogger(__name__)

LEDGER_FACT_KIND = "ledger.fact"
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")


def normalize_fact_id(*parts: str) -> str:
    """Derive a deterministic, contract-valid ``record_id`` for ``ledger.fact.fact_id``."""

    raw = ":".join(str(p).strip() for p in parts if str(p or "").strip())
    if raw and _RECORD_ID_RE.fullmatch(raw):
        return raw
    seed = "\0".join(str(p or "") for p in parts) or "fact"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:32]
    return f"fact:{digest}"


def build_ledger_fact_body(
    *,
    fact_id: str,
    fact: Mapping[str, Any],
    task_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build and schema-validate a ``ledger.fact`` wire body against ``body_model('ledger.fact')``."""

    body: dict[str, Any] = {
        "fact_id": normalize_fact_id(fact_id),
        "fact": dict(fact),
    }
    if task_id is not None and str(task_id).strip():
        cleaned_tid = valid_record_id(str(task_id).strip())
        if cleaned_tid is None:
            raise ValueError(f"ledger.fact task_id violates record_id bounds: {task_id!r}")
        body["task_id"] = cleaned_tid
    adapter, _ = body_model(LEDGER_FACT_KIND)
    validated = adapter.validate_python(body)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


# -- Typed builders for all 10 contract ledger.fact variants -----------------------


def custody_confirmed_fact(
    *,
    holder: str,
    custody_token: int,
    custody_window: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "type": "custody_confirmed",
        "holder": holder,
        "custody_token": int(custody_token),
        "custody_window": dict(custody_window),
    }


def access_requested_fact(
    *,
    request_id: str,
    by: str,
    target_kind: str,
    target_id: str,
    level: str,
) -> dict[str, Any]:
    return {
        "type": "access_requested",
        "request_id": request_id,
        "by": by,
        "target": {"kind": target_kind, "id": target_id},
        "level": level,
    }


def access_decided_fact(*, request_id: str, status: str) -> dict[str, Any]:
    return {
        "type": "access_decided",
        "request_id": request_id,
        "status": status,
    }


def decision_ahead_used_fact(*, decision_id: str, produced_message_id: str) -> dict[str, Any]:
    return {
        "type": "decision_ahead_used",
        "decision_id": decision_id,
        "produced_message_id": produced_message_id,
    }


def colleague_exchange_fact(
    *,
    question_id: str,
    asker: str,
    answerer: str,
    state: str,
) -> dict[str, Any]:
    return {
        "type": "colleague_exchange",
        "question_id": question_id,
        "asker": asker,
        "answerer": answerer,
        "state": state,
    }


def steering_seen_fact(*, steer_id: str, holder: str) -> dict[str, Any]:
    return {
        "type": "steering_seen",
        "steer_id": steer_id,
        "holder": holder,
    }


def wait_fact(
    *,
    kind: str,
    state: str,
    case_id: Optional[str] = None,
    until: Optional[str] = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": "wait", "kind": kind, "state": state}
    if case_id is not None and str(case_id).strip():
        payload["case_id"] = str(case_id).strip()
    if until is not None and str(until).strip():
        payload["until"] = str(until).strip()
    return payload


def hold_timed_out_fact(*, person_steering_id: str) -> dict[str, Any]:
    return {
        "type": "hold_timed_out",
        "person_steering_id": person_steering_id,
    }


def late_work_fact(*, former_holder: str, message_id: str) -> dict[str, Any]:
    return {
        "type": "late_work",
        "former_holder": former_holder,
        "message_id": message_id,
    }


def intent_changed_fact(*, root_task_id: str, version: int, text: str) -> dict[str, Any]:
    return {
        "type": "intent_changed",
        "root_task_id": root_task_id,
        "version": int(version),
        "text": str(text).strip()[:2000],
    }


class TeamLedgerFactPublisher:
    """Prepare and publish signed ``ledger.fact`` durable outbox entries from ``team_services``."""

    def __init__(
        self,
        *,
        team_id: str,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._logger = logger

    def prepare_entry(
        self,
        outbox: Protocol1DurableOutbox,
        *,
        installation: str,
        recipient_agent_id: str,
        fact_id: str,
        fact: Mapping[str, Any],
        task_id: Optional[str] = None,
        correlation: Optional[Mapping[str, Any]] = None,
    ) -> Optional[NewDurableOutboxEntry]:
        """Prepare a signed ``ledger.fact`` outbox entry for transactional DB insertion (C07)."""

        recipient = valid_agent_id(recipient_agent_id)
        if recipient is None:
            self._logger.warning(
                "Skipped ledger.fact because recipient_agent_id violates agent_id bounds. "
                "event=team_ledger_fact_invalid_recipient team=%s recipient=%s fact_id=%s",
                self._team_id,
                recipient_agent_id,
                fact_id,
            )
            return None
        body = build_ledger_fact_body(fact_id=fact_id, fact=fact, task_id=task_id)
        audience = {
            "installation": installation,
            "team": self._team_id,
            "target": "agent",
            "id": recipient,
        }
        corr = dict(correlation) if correlation is not None else {}
        corr.setdefault("fact_id", body["fact_id"])
        corr.setdefault("fact_type", body["fact"]["type"])
        corr.setdefault("recipient_agent_id", recipient)
        if task_id:
            corr.setdefault("task_id", task_id)
        return outbox.prepare_entry(
            kind=LEDGER_FACT_KIND,
            team=self._team_id,
            body=body,
            audience=audience,
            correlation=corr,
        )

    async def enqueue_and_publish(
        self,
        outbox: Protocol1DurableOutbox,
        *,
        installation: str,
        recipient_agent_id: str,
        fact_id: str,
        fact: Mapping[str, Any],
        task_id: Optional[str] = None,
        correlation: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PublishAttemptResult]:
        """Enqueue and publish a signed ``ledger.fact`` to ``work.control.<recipient>``."""

        recipient = valid_agent_id(recipient_agent_id)
        if recipient is None:
            return None
        body = build_ledger_fact_body(fact_id=fact_id, fact=fact, task_id=task_id)
        audience = {
            "installation": installation,
            "team": self._team_id,
            "target": "agent",
            "id": recipient,
        }
        corr = dict(correlation) if correlation is not None else {}
        corr.setdefault("fact_id", body["fact_id"])
        corr.setdefault("fact_type", body["fact"]["type"])
        corr.setdefault("recipient_agent_id", recipient)
        if task_id:
            corr.setdefault("task_id", task_id)
        return await outbox.enqueue_and_publish(
            kind=LEDGER_FACT_KIND,
            team=self._team_id,
            body=body,
            audience=audience,
            correlation=corr,
            deduplicate_unsent=True,
        )


__all__ = [
    "LEDGER_FACT_KIND",
    "TeamLedgerFactPublisher",
    "access_decided_fact",
    "access_requested_fact",
    "build_ledger_fact_body",
    "colleague_exchange_fact",
    "custody_confirmed_fact",
    "decision_ahead_used_fact",
    "hold_timed_out_fact",
    "intent_changed_fact",
    "late_work_fact",
    "normalize_fact_id",
    "steering_seen_fact",
    "wait_fact",
]

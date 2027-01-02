"""Application-layer port and dispatch value objects for protocol 1 gateway work.

Kept free of storage and transport imports so ``assistant_gateway.application.*``
services depend only on this boundary and never on concrete NATS or SQLite/PostgreSQL
modules.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence, runtime_checkable

DELIVERY_MODE_INTERACTIVE = "interactive"


class TargetWorkerEndedError(RuntimeError):
    """Raised when answering a question from a non-lead worker that has already ended (C06)."""


@dataclass(frozen=True)
class AdminNotifyNoTarget:
    """Recorded when an administrator ``person.notify`` arrives on an edge with no admin session (C36)."""

    team_id: str
    edge_id: str
    notice_id: str
    message_id: str
    reason: Optional[str]
    text: str
    observed_at_utc: datetime


@dataclass(frozen=True)
class GatewayDeliveryReceiptDispatch:
    """Inputs for one protocol 1 ``delivery.receipt`` dispatch to ``work.team``."""

    receipt_id: str
    delivered_message_id: str
    task_id: str
    conversation_id: str
    via: str
    schedule_id: Optional[str] = None


def deterministic_access_decision_id(
    request_id: str,
    *,
    decided_at_utc: Optional[datetime],
    choice: str,
    decided_by_id: Optional[str],
) -> str:
    """Deterministic, retry-stable ``decision_id`` for one stored access decision.

    Matches the protocol 1 ``record_id`` format (``dec:`` plus 32 lowercase hex chars) and
    stays identical across ``decide()``, proposal account-link release, and ``run_once()``
    retries (including across gateway restarts) so ``access.resolved`` idempotency keys remain
    stable across retries.
    """

    clean_request_id = str(request_id or "").strip()
    clean_choice = str(choice or "").strip()
    if not clean_request_id or not clean_choice:
        raise ValueError("deterministic_access_decision_id requires non-empty request_id and choice")
    if decided_at_utc is not None:
        moment = (
            decided_at_utc.astimezone(timezone.utc)
            if decided_at_utc.tzinfo is not None
            else decided_at_utc.replace(tzinfo=timezone.utc)
        )
        decided_iso = moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"
    else:
        decided_iso = ""
    payload = json.dumps(
        [clean_request_id, decided_iso, clean_choice, str(decided_by_id or "")],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return f"dec:{hashlib.sha256(payload).hexdigest()[:32]}"


class AccessDecisionPersonRefMissing(LookupError):
    """Raised when no deciding-person ``person_ref`` is available to sign ``access.resolved``."""


@dataclass(frozen=True)
class GatewayAccessResolvedDispatch:
    """Inputs for one protocol 1 ``access.resolved`` dispatch to ``work.team``."""

    request_id: str
    decision_id: str
    choice: str
    person_ref: Optional[str] = None
    person_ref_resolver: Optional[Callable[[], Optional[str]]] = None
    task_id: Optional[str] = None
    note: Optional[str] = None
    kept_item_ids: Sequence[str] = ()
    keep_hours: Optional[int] = None
    keep: Optional[bool] = None
    hand_on: Optional[bool] = None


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
    origin: Optional[str] = None
    conversation_id: Optional[str] = None
    follows_task_id: Optional[str] = None
    time_zone: Optional[str] = None
    parallel_thread: bool = False
    private_chat: bool = False
    replied_message: Any = None
    knowledge_view: Any = None
    referenced_conversations: Sequence[Any] = ()
    attachments: Sequence[Mapping[str, Any]] = ()
    source_attachments: Sequence[Any] = ()
    reply_edge: Optional[str] = None
    root_request_blob: Optional[Mapping[str, Any]] = None


@dataclass(frozen=True)
class GatewayTaskAnswerDispatch:
    """Inputs for one protocol 1 ``task.answer`` dispatch from the gateway to the asking agent (C35)."""

    question_id: str
    task_id: str
    root_task_id: str
    person_ref: str
    request_id: str
    correlation_id: str
    asking_agent_id: Optional[str]
    asking_agent_role: str
    text: Optional[str] = None
    text_file: Optional[Mapping[str, Any]] = None
    attachments: Sequence[Mapping[str, Any]] = ()
    source_attachments: Sequence[Any] = ()
    selected_choice_ids: Sequence[str] = ()
    decision: Optional[str] = None
    replied_message: Any = None
    knowledge_view: Any = None
    referenced_conversations: Sequence[Any] = ()


@dataclass(frozen=True)
class GatewayDirectPublishResult:
    """Outcome of a direct signed JetStream publish for a gateway-owned kept result (C02)."""

    published: bool
    message_id: str
    idempotency_key: str
    subject: str
    reason: Optional[str] = None


@dataclass(frozen=True)
class GatewayCredentialFormResultDispatch:
    """Inputs for one protocol 1 ``credential.form.result`` dispatch to the current team lead."""

    result: Any
    manager_id: str
    correlation_id: Optional[str] = None
    session_key: Optional[str] = None
    delivery_ref: Optional[str] = None


@dataclass(frozen=True)
class GatewayToolSetupResultDispatch:
    """Inputs for one protocol 1 ``tool.setup.result`` dispatch to the current team lead."""

    result: Any
    manager_id: str
    correlation_id: Optional[str] = None
    session_key: Optional[str] = None
    delivery_ref: Optional[str] = None


@runtime_checkable
class GatewayProtocol1WorkPort(Protocol):
    """Outbound protocol 1 durable work operations needed by gateway application services."""

    async def send_task_request(self, dispatch: GatewayTaskRequestDispatch) -> Any: ...

    async def send_task_answer(
        self,
        dispatch: GatewayTaskAnswerDispatch,
        *,
        current_lead_id: Optional[str],
        is_agent_live: Callable[[str], bool],
    ) -> Any: ...

    async def send_delivery_receipt(self, dispatch: GatewayDeliveryReceiptDispatch) -> Any: ...

    async def send_access_resolved(self, dispatch: GatewayAccessResolvedDispatch) -> Any: ...

    async def send_credential_form_result(
        self,
        dispatch: GatewayCredentialFormResultDispatch,
    ) -> GatewayDirectPublishResult: ...

    async def send_tool_setup_result(
        self,
        dispatch: GatewayToolSetupResultDispatch,
    ) -> GatewayDirectPublishResult: ...

    async def upload_guidance_attachments(
        self,
        source_attachments: Sequence[Any],
        *,
        request_id: str,
        person_ref: str,
    ) -> Any: ...


__all__ = [
    "AccessDecisionPersonRefMissing",
    "AdminNotifyNoTarget",
    "GatewayAccessResolvedDispatch",
    "GatewayCredentialFormResultDispatch",
    "GatewayDeliveryReceiptDispatch",
    "GatewayDirectPublishResult",
    "GatewayProtocol1WorkPort",
    "GatewayTaskAnswerDispatch",
    "GatewayTaskRequestDispatch",
    "GatewayToolSetupResultDispatch",
    "TargetWorkerEndedError",
    "deterministic_access_decision_id",
]

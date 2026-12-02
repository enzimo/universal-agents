"""Application-layer port and dispatch value objects for protocol 1 gateway work.

Kept free of storage and transport imports so ``assistant_gateway.application.*``
services depend only on this boundary and never on concrete NATS or SQLite/PostgreSQL
modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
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
    replied_message: Any = None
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
    "AdminNotifyNoTarget",
    "GatewayCredentialFormResultDispatch",
    "GatewayDeliveryReceiptDispatch",
    "GatewayDirectPublishResult",
    "GatewayProtocol1WorkPort",
    "GatewayTaskAnswerDispatch",
    "GatewayTaskRequestDispatch",
    "GatewayToolSetupResultDispatch",
    "TargetWorkerEndedError",
]

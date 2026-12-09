"""Pure builders for protocol 1 gateway delivery receipts."""

from __future__ import annotations

from assistant_gateway.domain.protocol1_ports import GatewayDeliveryReceiptDispatch
from custom_messages.contracts.common_v1 import contract_sha256
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType


def _receipt_task_id(envelope: MessageEnvelope) -> str | None:
    content = envelope.msg_content
    meta = envelope.msg_meta
    if not getattr(meta, "conversation_id", None):
        return None
    if (
        isinstance(content, Task)
        and content.task_type == MessageMetaType.RESPONSE
        and getattr(meta, "requester_type", None)
        == RequesterType.TIMER_REQUESTER
    ):
        return content.task_id
    if isinstance(content, UserNotification) and content.source_task_id:
        return content.source_task_id
    return None


def is_receiptable_delivery(envelope: MessageEnvelope) -> bool:
    return _receipt_task_id(envelope) is not None


def build_protocol1_delivery_receipt_dispatch(
    *,
    envelope: MessageEnvelope,
    delivery_state: str,
    delivery_via: str,
) -> GatewayDeliveryReceiptDispatch | None:
    """Build a protocol 1 ``delivery.receipt`` dispatch without chat fields or transport I/O."""

    if not is_receiptable_delivery(envelope):
        return None
    meta = envelope.msg_meta or MessageMeta()
    conversation_id = str(getattr(meta, "conversation_id", "") or "").strip()
    task_id = _receipt_task_id(envelope)
    if not conversation_id or not task_id:
        return None
    delivered_message_id = str(getattr(envelope.msg_header, "message_id", "") or "").strip()
    if not delivered_message_id:
        return None
    receipt_id = "deliv_rcpt_" + contract_sha256(
        {
            "message_id": delivered_message_id,
            "task_id": task_id,
            "delivery_state": delivery_state,
            "delivery_via": delivery_via,
        }
    )
    gateway_context = getattr(meta, "gateway_context", None)
    schedule_id = getattr(gateway_context, "scheduled_job_id", None)
    return GatewayDeliveryReceiptDispatch(
        receipt_id=receipt_id,
        delivered_message_id=delivered_message_id,
        task_id=task_id,
        conversation_id=conversation_id,
        via=delivery_via,
        schedule_id=str(schedule_id).strip() if schedule_id else None,
    )

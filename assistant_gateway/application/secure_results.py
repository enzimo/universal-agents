"""Send a secure broker page's result to the task waiting for it.

Credential forms (``credential_workflow``) and tool setup pages
(``tool_setup``) finish in the person's browser. When one ends, the gateway
records that the chat request now waits for the resumed task's reply and
wakes the team lead with a signed protocol 1 frame (``credential.form.result``
or ``tool.setup.result``) carrying the secret-free result. Both workflows use
this one publisher, so the request record and the handling of a result that
cannot be sent stay the same.

A result is addressed when it is sent, to the team lead known at that
moment, and its protocol 1 idempotency key includes ``/audience/id`` so the
``Nats-Msg-Id`` names that lead: NATS drops a repeated id for its duplicate
window (600 seconds), so a result sent again to a replacement lead never
reuses the id of the copy sent to the old one, while a retry to the same
lead still counts as a repeat. When no lead is known the chat request is
left as it was; when a lead is known the request is recorded as waiting for
the result before the publish (so a fast reply is never overwritten), and a
publish that then fails (NATS disconnected) leaves it waiting for a result
that is still kept. Either way the caller keeps the result, and the chat
request never gets a finished status from it: a credential form's watcher
retries it, and a setup page's record keeps it until a lead is back
(``tool_setup.GatewayToolSetups.resend_kept_results``). Before, the
publisher wrote ``manager_unavailable`` onto the chat request, which counts
as finished although its task still ran, so the other setup pages' cards
disappeared and later pages were refused (incident 2026-11-14 follow-up).

"Sent" means the signed protocol 1 frame was accepted into JetStream for the
lead known then. A lead that stops before the gateway sees it leave the
team's records (``assistant_gateway.team_view.TeamLeadFollower``) can still
lose it, as it can lose any message the gateway sends it;
README_ARCHITECTURE.md lists the other such cases.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.request_service import (
    GatewayRequestService,
    request_task_ended,
)
from assistant_gateway.domain.protocol1_ports import (
    GatewayCredentialFormResultDispatch,
    GatewayProtocol1WorkPort,
    GatewayToolSetupResultDispatch,
)
# The chat request waits for a page the person is filling in.
from assistant_gateway.domain.request_state import REQUEST_STATUS_WAITING_FOR_CREDENTIAL
from assistant_gateway.domain.sessions import SessionRecord
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionResult,
    ToolSetupResultV1,
)

# The page ended; the chat request waits for the resumed task's reply.
REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT = "waiting_for_credential_result"
# How long to wait before sending a result again after a failed send, doubling
# up to the maximum (credential form watchers and kept setup page results).
SECURE_RESULT_RETRY_MIN_SECONDS = 1.0
SECURE_RESULT_RETRY_MAX_SECONDS = 30.0


def is_permanent_wire_error(error: BaseException) -> bool:
    """True when a protocol 1 result payload can never be encoded or signed (never transient)."""

    return isinstance(error, (ValueError, TypeError)) or any(
        cls.__name__ == "DurableOutboxError" for cls in type(error).__mro__
    )


class SendOutcome(StrEnum):
    """What one send of a result did (``event=gateway_secure_result_not_sent reason=...``)."""

    SENT = "sent"
    # No team lead is known, so there is nowhere to send it.
    NO_ROUTE = "no_route"
    # A lead is known but the publish failed (for example NATS is disconnected).
    PUBLISH_FAILED = "publish_failed"
    # Kept results on a gateway with a team view: a lead is routed (a route saved by the previous
    # run), but no team record the lead follower read names it yet, so nothing is published
    # (tool_setup.GatewayToolSetups and credential_workflow.GatewayCredentialWorkflow). With no
    # route at all the result gets NO_ROUTE as before. The publisher never returns it.
    LEAD_NOT_FROM_RECORDS = "lead_not_from_records"


@dataclass(frozen=True)
class GatewayCredentialWorkflowSettings:
    """Stable gateway identity and routing settings for broker workflows."""

    gateway_instance_name: str
    user_display_name: str
    assistant_display_name: str
    team_id: str
    response_route: str
    request_timezone: str
    poll_interval_seconds: float = 2.0


class SecureResultPublisher:
    """Wake the manager with one protocol 1 page result for the task that waits on it."""

    def __init__(
        self,
        *,
        settings: GatewayCredentialWorkflowSettings,
        manager_client: GatewayManagerClient,
        request_service: GatewayRequestService,
        protocol1_work: GatewayProtocol1WorkPort | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._manager_client = manager_client
        self._request_service = request_service
        self._protocol1_work = protocol1_work
        self._logger = logger or logging.getLogger(__name__)

    @property
    def route_known(self) -> bool:
        """Whether a team lead is known to send results to now."""

        return self._manager_client.manager_id is not None

    async def publish(
        self,
        result: Any,
        *,
        session: SessionRecord,
        correlation_id: str,
        conversation_id: str | None,
        request_kind: str,
        request_text: str,
        parent_task_id: str | None,
    ) -> SendOutcome:
        """Send the result to the team lead known now (module docstring) and say how the send went.

        A missing lead or a failed publish is logged and returned as the
        outcome, not raised. When a lead is known, the chat request is recorded
        as waiting for the resumed task's reply before the publish, so a fast
        reply cannot be overwritten by it; a failed publish leaves that waiting
        status (never a finished one) while the caller keeps the result. An
        error recording that wait (a database error) or a missing protocol 1
        bridge is raised: every caller keeps the result and logs it.
        """

        manager_id = self._manager_client.manager_id
        if manager_id is None:
            self._log_not_sent(SendOutcome.NO_ROUTE, result, session, correlation_id, request_kind)
            return SendOutcome.NO_ROUTE
        if not isinstance(result, (SecureCredentialCollectionResult, ToolSetupResultV1)):
            raise TypeError(
                "SecureResultPublisher only sends SecureCredentialCollectionResult or "
                f"ToolSetupResultV1, got {type(result).__name__}."
            )
        if self._protocol1_work is None:
            raise RuntimeError(
                f"Gateway protocol 1 work bridge is required to send {request_kind} "
                f"(result_id={result.get_id()})."
            )
        # Validate payload encoding and wire schema before updating the request record so
        # permanent encoding/schema errors propagate (never converted to PUBLISH_FAILED and
        # never head-of-line blocking newer kept setup results).
        self._validate_result_payload(result)
        # Never revive an already-ended RequestRecord back to waiting_for_credential_result
        # when publishing a refusal or late result (F4 / SEC-2).
        existing_request = self._request_service.get(correlation_id)
        if existing_request is None or not request_task_ended(existing_request):
            self._request_service.record(
                correlation_id=correlation_id,
                session_key=session.session_key,
                request_kind=request_kind,
                request_text=request_text,
                conversation_id=conversation_id,
                followup_to_task_id=parent_task_id,
                status=REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT,
            )
        try:
            if isinstance(result, SecureCredentialCollectionResult):
                dispatch_result = await self._protocol1_work.send_credential_form_result(
                    GatewayCredentialFormResultDispatch(
                        result=result,
                        manager_id=manager_id,
                        correlation_id=correlation_id,
                        session_key=session.session_key,
                    )
                )
            else:
                dispatch_result = await self._protocol1_work.send_tool_setup_result(
                    GatewayToolSetupResultDispatch(
                        result=result,
                        manager_id=manager_id,
                        correlation_id=correlation_id,
                        session_key=session.session_key,
                    )
                )
        except Exception as error:  # noqa: BLE001 - transient publish failure; the caller keeps the result and sends it again
            if is_permanent_wire_error(error):
                raise
            self._log_not_sent(
                SendOutcome.PUBLISH_FAILED, result, session, correlation_id, request_kind,
                manager_id=manager_id, error=error,
            )
            return SendOutcome.PUBLISH_FAILED
        if not bool(getattr(dispatch_result, "published", False)):
            reason = getattr(dispatch_result, "reason", None)
            self._log_not_sent(
                SendOutcome.PUBLISH_FAILED,
                result,
                session,
                correlation_id,
                request_kind,
                manager_id=manager_id,
                error_type=str(reason) if reason else None,
            )
            return SendOutcome.PUBLISH_FAILED
        return SendOutcome.SENT

    def _validate_result_payload(
        self,
        result: SecureCredentialCollectionResult | ToolSetupResultV1,
    ) -> None:
        validator = getattr(self._protocol1_work, "validate_secure_result", None)
        if callable(validator):
            validator(result)

    def _log_not_sent(
        self,
        outcome: SendOutcome,
        result: Any,
        session: SessionRecord,
        correlation_id: str,
        request_kind: str,
        *,
        manager_id: str | None = None,
        error: Exception | None = None,
        error_type: str | None = None,
    ) -> None:
        resolved_error_type = error_type or (type(error).__name__ if error is not None else None)
        self._logger.warning(
            "A secure page result was not sent to the team lead; its owner keeps it and sends it again. "
            "event=gateway_secure_result_not_sent reason=%s correlation_id=%s session_key=%s request_kind=%s "
            "result_id=%s manager_id=%s error_type=%s",
            outcome.value,
            correlation_id,
            session.session_key,
            request_kind,
            result.get_id(),
            manager_id or "-",
            resolved_error_type or "-",
        )


__all__ = [
    "GatewayCredentialWorkflowSettings",
    "REQUEST_STATUS_WAITING_FOR_CREDENTIAL",
    "REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT",
    "SECURE_RESULT_RETRY_MAX_SECONDS",
    "SECURE_RESULT_RETRY_MIN_SECONDS",
    "SecureResultPublisher",
    "SendOutcome",
    "is_permanent_wire_error",
]

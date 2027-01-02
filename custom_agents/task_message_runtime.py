"""Task request, response, query, and local execution-loop helpers.

Top-level task admission verifies authority tokens and schedule permits strictly via
``custom_agents.access_runtime.resolve_meta_identity_strict_async`` (preserving
``valid_at``/``reached_at`` = ``message_stored_at`` for redelivery and takeover, never
silently downgrading invalid tokens to ownerless work) and enforces
``access_control.ownership.task_request_access`` (gateway tokens) and
``access_control.ownership.scheduler_request_access`` (scheduler identities).
Refusals from a protocol 1 frame receiver raise ``DeliveryRefused("edge_not_allowed")``
before claiming custody; deferred synthetic escalations answer any waiting worker
question and return cleanly without blocking the lane; Decision 43 pool root tasks
refused after custody confirmation emit a failed ``task.result`` with their
``custody_token`` before removal.
"""

from __future__ import annotations

from custom_agents.strands_parts import task_strands_messages
from custom_messages.records.task_results import TaskResultUpdate

import asyncio
import inspect
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import partial
from typing import Any, Awaitable, Callable, Optional, Union


from custom_agents._ports import TURN_CONTEXT_PORT
from runtime_hosting.agent_execution import MAIN_LANE
from custom_agents.control_runtime import handle_interrupted_turn
from custom_agents.lease_loss_wind_down import may_start_next_task
from custom_agents._ports import PENDING_WORK_RUNTIME_PORT
from custom_agents._ports import TASK_FAILURE_REPLY_PORT, TASK_TERMINALIZATION_PORT
from custom_agents.delegated_work_runtime import send_task_claim
from custom_agents.task_custody import (
    CUSTODY_FINISHED_MEANWHILE,
    CustodyDecision,
    log_dropped_copy,
)
from custom_agents.task_custody import check_admission as check_task_custody
from storage.task_custody_repository import TaskCustodyFinished
from custom_agents.worker_handback_runtime import apply_redispatch_notice
from custom_agents.answer_files_helpers import QUESTION_ANSWER_MESSAGE_TYPE
from custom_agents.conversation_attachments import (
    TASK_NOT_FOUND_REASON,
    UploadFolder,
    admit_request_files,
    answer_files_check,
    log_refused_files,
    without_incoming_files_entries,
)
from custom_agents._ports import SENT_FILES_PORT
from custom_agents.conversation_runtime import (
    background_compaction_scheduler_for_agent,
    ensure_task_conversation_context,
    finalize_conversation_turn,
    record_task_conversation_history,
)
from custom_agents.history_cleanup import followup_conversation_deleted
from runtime_settings.message_routing import (
    build_outgoing_meta,
    construct_header,
    resolve_outgoing_routing,
)
from custom_agents.model_failover_runtime import ProviderFailoverRequeued
from custom_agents.runtime_budget_policy import runtime_pause_identity
from ua_kernel.ports.identity import IdentityRejected
from access_control.ownership import (
    OwnershipDecision,
    scheduler_request_access,
    task_request_access,
)
from custom_agents.access_runtime import (
    ensure_meta_issuer_known,
    resolve_meta_identity_strict_async,
)
from custom_messages.contracts.access_v2 import TaskContextV1
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.worker_handback_v1 import HANDBACK_REQUEST_FIELDS
from custom_messages.wire.authority_bindings import (
    GATEWAY_ISSUER_ROLE,
    SCHEDULER_ISSUER_ROLE,
)
from custom_agents.task_context_runtime import sign_system_escalation
from ua_kernel.provider_errors import PROVIDER_TIMEOUT_USER_MESSAGE
from storage.task_records import TaskInfo
from custom_agents.task_admission_runtime import report_failed_admission
from custom_agents._ports import TASK_QUEUE_RUNTIME_PORT
from custom_messages.contracts.runtime_snapshot_v3 import RecoverablePauseRecord
from custom_agents.task_steering_runtime import (
    consume_pending_proactive_guidance_message,
)
from custom_messages.wire_helpers import task_query_response_root_task_id, task_response_root_task_id
from custom_agents._ports import TASK_RESUME_RUNTIME_PORT
from ua_kernel.turn_errors import TurnActionRecoveryScheduled
from custom_agents.turn_failure_runtime import (
    fail_task_after_turn_error,
    release_orphaned_execution_slot,
    settle_failed_turn,
)
from custom_messages.contracts.credentials_v1 import (
    CREDENTIAL_DECLINED,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SignupAutomationRequest,
)
from custom_messages.contracts.envelope_v1 import CommsMessage, MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskAnswer, TaskSteering, TaskQuery
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RecoverablePauseTrigger,
    RuntimeBudgetPolicyMode,
    TaskHistoryImportance,
    TaskHistorySource,
    TaskHistoryType,
    RequesterType,
    TaskQueryDecision,
    TaskQueryReason,
)


# History event of a secure credential form's (or signup's) result reaching
# its waiting task; it ends the task's outside-result wait
# (``custom_agents.task_wait_reasons``).
SECURE_CREDENTIAL_RESULT_EVENT = "secure_credential_result"
# Recorded only after the task's terminal response or resume directive has
# succeeded so transient failures retry cleanly while post-completion duplicates
# are ignored (F5 / CON-1).
SECURE_CREDENTIAL_RESULT_HANDLED_EVENT = "secure_credential_result_handled"

_CREDENTIAL_DELETION_FLOWS = {
    "credential_deletion",
    "credential_delete",
    "delete_credential",
}
_CREDENTIAL_COLLECTION_FLOWS = {"", "credential_collection"}
_TERMINAL_CREDENTIAL_COLLECTION_STATUSES = {
    "credential_stored",
    "credential_unavailable",
}
_ORPHANED_CREDENTIAL_WORKFLOW_ERROR = (
    "The secure credential workflow completed after its originating task was no "
    "longer active."
)


def _is_timestamped_copy_of_error(value: str, error_message: str) -> bool:
    timestamp, separator, detail = str(value).partition(": ")
    if not separator or detail != error_message:
        return False
    try:
        datetime.fromisoformat(timestamp)
    except ValueError:
        return False
    return True


def _task_error_response_errors(
    existing_errors: Optional[list[str]],
    error_message: str,
) -> list[str]:
    """Build terminal errors while keeping the timeout response clean and singular."""

    if error_message != PROVIDER_TIMEOUT_USER_MESSAGE:
        errors = list(existing_errors or [])
        if error_message not in errors:
            errors.append(error_message)
        return errors

    errors = [
        str(existing)
        for existing in list(existing_errors or [])
        if str(existing) != error_message
        and not _is_timestamped_copy_of_error(str(existing), error_message)
    ]
    errors.append(error_message)
    return errors


async def _fail_delegated_subtask_after_pause_resolution(
    self,
    *,
    parent_task_id: str,
    pending_pause: RecoverablePauseRecord,
    decision: str,
    timestamp: str,
) -> None:
    """Terminalize a timed-out worker before the parent continues."""

    if (
        pending_pause.trigger != RecoverablePauseTrigger.DELEGATED_SUBTASK_TIMEOUT.value
        or not pending_pause.affected_subtask_id
    ):
        return
    subtask_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, pending_pause.affected_subtask_id
    )
    if subtask_info is None:
        return
    transitioned = await self.task_manager.operations_runtime.run(
        self.task_manager.runtime_operations_coordinator.try_transition_task_state,
        subtask_info.task.task_id,
        allowed_from={
            ProgressState.NOT_STARTED,
            ProgressState.PREPARING,
            ProgressState.ACCEPTED,
            ProgressState.IN_PROGRESS,
            ProgressState.WAITING,
            ProgressState.PAUSED,
            ProgressState.PARTIAL,
            ProgressState.RETRYING,
            ProgressState.UNDEFINED,
        },
        to_state=ProgressState.FAILED,
        timestamp=timestamp,
        reason=(
            "Requester resolved a delegated-subtask timeout and "
            "continued the parent without that worker result."
        ),
        source="runtime_pause_resolution",
    )
    if not transitioned:
        return
    subtask_info = (
        await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_info, pending_pause.affected_subtask_id
        )
        or subtask_info
    )
    timeout_summary = (
        "Delegated subtask timed out; requester chose "
        f"{decision}, so the parent task will decide whether to retry, "
        "narrow, redelegate, or complete with caveats."
    )
    subtask_info = await self.task_manager.operations_runtime.run(
        self.task_manager.update_task_result,
        subtask_info.task.task_id,
        TaskResultUpdate(
            errors=list(
                dict.fromkeys([*(subtask_info.task.errors or []), timeout_summary])
            )
        ),
    )
    if subtask_info is None:
        return
    await self.task_manager.operations_runtime.run(
        self.task_manager.bubble_subtask_result,
        parent_task_id,
        subtask_info.task.task_id,
    )
    await self.task_manager.operations_runtime.run(
        self.task_manager.append_history_entry,
        parent_task_id,
        timeout_summary,
        entry_type=TaskHistoryType.SUBTASK_EVENT,
        importance=TaskHistoryImportance.CRITICAL,
        timestamp=timestamp,
        agent_name=self.name,
        agent_id=self.id,
        related_task_id=subtask_info.task.task_id,
        details={
            "action": f"{decision}_after_user_guided_subtask_timeout",
            "subtask_id": subtask_info.task.task_id,
        },
    )


def _is_credential_deletion_result(
    credential_result: SecureCredentialCollectionResult,
) -> bool:
    flow = str((credential_result.metadata or {}).get("flow") or "").strip().lower()
    if flow in _CREDENTIAL_DELETION_FLOWS:
        return True
    if credential_result.status == "credential_deleted":
        return True
    failure_text = (
        f"{credential_result.message or ''}\n{credential_result.error or ''}".lower()
    )
    return (
        credential_result.status == "credential_unavailable"
        and "deletion" in failure_text
    )


def _credential_service_label(
    credential_result: SecureCredentialCollectionResult,
) -> str:
    """Return the request-owned service label used in user-facing copy."""

    for value in (credential_result.service_name, credential_result.display_name):
        label = " ".join(str(value or "").split()).strip(" .")
        if label:
            return label[:120]
    return ""


def _credential_service_suffix(
    credential_result: SecureCredentialCollectionResult,
) -> str:
    service_name = _credential_service_label(credential_result)
    return f" for {service_name}" if service_name else ""


def _credential_form_expired(
    credential_result: SecureCredentialCollectionResult,
) -> bool:
    failure_text = (
        f"{credential_result.error or ''}\n{credential_result.message or ''}".casefold()
    )
    return (
        "timed out before submission" in failure_text
        or "interactive response expired" in failure_text
        or "credential collection session expired" in failure_text
    )


def _credential_deletion_result_answer(
    credential_result: SecureCredentialCollectionResult,
) -> tuple[str, bool]:
    service_suffix = _credential_service_suffix(credential_result)
    if credential_result.status == "credential_deleted":
        return (
            f"Your saved credentials{service_suffix} were deleted successfully.",
            True,
        )

    if _credential_form_expired(credential_result):
        return (
            f"I couldn't delete your saved credentials{service_suffix} because "
            "the secure confirmation form expired. Nothing was changed. Please start the request again.",
            False,
        )
    return (
        f"I couldn't delete your saved credentials{service_suffix}. Nothing was changed.",
        False,
    )


def _credential_declined_answer(credential_result: SecureCredentialCollectionResult) -> str:
    """The person declined the broker's form: what did not happen, without asking to try again.

    A decline is the person's choice, so the task ends as completed with this
    answer, for every flow (collection, deletion, manual sign-up).
    """

    service_suffix = _credential_service_suffix(credential_result)
    if _is_credential_deletion_result(credential_result):
        return f"You declined the secure form, so your saved credentials{service_suffix} were not deleted."
    return f"You declined the secure form{service_suffix}, so nothing was stored."


def _is_terminal_credential_collection_result(
    credential_result: SecureCredentialCollectionResult,
) -> bool:
    flow = str((credential_result.metadata or {}).get("flow") or "").strip().lower()
    return (
        flow in _CREDENTIAL_COLLECTION_FLOWS
        and credential_result.status in _TERMINAL_CREDENTIAL_COLLECTION_STATUSES
    )


def _credential_collection_result_answer(
    credential_result: SecureCredentialCollectionResult,
) -> tuple[str, bool]:
    service_suffix = _credential_service_suffix(credential_result)
    if credential_result.status == "credential_stored":
        return f"Your credentials{service_suffix} were stored successfully.", True

    if _credential_form_expired(credential_result):
        return (
            f"I couldn't store your credentials{service_suffix} because the secure "
            "form expired before it was submitted. Please start the request again.",
            False,
        )
    return (
        f"I couldn't store your credentials{service_suffix}. Please try again.",
        False,
    )


def _credential_result_resume_directive(
    credential_result: SecureCredentialCollectionResult,
) -> str:
    """Build a secret-free instruction for signup and manual-flow continuation."""

    facts = {
        "kind": "secure_credential_workflow_result",
        "status": credential_result.status,
        "service_name": credential_result.service_name,
        "display_name": credential_result.display_name,
        "flow": str((credential_result.metadata or {}).get("flow") or ""),
        "error": credential_result.error,
    }
    return (
        "A trusted secure credential workflow returned the secret-free structured "
        "result below. Continue the original task from this result. Describe any "
        "user-visible outcome in short, natural language that names the service. "
        "Do not quote status identifiers, credential keys, broker metadata, opaque "
        "ids, or secret-handling mechanics. Do not repeat a completed collection or "
        "signup action. When the person declined the form, do not ask for it again in "
        "this task: say what could not be done without it. "
        "When the credential was stored, go on with the next step of "
        "the task, for example set_up_tools for the tool so the person chooses it in the "
        "account link form, then use the tool. Start a manual credential step "
        "only when the result explicitly requires manual signup and the original task "
        "still needs it.\n"
        f"Structured credential result: {json.dumps(facts, sort_keys=True)}"
    )


def _orphaned_credential_collection_response(
    credential_result: SecureCredentialCollectionResult,
) -> tuple[str, list[str]]:
    """Render a secret-free terminal result when the original task is gone."""

    if credential_result.status == CREDENTIAL_DECLINED:
        answer, succeeded = _credential_declined_answer(credential_result), False
    elif _is_credential_deletion_result(credential_result):
        answer, succeeded = _credential_deletion_result_answer(credential_result)
    elif _is_terminal_credential_collection_result(credential_result):
        answer, succeeded = _credential_collection_result_answer(credential_result)
    else:
        service_suffix = _credential_service_suffix(credential_result)
        answer = (
            f"The secure credential step{service_suffix} finished after its original "
            "request was no longer active. Send a new message to continue."
        )
        succeeded = False
    if succeeded:
        answer = f"{answer} Send a new message to continue the original request."
    return answer, [credential_result.error or _ORPHANED_CREDENTIAL_WORKFLOW_ERROR]


async def _publish_task_response(
    self,
    *,
    response_task: Task,
    incoming_header: MessageHeader,
    incoming_meta: MessageMeta,
) -> Task:
    """Publish one Task response through the original request route."""

    response_meta = await build_outgoing_meta(
        llm_meta=MessageMeta(conversation_id=incoming_meta.conversation_id),
        incoming_meta=incoming_meta,
        content=response_task,
        from_agent_name=self.name,
    )
    header = await construct_header(
        comms_message=CommsMessage(
            msg_content=response_task,
            msg_meta=response_meta,
        ),
        explicit_to_path=None,
        route_response_to_self=False,
        agent_id=self.id,
        team_id=self.team_id,
        named_agent_type_queue_map=self.named_agent_type_queue_map,
        agent_id_by_name=self.runtime_housekeeping.agent_id_by_name,
        logger=self.logger,
    )
    routing_key = await resolve_outgoing_routing(
        content=response_task,
        header=header,
        incoming_header=incoming_header,
        incoming_meta=incoming_meta,
        logger=self.logger,
        agent_id=self.id,
    )
    out_envelope = MessageEnvelope(
        msg_content=response_task,
        msg_meta=response_meta,
        msg_header=header,
    )
    from custom_agents.protocol1_work import send_agent_outbound

    await send_agent_outbound(
        self,
        message=out_envelope,
        routing_key=routing_key,
    )
    return response_task


async def _send_terminal_task_response(
    self,
    *,
    task_info: TaskInfo,
    answer: str,
    errors: list[str] | None = None,
) -> Task:
    response_task = Task(
        task_id=task_info.task.task_id,
        parent_task_id=task_info.task.parent_task_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement=task_info.task.problem_statement,
        answer=answer,
        errors=errors or None,
        task_plan=task_info.task.task_plan,
    )
    return await _publish_task_response(
        self,
        response_task=response_task,
        incoming_header=task_info.header,
        incoming_meta=task_info.meta,
    )


def _can_publish_orphaned_task_response(
    agent: Any,
    incoming_header: MessageHeader,
    incoming_meta: MessageMeta,
) -> bool:
    """True when an orphaned result carries enough route/delivery context to send a ``Task`` response.

    Protocol 1 ``credential.form.result`` and ``tool.setup.result`` frames carry no
    ``delivery_ref`` or reply route on the wire, so when their parent task is already
    gone we log and return cleanly instead of crashing in protocol 1 outbound dispatch
    or misrouting a reply to the gateway runtime id.
    """

    from custom_agents.protocol1_work import _is_gateway_outbound_route

    reply_route = str(getattr(incoming_header, "response_routing_key", "") or "").strip()
    sender_route = str(getattr(incoming_header, "from_agent_id", "") or "").strip()
    requester_type = getattr(incoming_meta, "requester_type", None)
    gw_ctx = getattr(incoming_meta, "gateway_context", None)
    delivery_ref = str(getattr(gw_ctx, "delivery_ref", "") or "").strip()

    if requester_type == RequesterType.USER_REQUESTER:
        if not reply_route:
            return False
        if _is_gateway_outbound_route(agent, reply_route):
            return bool(delivery_ref)
        return True
    if not reply_route and not sender_route:
        return False
    effective_route = reply_route or sender_route
    if _is_gateway_outbound_route(agent, effective_route):
        return bool(delivery_ref)
    return True


def _history_has_credential_event(
    entries: Any,
    *,
    event_names: tuple[str, ...],
    credential_request_id: str,
) -> bool:
    return any(
        (entry.details or {}).get("event") in event_names
        and (entry.details or {}).get("credential_request_id") == credential_request_id
        for entry in (entries or ())
    )


PEER_QUESTION_RETRY_INITIAL_DELAY_SECONDS = 15.0
PEER_QUESTION_RETRY_MAX_DELAY_SECONDS = 60.0
PEER_QUESTION_RETRY_DEFAULT_MAX_ATTEMPTS = 4


def _fetch_archived_task_history(get_entries: Any, parent_task_id: str) -> Any:
    try:
        sig = inspect.signature(get_entries)
        supports_all = "include_all_agents" in sig.parameters or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
        )
    except (TypeError, ValueError):
        supports_all = False
    if supports_all:
        return get_entries(parent_task_id, limit=None, include_all_agents=True)
    return get_entries(parent_task_id, limit=None)


async def _credential_result_already_recorded(
    agent: Any,
    *,
    parent_task_id: str,
    credential_request_id: str,
    parent_task_info: Any,
) -> bool:
    """True when ``credential_request_id`` has already been completely handled for ``parent_task_id``.

    For an active task, checks only ``SECURE_CREDENTIAL_RESULT_HANDLED_EVENT`` (written after
    sending the terminal response or resuming the task) so a crash or transient error mid-handler
    retries cleanly instead of stranding the waiting task (F5 / CON-1). For an archived task
    (``parent_task_info is None``), looks up across all team leads (``include_all_agents=True``)
    and treats either ``SECURE_CREDENTIAL_RESULT_HANDLED_EVENT`` or ``SECURE_CREDENTIAL_RESULT_EVENT``
    as handled since the task already completed and archived (C06, F5).
    """

    if parent_task_info is not None:
        entries = list(getattr(parent_task_info.task, "execution_history", None) or ())
        return _history_has_credential_event(
            entries,
            event_names=(SECURE_CREDENTIAL_RESULT_HANDLED_EVENT,),
            credential_request_id=credential_request_id,
        )
    get_entries = getattr(agent.task_manager, "get_task_history_entries", None)
    if not callable(get_entries):
        return False
    entries = list(
        await agent.task_manager.operations_runtime.run(
            partial(_fetch_archived_task_history, get_entries, parent_task_id)
        )
        or ()
    )
    return _history_has_credential_event(
        entries,
        event_names=(SECURE_CREDENTIAL_RESULT_HANDLED_EVENT, SECURE_CREDENTIAL_RESULT_EVENT),
        credential_request_id=credential_request_id,
    )


async def _record_credential_result_event(
    agent: Any,
    *,
    parent_task_id: str,
    credential_result: SecureCredentialCollectionResult,
    timestamp: str,
    existing_entries: Any,
) -> bool:
    """Append ``SECURE_CREDENTIAL_RESULT_EVENT`` once for model/wait-reason visibility; return whether written."""

    if _history_has_credential_event(
        existing_entries,
        event_names=(SECURE_CREDENTIAL_RESULT_EVENT,),
        credential_request_id=credential_result.credential_request_id,
    ):
        return False
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        parent_task_id,
        f"Secure credential result for {credential_result.credential_key}: {credential_result.status}.",
        source=TaskHistorySource.SYSTEM,
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=timestamp,
        related_task_id=credential_result.credential_request_id,
        details={
            "event": SECURE_CREDENTIAL_RESULT_EVENT,
            "credential_request_id": credential_result.credential_request_id,
            "credential_key": credential_result.credential_key,
            "status": credential_result.status,
            "metadata": credential_result.metadata,
            "broker_session_id": credential_result.broker_session_id,
            "error": credential_result.error,
        },
    )
    return True


async def _record_credential_result_handled(
    agent: Any,
    *,
    parent_task_id: str,
    credential_result: SecureCredentialCollectionResult,
    timestamp: str,
) -> None:
    """Append ``SECURE_CREDENTIAL_RESULT_HANDLED_EVENT`` once the task is still active after handling."""

    still_active = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_info, parent_task_id
    )
    if still_active is None:
        return
    if _history_has_credential_event(
        getattr(still_active.task, "execution_history", None),
        event_names=(SECURE_CREDENTIAL_RESULT_HANDLED_EVENT,),
        credential_request_id=credential_result.credential_request_id,
    ):
        return
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        parent_task_id,
        f"Handled secure credential result for {credential_result.credential_key}: {credential_result.status}.",
        source=TaskHistorySource.SYSTEM,
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.LOW,
        timestamp=timestamp,
        related_task_id=credential_result.credential_request_id,
        details={
            "event": SECURE_CREDENTIAL_RESULT_HANDLED_EVENT,
            "credential_request_id": credential_result.credential_request_id,
            "credential_key": credential_result.credential_key,
            "status": credential_result.status,
        },
    )


async def handle_secure_credential_collection_result(
    self,
    credential_result: SecureCredentialCollectionResult,
    incoming_msg_header: MessageHeader,
    incoming_msg_meta: MessageMeta,
):
    """Resume a task after broker-owned credential collection completes."""
    parent_task_id = credential_result.parent_task_id
    self.logger.info(
        "[%s] Received secure credential result %s status=%s parent_task_id=%s credential_key=%s.",
        self.id,
        credential_result.credential_request_id,
        credential_result.status,
        parent_task_id,
        credential_result.credential_key,
    )
    if not parent_task_id:
        self.logger.error(
            "[%s] Secure credential result %s lacks parent_task_id. Closing the "
            "requester continuation without resuming a task.",
            self.id,
            credential_result.credential_request_id,
        )
        if not _can_publish_orphaned_task_response(self, incoming_msg_header, incoming_msg_meta):
            self.logger.warning(
                "[%s] Orphaned secure credential result %s has no delivery_ref or reply route; "
                "skipping task.result. event=secure_credential_result_orphaned_unroutable",
                self.id,
                credential_result.credential_request_id,
            )
            return
        answer, errors = _orphaned_credential_collection_response(credential_result)
        await _publish_task_response(
            self,
            response_task=Task(
                task_id=credential_result.credential_request_id,
                task_type=MessageMetaType.RESPONSE,
                answer=answer,
                errors=errors,
            ),
            incoming_header=incoming_msg_header,
            incoming_meta=incoming_msg_meta,
        )
        return

    parent_task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, parent_task_id
    )
    if await _credential_result_already_recorded(
        self,
        parent_task_id=parent_task_id,
        credential_request_id=credential_result.credential_request_id,
        parent_task_info=parent_task_info,
    ):
        self.logger.info(
            "[%s] Ignoring duplicate secure credential result %s for parent_task_id=%s "
            "(already recorded in task history). event=secure_credential_result_duplicate_ignored",
            self.id,
            credential_result.credential_request_id,
            parent_task_id,
        )
        return

    if not parent_task_info:
        self.logger.error(
            "[%s] Parent task %s for secure credential result %s was not active. "
            "Closing the requester continuation without reviving the task.",
            self.id,
            parent_task_id,
            credential_result.credential_request_id,
        )
        if not _can_publish_orphaned_task_response(self, incoming_msg_header, incoming_msg_meta):
            self.logger.warning(
                "[%s] Orphaned secure credential result %s for missing parent_task_id=%s has no "
                "delivery_ref or reply route; skipping task.result. "
                "event=secure_credential_result_orphaned_unroutable",
                self.id,
                credential_result.credential_request_id,
                parent_task_id,
            )
            return
        answer, errors = _orphaned_credential_collection_response(credential_result)
        await _publish_task_response(
            self,
            response_task=Task(
                task_id=parent_task_id,
                task_type=MessageMetaType.RESPONSE,
                answer=answer,
                errors=errors,
            ),
            incoming_header=incoming_msg_header,
            incoming_meta=incoming_msg_meta,
        )
        return

    is_terminal = getattr(self.task_manager, "is_terminal_state", None)
    if callable(is_terminal) and await self.task_manager.operations_runtime.run(
        is_terminal, parent_task_info.state
    ):
        self.logger.warning(
            "[%s] Parent task %s for secure credential result %s is already in terminal state %s; "
            "closing without resuming the task. event=secure_credential_result_terminal_task",
            self.id,
            parent_task_id,
            credential_result.credential_request_id,
            parent_task_info.state,
        )
        now_ts = datetime.now(timezone.utc).isoformat()
        if _can_publish_orphaned_task_response(self, parent_task_info.header, parent_task_info.meta):
            answer, errors = _orphaned_credential_collection_response(credential_result)
            await _publish_task_response(
                self,
                response_task=Task(
                    task_id=parent_task_id,
                    task_type=MessageMetaType.RESPONSE,
                    answer=answer,
                    errors=errors,
                ),
                incoming_header=parent_task_info.header,
                incoming_meta=parent_task_info.meta,
            )
        else:
            self.logger.warning(
                "[%s] Terminal parent task %s for secure credential result %s has no delivery_ref "
                "or reply route; skipping task.result. event=secure_credential_result_orphaned_unroutable",
                self.id,
                parent_task_id,
                credential_result.credential_request_id,
            )
        await _record_credential_result_event(
            self,
            parent_task_id=parent_task_id,
            credential_result=credential_result,
            timestamp=now_ts,
            existing_entries=getattr(parent_task_info.task, "execution_history", None),
        )
        await _record_credential_result_handled(
            self,
            parent_task_id=parent_task_id,
            credential_result=credential_result,
            timestamp=now_ts,
        )
        return

    now_ts = datetime.now(timezone.utc).isoformat()
    existing_history = list(getattr(parent_task_info.task, "execution_history", None) or ())

    terminal_result_kind: Optional[str] = None
    terminal_succeeded = False
    terminal_answer = ""
    if credential_result.continue_task:
        # The task has more to do after the form (it said so in its request):
        # it resumes through the model below instead of ending here.
        pass
    elif credential_result.status == CREDENTIAL_DECLINED:
        terminal_result_kind = "declined credential form"
        terminal_answer, terminal_succeeded = _credential_declined_answer(credential_result), True
    elif _is_credential_deletion_result(credential_result):
        terminal_result_kind = "credential deletion"
        terminal_answer, terminal_succeeded = _credential_deletion_result_answer(
            credential_result
        )
    elif _is_terminal_credential_collection_result(credential_result):
        terminal_result_kind = "credential collection"
        terminal_answer, terminal_succeeded = _credential_collection_result_answer(
            credential_result
        )

    if terminal_result_kind is not None:
        errors = (
            None
            if terminal_succeeded
            else [
                credential_result.error or credential_result.message or terminal_answer
            ]
        )
        response_task = await _send_terminal_task_response(
            self,
            task_info=parent_task_info,
            answer=terminal_answer,
            errors=errors,
        )
        recorded_event = await _record_credential_result_event(
            self,
            parent_task_id=parent_task_id,
            credential_result=credential_result,
            timestamp=now_ts,
            existing_entries=existing_history,
        )
        if recorded_event and self.stores.conversation_store and getattr(
            parent_task_info.meta, "conversation_id", None
        ):
            await self.task_manager.operations_runtime.run(
                self.stores.conversation_store.append_clarification,
                task_id=parent_task_id,
                message=(
                    f"secure credential result for {credential_result.credential_key}: "
                    f"{credential_result.status}. {credential_result.message}"
                ).strip(),
            )
        parent_task_info = await self.task_manager.operations_runtime.run(
            self.task_manager.update_task_result,
            parent_task_info.task.task_id,
            TaskResultUpdate(answer=response_task.answer),
        )
        if parent_task_info is None:
            return
        if response_task.errors:
            parent_task_info = await self.task_manager.operations_runtime.run(
                self.task_manager.update_task_result,
                parent_task_info.task.task_id,
                TaskResultUpdate(errors=list(response_task.errors)),
            )
            if parent_task_info is None:
                return
        if terminal_succeeded:
            await finalize_conversation_turn(
                conversation_store=self.stores.conversation_store,
                conversation_compactor=self.stores.conversation_compactor,
                conversation_artifact_offloader=self.stores.conversation_artifact_offloader,
                strands_messages=task_strands_messages(parent_task_info.task.task_id),
                task_manager=self.task_manager,
                task_info=parent_task_info,
                task_status=ProgressState.COMPLETED.value,
                logger=self.logger,
                agent_id=self.id,
                team_id=self.team_id,
                named_agent_type=self.named_agent_type,
                summary_generator=self.stores.conversation_summary_generator,
                publish=getattr(self, "_publish_turn_outbound", None),
                agent_name=getattr(self, "name", None),
                schedule_background=background_compaction_scheduler_for_agent(self),
                agent=self,
            )
            await self.notify_context_after_turn(
                task_info=parent_task_info,
                task_status=ProgressState.COMPLETED.value,
            )
            await self._complete_task_and_schedule_aar_review(parent_task_id, now_ts)
        else:
            failure_summary = (
                credential_result.error or credential_result.message or terminal_answer
            )
            outcome = await TASK_TERMINALIZATION_PORT.require().run_fail_task(
                self,
                parent_task_id,
                failure_summary,
                now_ts,
                post_write_event="credential_result_fail_post_write_error",
                custody_moved_event="credential_result_fail_custody_moved",
                defer_archive_until_notified=False,
                requester_notified=True,
            )
            if outcome.terminalized and not outcome.custody_lost:
                # Response was already sent above; record notification if task stays unarchived.
                await TASK_FAILURE_REPLY_PORT.require().mark_requester_notified_best_effort(
                    self,
                    self.task_manager,
                    parent_task_id,
                    finish_archive=False,
                )
            await finalize_conversation_turn(
                conversation_store=self.stores.conversation_store,
                conversation_compactor=self.stores.conversation_compactor,
                conversation_artifact_offloader=self.stores.conversation_artifact_offloader,
                strands_messages=task_strands_messages(parent_task_info.task.task_id),
                task_manager=self.task_manager,
                task_info=parent_task_info,
                task_status=ProgressState.FAILED.value,
                logger=self.logger,
                agent_id=self.id,
                team_id=self.team_id,
                named_agent_type=self.named_agent_type,
                summary_generator=self.stores.conversation_summary_generator,
                schedule_background=background_compaction_scheduler_for_agent(self),
                agent=self,
            )
            await self.notify_context_after_turn(
                task_info=parent_task_info,
                task_status=ProgressState.FAILED.value,
            )
            if outcome.terminalized and not outcome.custody_lost:
                await TASK_FAILURE_REPLY_PORT.require().mark_turn_finalized_best_effort(
                    self,
                    self.task_manager,
                    parent_task_id,
                    custody_moved_event="credential_result_fail_custody_moved",
                )
        await _record_credential_result_handled(
            self,
            parent_task_id=parent_task_id,
            credential_result=credential_result,
            timestamp=now_ts,
        )
        self.logger.info(
            "[%s] Handled %s result %s status=%s as terminal task response for parent_task_id=%s.",
            self.id,
            terminal_result_kind,
            credential_result.credential_request_id,
            credential_result.status,
            parent_task_id,
        )
        return

    recorded_event = await _record_credential_result_event(
        self,
        parent_task_id=parent_task_id,
        credential_result=credential_result,
        timestamp=now_ts,
        existing_entries=existing_history,
    )
    if recorded_event and self.stores.conversation_store and getattr(
        parent_task_info.meta, "conversation_id", None
    ):
        await self.task_manager.operations_runtime.run(
            self.stores.conversation_store.append_clarification,
            task_id=parent_task_id,
            message=(
                f"secure credential result for {credential_result.credential_key}: "
                f"{credential_result.status}. {credential_result.message}"
            ).strip(),
        )
    await TASK_RESUME_RUNTIME_PORT.require().resume_task_with_directive(
        self,
        parent_task_info,
        _credential_result_resume_directive(credential_result),
    )
    await _record_credential_result_handled(
        self,
        parent_task_id=parent_task_id,
        credential_result=credential_result,
        timestamp=now_ts,
    )


async def _resolve_inbound_peer_query_context(
    self: Any,
    task_query_msg: TaskQuery,
    incoming_msg_header: MessageHeader,
    incoming_msg_meta: MessageMeta,
) -> tuple[bool, MessageMeta, Optional[str]]:
    """Resolve verified inbound peer-question metadata and this worker's own active local task id."""

    if task_query_msg.query_type != MessageMetaType.REQUEST:
        return False, incoming_msg_meta, None
    from custom_agents.protocol1_delegation import (
        load_trusted_peer_question_metadata,
        sanitize_wire_peer_edge,
    )

    peer_edge_meta = getattr(incoming_msg_meta, "peer_edge", None)
    trusted_peer = await asyncio.to_thread(
        load_trusted_peer_question_metadata,
        self,
        question_id=task_query_msg.task_query_id,
    )
    is_peer_req = isinstance(peer_edge_meta, dict) and bool(peer_edge_meta.get("answering_peer_question"))
    effective_meta = incoming_msg_meta
    preferred_local_id = (
        str(trusted_peer.get("local_task_id") or "").strip() or None
        if isinstance(trusted_peer, dict)
        else None
    )
    if not is_peer_req and isinstance(trusted_peer, dict) and isinstance(trusted_peer.get("peer_edge"), dict):
        restored_edge = {
            **sanitize_wire_peer_edge(trusted_peer["peer_edge"], swap_endpoints=False),
            "answering_peer_question": True,
            "sender_agent_id": str(
                trusted_peer.get("sender_agent_id")
                or getattr(incoming_msg_header, "from_agent_id", "")
                or ""
            ),
            "asking_task_id": str(
                trusted_peer.get("asking_task_id") or task_query_msg.parent_task_id or ""
            ),
            "purpose_type": str(trusted_peer.get("purpose_type") or "input"),
        }
        effective_meta = incoming_msg_meta.model_copy(update={"peer_edge": restored_edge}, deep=True)
        peer_edge_meta = restored_edge
        is_peer_req = True
    if not is_peer_req:
        return False, incoming_msg_meta, None

    root_id = str((peer_edge_meta or {}).get("root_task_id") or "").strip()
    local_task_id: Optional[str] = None
    if root_id:
        active_local = await self.task_manager.operations_runtime.run(
            self.task_manager.list_tasks_for_root,
            root_id,
            active_only=True,
        )
        if preferred_local_id:
            for info in active_local or ():
                if info.task.task_id == preferred_local_id:
                    local_task_id = preferred_local_id
                    break
        if local_task_id is None and active_local:
            local_task_id = active_local[0].task.task_id
    return True, effective_meta, local_task_id


def _has_existing_peer_reply_outbox_action(task_manager: Any, question_id: str) -> bool:
    """Return True if an active or completed peer-reply outbox action already exists for ``question_id``."""

    clean_qid = str(question_id or "").strip()
    if not clean_qid or task_manager is None:
        return False
    exec_state = getattr(task_manager, "execution_state", None)
    outbox = getattr(exec_state, "turn_action_outbox", None) if exec_state is not None else None
    if not isinstance(outbox, Mapping):
        return False
    for record in outbox.values():
        payload = getattr(record, "payload_json", None)
        peer_ctx = payload.get("peer_question_context") if isinstance(payload, Mapping) else None
        if not isinstance(peer_ctx, Mapping):
            continue
        if str(peer_ctx.get("question_id") or "").strip() != clean_qid:
            continue
        status = str(getattr(record, "status", "") or "").strip().lower()
        if status != "failed":
            return True
    return False


async def _peer_question_already_handled(self: Any, question_id: str) -> bool:
    """Return True when a saved peer question is already answered/closed or owns a reply outbox batch."""

    from custom_agents.protocol1_delegation import load_trusted_peer_question_metadata

    stored = await asyncio.to_thread(
        load_trusted_peer_question_metadata,
        self,
        question_id=question_id,
    )
    if isinstance(stored, Mapping):
        state = str(stored.get("state") or "").strip().lower()
        if state in {"answered", "closed"}:
            self.logger.info(
                "Skipped already-settled peer TaskQuery replay. "
                "event=peer_question_already_settled agent_id=%s question_id=%s state=%s",
                self.id,
                question_id,
                state,
            )
            return True
    has_batch = await self.task_manager.operations_runtime.run(
        partial(_has_existing_peer_reply_outbox_action, self.task_manager),
        question_id,
    )
    if has_batch:
        self.logger.info(
            "Skipped peer TaskQuery replay because a peer-reply outbox batch already exists. "
            "event=peer_question_reply_batch_exists agent_id=%s question_id=%s",
            self.id,
            question_id,
        )
        return True
    return False


def _is_confirmed_execution_cancelled(task_manager: Any, task_id: str) -> bool:
    """Return True only when durable cancellation is confirmed without failing closed."""

    is_cancelled_fn = getattr(task_manager, "is_execution_cancelled", None)
    if not callable(is_cancelled_fn):
        return False
    try:
        params = inspect.signature(is_cancelled_fn).parameters
        supports_fail_closed = "fail_closed" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
    except (TypeError, ValueError):
        supports_fail_closed = True
    try:
        if supports_fail_closed:
            return bool(is_cancelled_fn(task_id, fail_closed=False))
        return bool(is_cancelled_fn(task_id))
    except Exception as exc:
        logger = getattr(task_manager, "logger", None)
        if logger is not None:
            logger.warning(
                "Confirming cancellation lookup failed while handling TaskQuery claim refusal; "
                "treating stop as unconfirmed. event=task_query_claim_cancel_confirm_failed "
                "task_id=%s error_type=%s",
                task_id,
                type(exc).__name__,
            )
        return False


def _requeue_parent_after_unconfirmed_claim_refusal(
    task_manager: Any,
    parent_task_id: str,
    now_ts: str,
) -> str:
    """Leave a live task runnable when claim refusal is not a confirmed cancellation."""

    live: Optional[TaskInfo] = task_manager.get_task_info(parent_task_id)
    if live is None:
        return "task_missing"
    if task_manager.is_terminal_state(live.state):
        return f"task_terminal:{live.state.value}"
    if _is_confirmed_execution_cancelled(task_manager, parent_task_id):
        return "execution_cancelled"
    if live.state != ProgressState.ACCEPTED and not task_manager.update_main_task_state(
        parent_task_id,
        ProgressState.ACCEPTED,
        now_ts,
    ):
        after_move: Optional[TaskInfo] = task_manager.get_task_info(parent_task_id)
        if after_move is None:
            return "task_missing"
        if task_manager.is_terminal_state(after_move.state):
            return f"task_terminal:{after_move.state.value}"
        return "requeue_state_rejected"
    if task_manager.enqueue_task(parent_task_id, front=True):
        return "cancellation_check_failed_requeued"
    return "cancellation_check_failed_not_enqueued"


def _claim_parent_for_task_query_turn(
    task_manager: Any,
    parent_task_id: str,
    now_ts: str,
) -> tuple[Optional[TaskInfo], Optional[str]]:
    """Claim ``parent_task_id`` as ``IN_PROGRESS`` on the task lane before running its query-answer turn.

    Must run on ``task_manager.operations_runtime``. Refuses missing, terminal, or
    confirmed-cancelled tasks, and moves ``WAITING`` / ``PAUSED`` / ``ACCEPTED``
    parents to ``IN_PROGRESS`` (removing any queued priority-steering entry
    atomically and claiming the main slot only when the task belongs to
    ``MAIN_LANE``). When a transient cancellation-store error causes fail-closed
    refusal for a live task, leaves the task runnable (``ACCEPTED`` +
    ``enqueue_task(front=True)``) so the next drain retries the claim instead of
    stranding an already-recorded answer.
    """

    current: Optional[TaskInfo] = task_manager.get_task_info(parent_task_id)
    if current is None:
        return None, "task_missing"
    if task_manager.is_terminal_state(current.state):
        return None, f"task_terminal:{current.state.value}"
    if current.state in {
        ProgressState.WAITING,
        ProgressState.PAUSED,
        ProgressState.ACCEPTED,
    }:
        if not task_manager.update_main_task_state(
            parent_task_id,
            ProgressState.IN_PROGRESS,
            now_ts,
        ):
            reason = _requeue_parent_after_unconfirmed_claim_refusal(
                task_manager, parent_task_id, now_ts
            )
            return None, reason
        refreshed: Optional[TaskInfo] = task_manager.get_task_info(parent_task_id)
        if refreshed is None:
            return None, "task_missing"
        return refreshed, None
    if task_manager.is_execution_cancelled(parent_task_id):
        reason = _requeue_parent_after_unconfirmed_claim_refusal(
            task_manager, parent_task_id, now_ts
        )
        return None, reason
    return current, None


async def _handle_task_query_message(
    self: Any,
    task_query_msg: TaskQuery,
    incoming_msg_header: MessageHeader,
    incoming_msg_meta: MessageMeta,
    *,
    from_runtime_mailbox: bool = False,
    message_stored_at: Optional[datetime] = None,
) -> None:
    """Handle a TaskQuery as the handling of its parent task (or local root task for peer questions)."""

    is_peer_req, resolved_meta, local_task_id = await _resolve_inbound_peer_query_context(
        self,
        task_query_msg,
        incoming_msg_header,
        incoming_msg_meta,
    )
    if is_peer_req:
        if await _peer_question_already_handled(self, task_query_msg.task_query_id):
            return
        if not local_task_id:
            self.logger.warning(
                "[%s] Discarded inbound peer TaskQuery %s because no active local task remains for root_task_id=%s.",
                self.id,
                task_query_msg.task_query_id,
                (getattr(resolved_meta, "peer_edge", None) or {}).get("root_task_id", "-"),
            )
            return
        with TURN_CONTEXT_PORT.require().task_work(local_task_id) as work:
            work.peer_answer_turn = True
            await _handle_task_query_for_parent(
                self,
                task_query_msg,
                incoming_msg_header,
                resolved_meta,
                from_runtime_mailbox=from_runtime_mailbox,
                message_stored_at=message_stored_at,
                peer_local_task_id=local_task_id,
            )
        return

    with TURN_CONTEXT_PORT.require().task_work(task_query_msg.parent_task_id):
        await _handle_task_query_for_parent(
            self,
            task_query_msg,
            incoming_msg_header,
            incoming_msg_meta,
            from_runtime_mailbox=from_runtime_mailbox,
            message_stored_at=message_stored_at,
        )


async def _handle_task_query_for_parent(
    self,
    task_query_msg: TaskQuery,
    incoming_msg_header: MessageHeader,
    incoming_msg_meta: MessageMeta,
    *,
    from_runtime_mailbox: bool = False,
    message_stored_at: Optional[datetime] = None,
    peer_local_task_id: Optional[str] = None,
):
    """
    Receives and handles a TaskQuery message.

    TaskQuery messages allow agents to communicate (request/response) about a specific task
    to seek clarification or provide updates. The conversation history is tracked within
    the TaskQuery object and associated with the parent task.

    Args:
        task_query_msg (TaskQuery): The incoming TaskQuery message.
        incoming_msg_header (MessageHeader): The header of the incoming message.
        incoming_msg_meta (MessageMeta): The metadata of the incoming message.
    """
    self.logger.info(
        f"[{self.id}] Received TaskQuery {task_query_msg.task_query_id} of type {task_query_msg.query_type} for parent task {task_query_msg.parent_task_id}."
    )

    parent_task_id = task_query_msg.parent_task_id
    if not parent_task_id:
        self.logger.error(
            f"[{self.id}] TaskQuery {task_query_msg.task_query_id} lacks a parent_task_id. Discarding."
        )
        return

    if (
        task_query_msg.query_type == MessageMetaType.RESPONSE
        and not from_runtime_mailbox
    ):
        root_task_id = task_query_response_root_task_id(
            self.task_manager.runtime_operations_coordinator.resolve_root_task_id, task_query_msg
        )
        if await self.task_manager.operations_runtime.run(
            self.get_runtime_coordinator().defer_envelope_if_blocked,
            root_task_id=root_task_id,
            event_type="task_query_response",
            event_class="deferrable",
            content=task_query_msg,
            header=incoming_msg_header,
            meta=incoming_msg_meta,
            related_task_id=task_query_msg.task_query_id,
        ):
            return

    parent_task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, parent_task_id
    )
    if task_query_msg.query_type == MessageMetaType.REQUEST:
        is_peer_req, resolved_meta, resolved_local_id = await _resolve_inbound_peer_query_context(
            self,
            task_query_msg,
            incoming_msg_header,
            incoming_msg_meta,
        )
        if is_peer_req:
            if await _peer_question_already_handled(self, task_query_msg.task_query_id):
                return
            effective_local_id = peer_local_task_id or resolved_local_id
            peer_edge_meta = getattr(resolved_meta, "peer_edge", None) or {}
            root_id = str(peer_edge_meta.get("root_task_id") or "").strip()
            if not effective_local_id:
                self.logger.warning(
                    "[%s] Discarded inbound peer TaskQuery %s because no active local task remains for root_task_id=%s.",
                    self.id,
                    task_query_msg.task_query_id,
                    root_id or "-",
                )
                return
            from custom_agents._ports import PENDING_WORK_RUNTIME_PORT
            from custom_agents.protocol1_delegation import peer_question_retry_remaining_seconds
            from ua_kernel.turn_errors import PeerQuestionRetryDeferred

            remaining_delay = await asyncio.to_thread(
                peer_question_retry_remaining_seconds,
                self,
                question_id=task_query_msg.task_query_id,
            )
            if remaining_delay > 0.0:
                try:
                    PENDING_WORK_RUNTIME_PORT.require().schedule_peer_retry_wake(
                        self, remaining_delay
                    )
                except Exception as wake_exc:  # noqa: BLE001
                    self.logger.debug(
                        "Skipped scheduling deferred wake for peer question backoff: %s",
                        wake_exc,
                    )
                raise PeerQuestionRetryDeferred(
                    delay_seconds=remaining_delay,
                    message=f"Peer question {task_query_msg.task_query_id} waiting for retry deadline",
                )
            peer_ledger = getattr(self, "peer_exchange_ledger", None)
            if peer_ledger is not None and root_id:
                peer_ledger.record_question(
                    root_task_id=root_id,
                    question_id=task_query_msg.task_query_id,
                    sender_agent_id=str(
                        peer_edge_meta.get("sender_agent_id")
                        or getattr(incoming_msg_header, "from_agent_id", "")
                        or ""
                    ),
                    sender_agent_type=str(peer_edge_meta.get("sender_agent_type") or ""),
                    target_agent_id=str(getattr(self, "id", "") or ""),
                    target_agent_type=str(
                        peer_edge_meta.get("target_agent_type")
                        or getattr(self, "named_agent_type", "")
                        or ""
                    ),
                    question_text=str(task_query_msg.message or ""),
                    purpose=str(peer_edge_meta.get("purpose_type") or "input"),
                    topology=str(peer_edge_meta.get("topology") or "all_peers"),
                    finding_refs=peer_edge_meta.get("finding_refs") or (),
                )
            self.logger.info(
                "[%s] Processing verified peer TaskQuery REQUEST %s under worker_peer profile "
                "(root_task_id=%s local_task_id=%s).",
                self.id,
                task_query_msg.task_query_id,
                root_id or "-",
                effective_local_id,
            )
            try:
                peer_return_query: TaskQuery = await self.process_llm_interaction(
                    msg_content=task_query_msg,
                    msg_header=incoming_msg_header,
                    msg_meta=resolved_meta,
                )
            except TurnActionRecoveryScheduled:
                self.logger.info(
                    "Peer question reply failed transiently and was scheduled for automatic outbox retry. "
                    "event=peer_question_reply_retry_scheduled agent_id=%s question_id=%s local_task_id=%s",
                    self.id,
                    task_query_msg.task_query_id,
                    effective_local_id,
                )
                return
            except Exception as exc:  # noqa: BLE001 - classify peer-turn failure without altering local task
                from custom_agents._ports import PENDING_WORK_RUNTIME_PORT
                from custom_agents.protocol1_delegation import (
                    load_trusted_peer_question_metadata,
                    mark_trusted_peer_question_closed,
                    record_trusted_peer_question_retry_attempt,
                )
                from storage.runtime_custody import RuntimeCustodyLost
                from ua_kernel.provider_errors import (
                    ModelStreamTimeoutError,
                    ProviderConnectivityError,
                    ProviderTimeoutError,
                    classify_provider_error,
                )
                from ua_kernel.task_errors import AgentStopping
                from ua_kernel.turn_errors import TurnActionRefused

                if isinstance(exc, (AgentStopping, RuntimeCustodyLost)):
                    raise

                classified = classify_provider_error(exc)
                is_transient_provider_error = (
                    not isinstance(exc, TurnActionRefused)
                    and (
                        isinstance(
                            exc,
                            (
                                ProviderConnectivityError,
                                ProviderTimeoutError,
                                ModelStreamTimeoutError,
                                ConnectionError,
                                TimeoutError,
                            ),
                        )
                        or classified.connectivity
                        or classified.overload
                        or classified.timeout
                    )
                )
                if is_transient_provider_error:
                    outbox_cfg = getattr(self, "turn_action_outbox", None)
                    raw_max_attempts = (
                        outbox_cfg.get("max_auto_attempts", PEER_QUESTION_RETRY_DEFAULT_MAX_ATTEMPTS)
                        if isinstance(outbox_cfg, dict)
                        else PEER_QUESTION_RETRY_DEFAULT_MAX_ATTEMPTS
                    )
                    try:
                        max_peer_attempts = max(1, int(raw_max_attempts))
                    except (TypeError, ValueError):
                        max_peer_attempts = PEER_QUESTION_RETRY_DEFAULT_MAX_ATTEMPTS
                    prior_meta = await asyncio.to_thread(
                        load_trusted_peer_question_metadata,
                        self,
                        question_id=task_query_msg.task_query_id,
                    )
                    prior_count = (
                        int(prior_meta.get("turn_retry_attempts") or 0)
                        if isinstance(prior_meta, dict)
                        else 0
                    )
                    # Fixed 15s -> 30s -> 60s peer-turn retry schedule (105s total wait
                    # across 4 attempts before closing on the 4th failure) so a 1-minute
                    # provider rate limit does not close a colleague's question prematurely.
                    planned_delay = float(
                        min(
                            PEER_QUESTION_RETRY_MAX_DELAY_SECONDS,
                            PEER_QUESTION_RETRY_INITIAL_DELAY_SECONDS * (2 ** max(0, prior_count)),
                        )
                    )
                    attempts, should_retry, retry_delay = await asyncio.to_thread(
                        record_trusted_peer_question_retry_attempt,
                        self,
                        question_id=task_query_msg.task_query_id,
                        max_attempts=max_peer_attempts,
                        retry_delay_seconds=planned_delay,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    if should_retry:
                        self.logger.warning(
                            "Peer question turn failed transiently; retaining in deferred inbox for retry. "
                            "event=peer_question_turn_retry_retained agent_id=%s question_id=%s "
                            "local_task_id=%s attempt=%s max_attempts=%s delay_seconds=%.2f "
                            "error_type=%s error=%s",
                            self.id,
                            task_query_msg.task_query_id,
                            effective_local_id,
                            attempts,
                            max_peer_attempts,
                            retry_delay,
                            type(exc).__name__,
                            exc,
                        )
                        try:
                            PENDING_WORK_RUNTIME_PORT.require().schedule_peer_retry_wake(
                                self, retry_delay
                            )
                        except Exception as wake_exc:  # noqa: BLE001
                            self.logger.debug(
                                "Skipped scheduling deferred wake for peer question retry: %s",
                                wake_exc,
                            )
                        raise PeerQuestionRetryDeferred(
                            delay_seconds=retry_delay,
                            message=f"Peer question {task_query_msg.task_query_id} deferred after transient error",
                        ) from exc

                self.logger.warning(
                    "Peer question turn failed permanently; closing peer question without modifying local task. "
                    "event=peer_question_turn_failed_closed agent_id=%s question_id=%s local_task_id=%s "
                    "error_type=%s error=%s",
                    self.id,
                    task_query_msg.task_query_id,
                    effective_local_id,
                    type(exc).__name__,
                    exc,
                )
                await asyncio.to_thread(
                    mark_trusted_peer_question_closed,
                    self,
                    question_id=task_query_msg.task_query_id,
                    reason=f"{type(exc).__name__}: {exc}",
                )
                return
            self.logger.info(
                "[%s] Generated peer TaskQuery RESPONSE: [%s]",
                self.id,
                peer_return_query.task_query_id,
            )
            return

    if not parent_task_info:
        from custom_agents.orphaned_subtasks import stop_report_for_ended_parent

        # An answer for a task this agent no longer holds keeps none of its files.
        log_refused_files(
            task_query_msg.attachments,
            TASK_NOT_FOUND_REASON,
            task_id=parent_task_id,
            conversation_id=incoming_msg_meta.conversation_id,
        )
        # A worker still asking about work whose request ended is told to stop.
        if not await stop_report_for_ended_parent(
            self,
            parent_task_id=parent_task_id,
            child_task_id=parent_task_id,
            msg_header=incoming_msg_header,
        ):
            self.logger.error(
                f"[{self.id}] Parent task {parent_task_id} for TaskQuery not found. Discarding."
            )
        return

    if task_query_msg.query_type == MessageMetaType.RESPONSE:
        # Defense-in-depth (F3): an agent-originated answer can never answer a person's task,
        # and an answer carrying a conflicting person id can never resolve another person's task.
        if (
            parent_task_info.meta.requester_type == RequesterType.USER_REQUESTER
            and incoming_msg_meta.requester_type != RequesterType.USER_REQUESTER
        ):
            self.logger.warning(
                "Discarded non-user TaskQuery RESPONSE targeting a person task. "
                "event=task_query_answer_requester_mismatch task_id=%s task_query_id=%s "
                "from_agent_id=%s requester_type=%s",
                parent_task_id,
                task_query_msg.task_query_id,
                getattr(incoming_msg_header, "from_agent_id", None) or "-",
                getattr(incoming_msg_meta.requester_type, "value", incoming_msg_meta.requester_type),
            )
            return
        incoming_gw_ctx = getattr(incoming_msg_meta, "gateway_context", None)
        incoming_person = getattr(incoming_gw_ctx, "canonical_user_id", None) if incoming_gw_ctx else None
        if (
            parent_task_info.owner_person_id
            and incoming_person
            and incoming_person != parent_task_info.owner_person_id
        ):
            self.logger.warning(
                "Discarded TaskQuery RESPONSE whose person disagreed with parent task owner. "
                "event=task_query_answer_owner_mismatch task_id=%s task_query_id=%s "
                "expected_owner=%s actual_owner=%s",
                parent_task_id,
                task_query_msg.task_query_id,
                parent_task_info.owner_person_id,
                incoming_person,
            )
            return

    # Files on the message are kept with its text, and only those the gateway
    # sent with this answer: the stored query and everything after use the copy.
    accepted_query = await _accept_answer_files(
        self,
        parent_task_info,
        task_query_msg,
        incoming_msg_meta,
        message_stored_at=message_stored_at,
    )
    if accepted_query is None:
        self.logger.warning(
            "A TaskQuery's task ended while its files were recorded; the message was not handled. "
            "event=task_query_task_gone task_query_id=%s task_id=%s",
            task_query_msg.task_query_id,
            parent_task_id,
        )
        return
    task_query_msg = accepted_query

    # Update task with new query information and preserve provenance.
    await self.task_manager.operations_runtime.run(
        self.task_manager.add_task_query,
        parent_task_id,
        task_query_msg,
        agent_name=getattr(incoming_msg_meta, "from_agent_name", None),
        agent_id=getattr(incoming_msg_header, "from_agent_id", None),
        timestamp=getattr(incoming_msg_header, "timestamp", None),
        direction="inbound" if task_query_msg.query_type == MessageMetaType.REQUEST else None,
    )
    if self.stores.conversation_store and getattr(
        parent_task_info.meta, "conversation_id", None
    ):
        actor = (
            getattr(incoming_msg_meta, "from_agent_name", None)
            or getattr(incoming_msg_header, "from_agent_id", None)
            or "unknown"
        )
        await self.task_manager.operations_runtime.run(
            self.stores.conversation_store.append_clarification,
            task_id=parent_task_id,
            message=f"{task_query_msg.query_type.value} from {actor}: {task_query_msg.message}",
        )

    if task_query_msg.query_type == MessageMetaType.REQUEST:
        self.logger.info(
            f"[{self.id}] Processing TaskQuery REQUEST {task_query_msg.task_query_id} for LLM response."
        )
        req_shutdown_cancelled = False
        try:
            try:
                return_query: TaskQuery = await self.process_llm_interaction(
                    msg_content=task_query_msg,
                    msg_header=incoming_msg_header,
                    msg_meta=incoming_msg_meta,
                )
            except asyncio.CancelledError:
                # Runtime shutdown cancels this owner; a user stop cancels its child turn.
                if (owner := asyncio.current_task()) is not None and owner.cancelling():
                    req_shutdown_cancelled = True
                    raise
                await handle_interrupted_turn(
                    self, task_id=parent_task_id, task_info=parent_task_info
                )
                return
            self.logger.info(
                f"[{self.id}] Generated TaskQuery RESPONSE: [{return_query.task_query_id}]"
            )
        finally:
            if not req_shutdown_cancelled:
                from custom_agents.lead_steering_runtime import maybe_run_post_steering_turn_check

                await maybe_run_post_steering_turn_check(self, parent_task_id)

    elif task_query_msg.query_type == MessageMetaType.RESPONSE:
        self.logger.info(
            f"[{self.id}] Received TaskQuery RESPONSE {task_query_msg.task_query_id}. Resuming parent task {parent_task_id}."
        )

        now_ts = datetime.now(timezone.utc).isoformat()
        pending_pause = await self.task_manager.operations_runtime.run(
            self.task_manager.get_pending_recoverable_pause, parent_task_id
        )
        original_query = self._find_original_task_query(
            parent_task_id, task_query_msg.task_query_id
        )
        is_recoverable_pause_response = pending_pause is not None or (
            original_query is not None
            and original_query.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE
        )
        if is_recoverable_pause_response:
            friendly_reason = (
                pending_pause.friendly_reason
                if pending_pause is not None
                else (
                    original_query.message
                    if original_query is not None
                    else "a recoverable runtime budget was reached"
                )
            )
            trigger_value = (
                pending_pause.trigger
                if pending_pause is not None
                else (
                    original_query.recoverable_pause_trigger.value
                    if original_query is not None
                    and original_query.recoverable_pause_trigger is not None
                    else None
                )
            )
            try:
                recoverable_trigger = (
                    RecoverablePauseTrigger(trigger_value) if trigger_value else None
                )
            except ValueError:
                recoverable_trigger = None
            allowed_decisions = (
                list(original_query.allowed_decisions)
                if original_query is not None and original_query.allowed_decisions
                else self._runtime_pause_allowed_decisions(recoverable_trigger)
            )
            from custom_agents.runtime_budget_policy import parse_runtime_pause_decision

            decision = parse_runtime_pause_decision(
                task_query_msg.message,
                allowed_decisions=allowed_decisions,
            )
            if decision is None:
                paused_task = await self.task_manager.operations_runtime.run(self.task_manager.get_task, parent_task_id)
                clarification = TaskQuery(
                    query_type=MessageMetaType.REQUEST,
                    parent_task_id=parent_task_id,
                    message=runtime_pause_identity(
                        task_id=parent_task_id,
                        description=paused_task.problem_statement if paused_task else "",
                        subtask_id=pending_pause.affected_subtask_id if pending_pause else None,
                        worker=pending_pause.affected_named_agent_type if pending_pause else None,
                    ) + self._runtime_pause_prompt(
                        friendly_reason, trigger=recoverable_trigger
                    ),
                    query_reason=TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE,
                    allowed_decisions=allowed_decisions,
                    recoverable_pause_trigger=recoverable_trigger,
                )
                await self.task_manager.operations_runtime.run(
                    self.task_manager.add_task_query,
                    parent_task_id,
                    clarification,
                    agent_name=self.name,
                    agent_id=self.id,
                )
                outgoing_meta = await build_outgoing_meta(
                    llm_meta=MessageMeta(
                        conversation_id=incoming_msg_meta.conversation_id
                    ),
                    incoming_meta=incoming_msg_meta,
                    content=clarification,
                    from_agent_name=self.name,
                )
                header = await construct_header(
                    comms_message=CommsMessage(
                        msg_content=clarification, msg_meta=outgoing_meta
                    ),
                    explicit_to_path=None,
                    route_response_to_self=False,
                    agent_id=self.id,
                    team_id=self.team_id,
                    named_agent_type_queue_map=self.named_agent_type_queue_map,
                    agent_id_by_name=self.runtime_housekeeping.agent_id_by_name,
                    logger=self.logger,
                )
                routing_key = await resolve_outgoing_routing(
                    content=clarification,
                    header=header,
                    incoming_header=parent_task_info.header,
                    incoming_meta=parent_task_info.meta,
                    logger=self.logger,
                    agent_id=self.id,
                )
                out_envelope = MessageEnvelope(
                    msg_content=clarification,
                    msg_meta=outgoing_meta,
                    msg_header=header,
                )
                from custom_agents.protocol1_work import send_agent_outbound

                await send_agent_outbound(
                    self,
                    message=out_envelope,
                    routing_key=routing_key,
                )
                return
            if pending_pause is not None:
                await self.task_manager.operations_runtime.run(
                    self.task_manager.resolve_recoverable_pause,
                    parent_task_id,
                    decision=decision,
                    response_text=task_query_msg.message,
                    timestamp=now_ts,
                )
            else:
                await self.task_manager.operations_runtime.run(
                    self.task_manager.append_history_entry,
                    parent_task_id,
                    f"Requester selected runtime pause option: {decision}.",
                    source=TaskHistorySource.SYSTEM,
                    entry_type=TaskHistoryType.QUERY_EVENT,
                    importance=TaskHistoryImportance.HIGH,
                    timestamp=now_ts,
                    related_task_id=task_query_msg.task_query_id,
                    details={
                        "reason": "recoverable_runtime_pause_decision",
                        "task_query_id": task_query_msg.task_query_id,
                        "trigger": trigger_value,
                        "decision": decision,
                        "recovered_without_pause_record": True,
                    },
                )
            if decision == TaskQueryDecision.CANCEL.value:
                cancel_reason = (
                    "Requester gave up after the model endpoint reported an overload."
                    if recoverable_trigger
                    == RecoverablePauseTrigger.PROVIDER_OVERLOADED
                    else "Requester stopped the task after a runtime budget pause."
                )
                from custom_agents.control_runtime import cancel_task_tree_locally

                await cancel_task_tree_locally(
                    self,
                    task_info=parent_task_info,
                    reason=cancel_reason,
                    signal_pending_subtasks=True,
                )
                return
            delay_minutes = self._provider_retry_delay_minutes(decision)
            if delay_minutes is not None:
                await self.task_manager.operations_runtime.run(
                    self.task_manager.append_runtime_resume_directive,
                    parent_task_id,
                    self.runtime_resume_directive(
                        TaskQueryDecision.RETRY.value, trigger_value
                    ),
                )
                await self._schedule_provider_overload_retry(
                    task_info=parent_task_info,
                    delay_minutes=delay_minutes,
                    decision=decision,
                    pause_id=pending_pause.pause_id
                    if pending_pause is not None
                    else None,
                    task_query_id=task_query_msg.task_query_id,
                    timestamp=now_ts,
                )
                return
            if decision == TaskQueryDecision.PARTIAL.value:
                await self.task_manager.operations_runtime.run(
                    self.task_manager.record_partial_tool_call_limit,
                    parent_task_id,
                    (
                        pending_pause.partial_tool_call_limit
                        if pending_pause is not None
                        else self._partial_tool_call_limit(
                            self.resolved_max_tool_calls_per_task()
                        )
                    ),
                )
                await self.task_manager.operations_runtime.run(
                    self.task_manager.append_runtime_resume_directive,
                    parent_task_id,
                    self.runtime_resume_directive(decision, trigger_value),
                )
            if decision in {
                TaskQueryDecision.RESUME.value,
                TaskQueryDecision.RETRY.value,
            }:
                await self.task_manager.operations_runtime.run(
                    self.task_manager.append_runtime_resume_directive,
                    parent_task_id,
                    self.runtime_resume_directive(decision, trigger_value),
                )
            if (
                decision
                in {
                    TaskQueryDecision.RESUME.value,
                    TaskQueryDecision.PARTIAL.value,
                }
                and pending_pause is not None
            ):
                await _fail_delegated_subtask_after_pause_resolution(
                    self,
                    parent_task_id=parent_task_id,
                    pending_pause=pending_pause,
                    decision=decision,
                    timestamp=now_ts,
                )

        claimed_parent_info, claim_refusal_reason = await self.task_manager.operations_runtime.run(
            partial(_claim_parent_for_task_query_turn, self.task_manager),
            parent_task_id,
            now_ts,
        )
        if claimed_parent_info is None:
            self.logger.warning(
                "Refused parent task claim for TaskQuery response turn. "
                "event=task_query_turn_claim_refused agent_id=%s task_id=%s "
                "task_query_id=%s reason=%s",
                self.id,
                parent_task_id,
                task_query_msg.task_query_id,
                claim_refusal_reason or "unknown",
            )
            return
        parent_task_info = claimed_parent_info

        shutdown_cancelled = False
        try:
            try:
                result = await self.process_llm_interaction(
                    msg_content=parent_task_info.task,
                    msg_header=parent_task_info.header,
                    msg_meta=parent_task_info.meta,
                )
            except asyncio.CancelledError:
                # Runtime shutdown cancels this owner; a user stop cancels its child turn.
                if (owner := asyncio.current_task()) is not None and owner.cancelling():
                    shutdown_cancelled = True
                    raise
                await handle_interrupted_turn(
                    self, task_id=parent_task_id, task_info=parent_task_info
                )
                return
            except Exception as exc:
                # The parent holds the execution slot (IN_PROGRESS above); release it.
                await settle_failed_turn(self, parent_task_id, parent_task_info, exc)
                return

            # C40: Keep completion + AAR scheduling outside the inner turn-failure except block
            # so completion errors propagate instead of failing an already-completing task.
            if (
                isinstance(result, Task)
                and result.answer
                and not await self.task_manager.operations_runtime.run(
                    self.task_manager.plan_coordinator.is_final_review_pending, parent_task_id
                )
            ):
                if await self.task_manager.operations_runtime.run(
                    self.task_manager.get_task_info, parent_task_id
                ) is not None and not await self.task_manager.operations_runtime.run(
                    self.task_manager.has_pending_subtasks, parent_task_id
                ):
                    now_ts = datetime.now(timezone.utc).isoformat()
                    await self._complete_task_and_schedule_aar_review(
                        parent_task_id, now_ts
                    )
                    self.logger.info(
                        f"[{self.id}] Task: {parent_task_id} is now marked as COMPLETED"
                    )
        finally:
            if not shutdown_cancelled:
                from custom_agents.lead_steering_runtime import maybe_run_post_steering_turn_check

                await maybe_run_post_steering_turn_check(self, parent_task_id)
    else:
        self.logger.warning(
            f"[{self.id}] Received TaskQuery with unknown query_type: {task_query_msg.query_type}"
        )


async def _accept_answer_files(
    self: Any,
    task_info: TaskInfo,
    task_query: TaskQuery,
    msg_meta: MessageMeta,
    *,
    message_stored_at: Optional[datetime] = None,
) -> Optional[TaskQuery]:
    """``task_query`` with only the files that were kept, after recording them; None when the task is gone.

    Runs once the message's task is known, after a deferred answer comes back
    from the runtime mailbox, and before its text is recorded, so an answer
    keeps its files exactly when its text is kept. Only a person's answer
    that the gateway vouches for brings files (``answer_files_check``); the
    rest are kept by ``sent_files_runtime.keep_sent_files``.
    """

    if not task_query.attachments:
        return task_query
    await ensure_meta_issuer_known(self, msg_meta)
    decision = answer_files_check(
        task_info,
        task_query,
        msg_meta,
        team_id=str(getattr(self, "team_id", "") or ""),
        agent=self,
        valid_at=message_stored_at,
        reached_at=message_stored_at,
    )
    kept = await SENT_FILES_PORT.require().keep_sent_files(
        self,
        task_info,
        task_query.attachments,
        decision,
        message_id=task_query.task_query_id,
        message_type=QUESTION_ANSWER_MESSAGE_TYPE,
        subject="an answer to a question",
    )
    return task_query.model_copy(update={"attachments": kept}) if kept is not None else None


async def _custody_for_new_task(
    self: Any, task_request: Task, msg_header: MessageHeader, msg_meta: MessageMeta,
    source_queue_name: Optional[str],
) -> Optional[CustodyDecision]:
    """Whether this agent may take a task another agent may hold or finished; None drops it.

    Held by a live agent: a copy delivered again while it runs
    (``custom_agents.task_custody``). Finished by any agent of the team: a copy
    delivered again after the first one completed (team-wide since
    2026-10-17). Custody is read first: a holder archives the task before its
    save releases custody, so a task released between the two reads is found
    in the archive. Read the other way round, a task finished in between
    looked free.
    """
    custody = await check_task_custody(self, task_request.task_id, msg_meta)
    if not custody.admit:
        return None
    if await _finished_by_team(self, task_request.task_id, msg_header, source_queue_name):
        return None
    return custody


async def _finished_by_team(
    self: Any, task_id: str, msg_header: MessageHeader, source_queue_name: Optional[str]
) -> bool:
    """Whether this agent or any agent of its team already finished the task (logged)."""
    archived = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_from_db,
        task_id,
        include_all_agents=True,
    )
    if archived is None or not (
        archived.get("owner_agent_id") == self.id
        or (self.team_id and archived.get("team_id") == self.team_id)
    ):
        return False
    self.logger.warning(
        "[%s] event=duplicate_archived_delivery_ignored task_id=%s message_id=%s "
        "idempotency_key=%s queue=%s finished_by=%s",
        self.id,
        task_id,
        getattr(msg_header, "message_id", None),
        getattr(msg_header, "idempotency_key", None),
        source_queue_name,
        archived.get("owner_agent_id"),
    )
    return True


async def _admit_with_custody(
    self: Any,
    admit: Callable[[], Awaitable[bool]],
    msg_header: MessageHeader,
    source_queue_name: Optional[str],
) -> Optional[bool]:
    """Run the admission save; return None when the copy was dropped because the task was already archived."""
    try:
        return await admit()
    except TaskCustodyFinished as finished:
        await _drop_finished_copy(self, finished, msg_header, source_queue_name)
        return None


async def _drop_finished_copy(
    self: Any, finished: TaskCustodyFinished, msg_header: MessageHeader, source_queue_name: Optional[str]
) -> None:
    """Drop a copy whose claim found the task finished, in the claim's own transaction (logged).

    The team's archive read before the claim did not show it: the agent that
    finished it archived and released it in between (2026-10-18).
    """
    if not await _finished_by_team(self, finished.task_id, msg_header, source_queue_name):
        log_dropped_copy(self, finished.task_id, CUSTODY_FINISHED_MEANWHILE, finished.finished_by)


async def _record_standalone_replay(replay_ledger: Any, replay_admission: Any) -> Any:
    if replay_admission is None or replay_ledger is None:
        return None
    return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)


REQUEST_CONTEXT_REJECTED_MESSAGE = (
    "This request could not be verified and was not started. "
    "Please send it again; if this keeps happening, check that the gateway and agent runtime are on matching versions."
)


def _log_task_request_context_rejected(
    agent: Any,
    task_request: Task,
    meta: MessageMeta,
    *,
    reason: str,
    issuer: Optional[str] = None,
    verified_person_id: Optional[str] = None,
    root_task_id: Optional[str] = None,
) -> None:
    claimed_person_id = getattr(getattr(meta, "gateway_context", None), "canonical_user_id", None)
    agent.logger.warning(
        "Refused task request because its signed context failed admission checks. "
        "event=task_request_context_rejected agent_id=%s task_id=%s parent_task_id=%s "
        "reason=%s issuer=%s claimed_person_id=%s verified_person_id=%s root_task_id=%s "
        "conversation_id=%s",
        getattr(agent, "id", "-"),
        task_request.task_id,
        task_request.parent_task_id or "-",
        reason,
        issuer or "-",
        claimed_person_id or "-",
        verified_person_id or "-",
        root_task_id or "-",
        getattr(meta, "conversation_id", None) or "-",
    )


async def _verify_task_request_context(
    self: Any,
    task_request: Task,
    normalized_meta: MessageMeta,
    *,
    message_stored_at: Optional[datetime],
    protocol1_custody: bool,
    protocol1_origin: Optional[str],
    from_pool: bool,
) -> tuple[bool, Optional[str], Optional[TaskContextV1], Optional[str]]:
    """Verify signed identity and top-level request binding at admission.

    Returns ``(allowed, owner_person_id, verified_identity, rejection_reason)``.
    Never silently downgrades an invalid, expired, revoked, or mismatched
    signed context to ownerless work.
    """

    gw = getattr(normalized_meta, "gateway_context", None)
    has_identity_material = bool(
        gw is not None
        and (
            getattr(gw, "task_context", None) is not None
            or getattr(gw, "schedule_run", None) is not None
        )
    )
    # Decision 43: a pool task.request carries no authority token until custody.confirmed.
    if protocol1_custody and from_pool and not has_identity_material:
        return True, None, None, None

    try:
        identity = await resolve_meta_identity_strict_async(
            self,
            normalized_meta,
            valid_at=message_stored_at,
            reached_at=message_stored_at,
        )
    except IdentityRejected as exc:
        from access_control.authority_verifier import REFUSAL_REVOCATIONS_NOT_CURRENT

        if exc.code == REFUSAL_REVOCATIONS_NOT_CURRENT:
            from protocol1_durable.durable_receiver import DEFAULT_REVOCATIONS_PAUSE_SECONDS
            from storage.protocol1_durable_types import DeferDelivery

            self.logger.warning(
                "Deferred task request admission because revocations are not current. "
                "event=task_request_context_deferred agent_id=%s task_id=%s parent_task_id=%s "
                "reason=%s conversation_id=%s",
                getattr(self, "id", "-"),
                task_request.task_id,
                task_request.parent_task_id or "-",
                exc.code,
                getattr(normalized_meta, "conversation_id", None) or "-",
            )
            raise DeferDelivery(
                delay_seconds=DEFAULT_REVOCATIONS_PAUSE_SECONDS,
                reason=exc.code,
                progressive=True,
                max_delay_seconds=30.0,
            ) from exc
        reason = str(exc.code or exc or "invalid_context")
        _log_task_request_context_rejected(
            self,
            task_request,
            normalized_meta,
            reason=reason,
        )
        return False, None, None, reason
    except (ValueError, RuntimeError) as exc:
        reason = str(getattr(exc, "code", None) or exc or "invalid_context")
        _log_task_request_context_rejected(
            self,
            task_request,
            normalized_meta,
            reason=reason,
        )
        return False, None, None, reason

    if identity is None:
        if protocol1_custody and protocol1_origin in {"person_request", "schedule_run"}:
            reason = (
                "gateway_context_required"
                if protocol1_origin == "person_request"
                else "scheduler_context_required"
            )
            _log_task_request_context_rejected(
                self,
                task_request,
                normalized_meta,
                reason=reason,
            )
            return False, None, None, reason
        return True, None, None, None

    if task_request.parent_task_id is None:
        from_permit = bool(gw is not None and getattr(gw, "schedule_run", None) is not None)
        conversation_id = getattr(normalized_meta, "conversation_id", None)
        # Choose the binding check from the verified issuer; use protocol 1 origin only
        # as an additional requirement (e.g. person_request must be gateway-issued, while
        # gateway-signed autonomous cron frames with origin=schedule_run verify via task_request_access).
        if (
            protocol1_custody
            and protocol1_origin == "person_request"
            and identity.issuer != GATEWAY_ISSUER_ROLE
        ):
            decision = OwnershipDecision(False, "sender_not_gateway")
        elif identity.issuer == GATEWAY_ISSUER_ROLE:
            decision = task_request_access(
                sender=identity,
                task=task_request,
                conversation_id=conversation_id,
            )
        elif identity.issuer == SCHEDULER_ISSUER_ROLE:
            decision = scheduler_request_access(
                sender=identity,
                task_id=task_request.task_id,
                conversation_id=conversation_id,
                from_permit=from_permit,
            )
        else:
            decision = OwnershipDecision(False, "unsupported_context_issuer")
        if not decision.allowed:
            _log_task_request_context_rejected(
                self,
                task_request,
                normalized_meta,
                reason=decision.reason,
                issuer=identity.issuer,
                verified_person_id=identity.person_id,
                root_task_id=identity.root_task_id,
            )
            return False, None, identity, decision.reason

    return True, identity.person_id, identity, None


async def handle_task_request(
    self,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    message_handled_at: Optional[str] = None,
    source_queue_name: Optional[str] = None,
    message_stored_at: Optional[datetime] = None,
    replay_admission: Any = None,
    replay_ledger: Any = None,
    protocol1_custody: bool = False,
    awaiting_custody: bool = False,
    protocol1_root_task_id: Optional[str] = None,
    protocol1_origin: Optional[str] = None,
    from_pool: bool = False,
    thread_record: Any = None,
    request_intent_text: Optional[str] = None,
    request_deadline_at: Optional[str] = None,
    request_deadline_rule: Optional[str] = None,
) -> Any:
    """
    Handles a new incoming task request using the TaskManager.

    When ``replay_admission`` is supplied (protocol 1 ``task.request``, C41),
    task state and the replay ledger entry commit atomically in one
    transaction via ``add_task`` -> ``admit_protocol1_task_runtime``,
    and rejections/duplicates record standalone replay before returning the
    resulting ``ReplayStatus``. When ``protocol1_custody`` is True (Step 7a),
    team_services owns custody: no ``runtime_task_custody`` reads or writes occur,
    and ``awaiting_custody`` gates the first model turn until ``custody.confirmed``.

    Args:
        task_request (Task): The incoming Task object representing the request.
        msg_header (MessageHeader): The header of the incoming message.
        msg_meta (MessageMeta): The metadata of the incoming message.
    """
    self.logger.info(
        f"Received task request {task_request.task_id} from {msg_header.from_agent_id}"
    )

    if not isinstance(task_request, Task):
        self.logger.error(
            f"Invalid task request content type: {type(task_request)}. Discarding."
        )
        return await _record_standalone_replay(replay_ledger, replay_admission)

    if replay_admission is not None and replay_ledger is not None:
        from storage.protocol1_replay_ledger import ReplayStatus

        stored_digest = await asyncio.to_thread(
            replay_ledger.lookup, replay_admission.replay_key
        )
        if stored_digest is not None:
            return (
                ReplayStatus.DUPLICATE
                if stored_digest == replay_admission.frame_digest
                else ReplayStatus.CONFLICT
            )

    # Keep the incoming Task untouched for top-level request binding checks so
    # injected runtime-only fields (including forged files entries) are caught
    # before stripping runtime-owned history entries on unsigned tasks.
    raw_task_request = task_request
    # Files entries are this runtime's own records (conversation_attachments).
    task_request = without_incoming_files_entries(task_request)

    if (
        await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_info, task_request.task_id
        )
        is not None
    ):
        self.logger.warning(
            "[%s] event=duplicate_delivery_ignored task_id=%s message_id=%s queue=%s",
            self.id,
            task_request.task_id,
            getattr(msg_header, "message_id", None),
            source_queue_name,
        )
        return await _record_standalone_replay(replay_ledger, replay_admission)
    if protocol1_custody:
        # Team services owns custody for protocol 1 tasks (Step 7a / A2): never read/write runtime_task_custody.
        custody: Optional[CustodyDecision] = CustodyDecision(True, "protocol1_team_services")
    else:
        custody = await _custody_for_new_task(self, task_request, msg_header, msg_meta, source_queue_name)
        if custody is None:
            return await _record_standalone_replay(replay_ledger, replay_admission)

    if await self.task_manager.operations_runtime.run(self.task_manager.is_buffer_full):
        await report_failed_admission(self, task_request, msg_header, msg_meta)
        return await _record_standalone_replay(replay_ledger, replay_admission)

    # A maintenance run's escalation works for the maintenance schedule's owner,
    # so its findings reach a person (task_context_runtime).
    msg_meta = sign_system_escalation(self, msg_meta, task_id=task_request.task_id)
    normalized_meta = self.ensure_request_timezone(
        msg_meta,
        top_level_request=task_request.parent_task_id is None,
    )
    # Decided once, at admission, from verified identity only: fetch any missing
    # issuer certificate or stale revocations once on the host loop (C12), then
    # verify strictly against the JetStream stored timestamp (Decision 52) and
    # enforce top-level task/scheduler binding without silent downgrade.
    context_ok, owner_person_id, verified_identity, _rejection_reason = (
        await _verify_task_request_context(
            self,
            raw_task_request,
            normalized_meta,
            message_stored_at=message_stored_at,
            protocol1_custody=protocol1_custody,
            protocol1_origin=protocol1_origin,
            from_pool=from_pool,
        )
    )
    if not context_ok:
        from_protocol1_receiver = replay_admission is not None or (
            isinstance(source_queue_name, str) and source_queue_name.startswith("protocol1:")
        )
        if from_protocol1_receiver:
            from storage.protocol1_durable_types import DeliveryRefused

            raise DeliveryRefused(
                "edge_not_allowed",
                task_id=task_request.task_id,
                notify_team_services=True,
            )
        if (
            verified_identity is not None
            and verified_identity.issuer == GATEWAY_ISSUER_ROLE
            and verified_identity.root_task_id == task_request.task_id
        ):
            await self.send_task_error_response(
                task_request, msg_header, msg_meta, REQUEST_CONTEXT_REJECTED_MESSAGE
            )
        else:
            esc = getattr(normalized_meta, "manager_escalation", None)
            reply_q_id = getattr(esc, "reply_question_id", None) if esc is not None else None
            reply_worker_id = getattr(esc, "reply_worker_agent_id", None) if esc is not None else None
            reply_worker_task = getattr(esc, "reply_worker_task_id", None) if esc is not None else None
            bridge = self.protocol1.work_bridge
            send_answer = getattr(bridge, "send_task_answer", None)
            if reply_q_id and reply_worker_id and reply_worker_task and callable(send_answer):
                try:
                    await send_answer(
                        recipient_agent_id=str(reply_worker_id),
                        question_id=str(reply_q_id),
                        task_id=str(reply_worker_task),
                        text=REQUEST_CONTEXT_REJECTED_MESSAGE,
                    )
                except Exception:
                    self.logger.warning(
                        "Failed to answer refused worker escalation question; dropping deferred escalation. "
                        "event=task_request_context_rejected_answer_failed agent_id=%s task_id=%s question_id=%s",
                        getattr(self, "id", "-"),
                        task_request.task_id,
                        reply_q_id,
                        exc_info=True,
                    )
        return await _record_standalone_replay(replay_ledger, replay_admission)
    # Decision 43: a pool task.request carries no authority token until custody.confirmed.
    # For a top-level pool task (e.g. heartbeat item or memory review), defer conversation
    # ownership/file admission until custody.confirmed delivers the verified authority token.
    defer_pool_root_turn_admission = (
        protocol1_custody
        and from_pool
        and task_request.parent_task_id is None
        and owner_person_id is None
        and protocol1_origin != "system_work"
    )
    received_request_attachments: Optional[list[UserTaskAttachment]] = None
    if task_request.parent_task_id is None and not defer_pool_root_turn_admission:
        admitted_request = await _admit_request_turn(
            self,
            task_request,
            msg_header,
            msg_meta,
            normalized_meta,
            owner_person_id,
            message_stored_at=message_stored_at,
        )
        if admitted_request is None:
            return await _record_standalone_replay(replay_ledger, replay_admission)
        task_request, normalized_meta, received_request_attachments = admitted_request

    replay_status_box: list[Any] = []
    if protocol1_custody and awaiting_custody:
        from custom_messages.wire.encoding import format_timestamp

        awaiting_since: Optional[str] = format_timestamp(datetime.now(timezone.utc))
    else:
        awaiting_since = None

    async def admit() -> bool:
        if replay_admission is not None:
            from custom_agents._ports import TASK_MANAGER_CUSTODY_PORT

            added, status = await self.task_manager.operations_runtime.run(
                partial(TASK_MANAGER_CUSTODY_PORT.require().admit_task_with_replay, self.task_manager),
                task_request,
                msg_header,
                normalized_meta,
                owner_person_id=owner_person_id,
                handled_at=message_handled_at,
                handled_queue_name=source_queue_name,
                replay_admission=replay_admission,
                protocol1_custody=protocol1_custody,
                awaiting_custody=awaiting_custody if protocol1_custody else False,
                awaiting_custody_since=awaiting_since,
                protocol1_root_task_id=protocol1_root_task_id if protocol1_custody else None,
                protocol1_origin=protocol1_origin if protocol1_custody else None,
                thread_record=thread_record,
                received_request_attachments=received_request_attachments,
                request_intent_text=request_intent_text,
                request_deadline_at=request_deadline_at,
                request_deadline_rule=request_deadline_rule,
            )
            replay_status_box.append(status)
            return bool(added)
        return await self.task_manager.operations_runtime.run(
            self.task_manager.add_task,
            task_request,
            msg_header,
            normalized_meta,
            owner_person_id=owner_person_id,
            handled_at=message_handled_at,
            handled_queue_name=source_queue_name,
            protocol1_custody=protocol1_custody,
            awaiting_custody=awaiting_custody if protocol1_custody else False,
            awaiting_custody_since=awaiting_since,
            protocol1_root_task_id=protocol1_root_task_id if protocol1_custody else None,
            protocol1_origin=protocol1_origin if protocol1_custody else None,
            thread_record=thread_record,
            received_request_attachments=received_request_attachments,
            request_intent_text=request_intent_text,
            request_deadline_at=request_deadline_at,
            request_deadline_rule=request_deadline_rule,
        )

    admitted = await _admit_with_custody(
        self, admit, msg_header, source_queue_name
    )
    if replay_admission is not None and replay_status_box:
        from storage.protocol1_replay_ledger import ReplayStatus

        recorded_status = replay_status_box[-1]
        if recorded_status in (ReplayStatus.DUPLICATE, ReplayStatus.CONFLICT):
            return recorded_status
    if admitted is None:
        return await _record_standalone_replay(replay_ledger, replay_admission)
    if not admitted:
        await report_failed_admission(
            self, task_request, msg_header, normalized_meta, conversation_admitted=not defer_pool_root_turn_admission,
        )
        return await _record_standalone_replay(replay_ledger, replay_admission)
    if (
        task_request.worker_handoff_packet is not None
        and task_request.worker_handoff_packet.inherited_taint.external_content_tainted
    ):
        from custom_agents.context_engine.worker_handoff import propagate_handoff_packet_taint

        await asyncio.to_thread(
            propagate_handoff_packet_taint,
            self,
            packet=task_request.worker_handoff_packet,
            task_id=task_request.task_id,
        )
    defer_takeover = bool(protocol1_custody and awaiting_custody)
    redispatch_ok = (
        await apply_redispatch_notice(
            self,
            task_request.task_id,
            normalized_meta,
            defer_scheduled_takeover=True,
        )
        if defer_takeover
        else await apply_redispatch_notice(self, task_request.task_id, normalized_meta)
    )
    if not redispatch_ok:
        return replay_status_box[-1] if replay_status_box else None
    if not protocol1_custody:
        # Legacy delegated work: tell the requester this worker holds the task.
        # Protocol 1 tasks emit signed task.claimed in AgentProtocol1WorkBridge.handle_task_request.
        await send_task_claim(
            self,
            task_id=task_request.task_id,
            parent_task_id=task_request.parent_task_id,
            header=msg_header,
            meta=normalized_meta,
        )
    if (
        task_request.parent_task_id is None
        and not defer_pool_root_turn_admission
        and getattr(normalized_meta, "conversation_id", None)
    ):
        # A task-manager change, so on its lane like every other one, not on the
        # loop. A closure: the lane copies its arguments, and the manager is live.
        await self.task_manager.operations_runtime.run(
            partial(record_task_conversation_history, task_manager=self.task_manager),
            task_id=task_request.task_id,
            conversation_id=normalized_meta.conversation_id,
            followup_to_task_id=getattr(normalized_meta, "followup_to_task_id", None),
        )

    await TASK_QUEUE_RUNTIME_PORT.require().check_queue_pressure(self)
    if not (protocol1_custody and awaiting_custody):
        PENDING_WORK_RUNTIME_PORT.require().schedule_pending_work(self)
    return replay_status_box[-1] if replay_status_box else None


async def finalize_confirmed_pool_root_task(self: Any, task_id: str) -> bool:
    """Finish deferred binding and conversation/file admission for a Decision 43 root pool task after ``custody.confirmed``."""

    info = await self.task_manager.operations_runtime.run(self.task_manager.get_task_info, task_id)
    if info is None or info.task.parent_task_id is not None:
        return True
    stored_at = getattr(info.header, "stored_at", None)
    clean_request = Task.model_validate(info.task.model_dump(include=HANDBACK_REQUEST_FIELDS))
    if info.received_request_attachments is not None:
        clean_request = clean_request.model_copy(
            update={"attachments": list(info.received_request_attachments)},
            deep=True,
        )
    context_ok, verified_owner, verified_identity, _rejection_reason = (
        await _verify_task_request_context(
            self,
            clean_request,
            info.meta,
            message_stored_at=stored_at,
            protocol1_custody=bool(info.protocol1_custody),
            protocol1_origin=info.protocol1_origin,
            from_pool=False,
        )
    )
    if not context_ok:
        # This worker is already the confirmed custody holder, so always emit a failed
        # task.result (copy-first to work.team) to close custody and unblock the requester.
        await self.send_task_error_response(
            info.task,
            info.header,
            info.meta,
            REQUEST_CONTEXT_REJECTED_MESSAGE,
            custody_token=info.custody_token,
        )
        await self.task_manager.operations_runtime.run(self.task_manager.remove_task, task_id)
        return False
    admitted = await _admit_request_turn(
        self,
        info.task,
        info.header,
        info.meta,
        info.meta,
        verified_owner,
        message_stored_at=stored_at,
    )
    if admitted is None:
        await self.task_manager.operations_runtime.run(self.task_manager.remove_task, task_id)
        return False
    updated_task, updated_meta, received_attachments = admitted

    def _apply_admitted_root() -> None:
        current = self.task_manager.get_task_info(task_id)
        if current is None:
            return
        current.task = updated_task
        current.meta = updated_meta
        current.owner_person_id = verified_owner
        if received_attachments is not None:
            current.received_request_attachments = received_attachments
        self.task_manager.runtime_snapshot_coordinator._persist_runtime_state(task_id=task_id, single_task=True)
        if getattr(updated_meta, "conversation_id", None):
            record_task_conversation_history(
                task_manager=self.task_manager,
                task_id=task_id,
                conversation_id=updated_meta.conversation_id,
                followup_to_task_id=getattr(updated_meta, "followup_to_task_id", None),
            )

    await self.task_manager.operations_runtime.run(_apply_admitted_root)
    return True


async def _admit_request_turn(
    self: Any,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    normalized_meta: MessageMeta,
    owner_person_id: Optional[str],
    *,
    message_stored_at: Optional[datetime] = None,
) -> Optional[tuple[Task, MessageMeta, Optional[list[UserTaskAttachment]]]]:
    """A top-level request with the files admission keeps, its meta once its turn is recorded, and original attachments when any were dropped.

    The files go through the one admission rule
    (``conversation_attachments.admit_request_files``) in a thread, because
    it verifies the authority token and resolves each record's path on the
    file system.
    The task then holds only the kept files, plus the record of how many
    were dropped, which ``add_task`` saves with it; the turn records exactly
    those files and whether all of the request's files were kept
    (``ensure_task_conversation_context``, on the task manager's lane).
    None when the request names someone else's conversation: it is refused
    here with an error response.
    """

    original_attachments = list(task_request.attachments or [])
    request_files = await asyncio.to_thread(
        admit_request_files,
        task_request,
        normalized_meta,
        team_id=str(self.team_id or ""),
        person_id=owner_person_id,
        upload_folder=partial(UploadFolder.for_agent, self),
        agent=self,
        valid_at=message_stored_at,
        reached_at=message_stored_at,
    )
    received_attachments = original_attachments if request_files.not_kept > 0 else None

    def join_conversation() -> Any:
        return ensure_task_conversation_context(
            conversation_store=self.stores.conversation_store,
            team_id=self.team_id,
            owner_agent_id=self.id,
            owner_agent_name=self.name,
            task_request=request_files.task,
            msg_header=msg_header,
            msg_meta=normalized_meta,
            owner_person_id=owner_person_id,
            owner_named_agent_type=self.named_agent_type,
            deleted_by_cleanup=partial(followup_conversation_deleted, self),
            request_files=request_files,
        )

    try:
        # Its writes block, more so on a slow disk, so they run on the task
        # manager's lane, not on the loop that handles the agent's messages;
        # the lane runs one operation at a time, which keeps two requests'
        # turns in one conversation in order as the loop did.
        meta = await self.task_manager.operations_runtime.run(join_conversation)
    except ValueError as exc:
        self.logger.warning(f"[{self.id}] Rejecting task {task_request.task_id}: {exc}")
        await self.send_task_error_response(task_request, msg_header, msg_meta, str(exc))
        return None
    return request_files.task, meta, received_attachments


@staticmethod
async def check_and_process_next_task(self, lane: str = MAIN_LANE) -> bool:
    """Start the next queued task of ``lane`` and run its turn; the caller holds that lane.

    The main lane takes ordinary work while its slot is free; a parallel
    request's lane takes only that request's tasks (runtime_hosting.execution_lanes).
    """
    if lane == MAIN_LANE and not self.paused:
        # The caller holds the main lane, so no main turn runs now: a task still
        # holding the main slot lost its turn and must not block the queue
        # (turn_failure_runtime).
        await release_orphaned_execution_slot(self)
    if (
        self.paused
        or (
            lane == MAIN_LANE
            and not await self.task_manager.operations_runtime.run(
                self.task_manager.can_start_new_task,
            )
        )
        # A winding-down worker only resumes tasks that already started here.
        or not await may_start_next_task(self)
    ):
        return False

    next_task_id = await self.task_manager.operations_runtime.run(
        self.task_manager.get_next_task_to_process, lane
    )
    if not next_task_id:
        return False

    task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, next_task_id
    )
    if not task_info:
        return False

    # The task's handling: its turn and the saving of its result (runtime_context.task_work).
    with TURN_CONTEXT_PORT.require().task_work(next_task_id):
        self.logger.info(f"Starting processing for task {next_task_id}")
        now_ts = datetime.now(timezone.utc).isoformat()
        if not await self.task_manager.operations_runtime.run(
            self.task_manager.update_main_task_state,
            next_task_id,
            ProgressState.IN_PROGRESS,
            now_ts,
        ):
            return False

        shutdown_cancelled = False
        try:
            lanes = self.turn_execution.execution_lanes
            mark_announced = getattr(lanes, "mark_announced", None)
            if not callable(mark_announced) or mark_announced(lane):
                await self.refresh_self_agent_state()
            task_result: Union[
                Task,
                TaskQuery,
                TaskSteering,
                SecureCredentialCollectionRequest,
                SignupAutomationRequest,
            ] = await self.process_llm_interaction(
                msg_content=task_info.task,
                msg_header=task_info.header,
                msg_meta=task_info.meta,
            )
            await apply_task_processing_result(self, next_task_id, task_info, task_result)
        except asyncio.CancelledError:
            # Runtime shutdown cancels this owner; a user stop cancels its child turn.
            if (owner := asyncio.current_task()) is not None and owner.cancelling():
                shutdown_cancelled = True
                raise
            await handle_interrupted_turn(
                self, task_id=next_task_id, task_info=task_info
            )
        except TurnActionRecoveryScheduled as e:
            self.logger.warning(
                "[%s] Paused task %s for runtime action outbox recovery: %s",
                self.id,
                next_task_id,
                e,
            )
        except ProviderFailoverRequeued as e:
            self.logger.warning(
                "[%s] Requeued task %s after model-provider failover: %s",
                self.id,
                next_task_id,
                e,
            )
        except Exception as e:
            await fail_task_after_turn_error(self, next_task_id, task_info, e)
        finally:
            if not shutdown_cancelled:
                from custom_agents.lead_steering_runtime import maybe_run_post_steering_turn_check

                await maybe_run_post_steering_turn_check(self, next_task_id)
            await self.refresh_self_agent_state()

    return True


async def apply_task_processing_result(
    self,
    task_id: str,
    task_info: TaskInfo,
    task_result: Union[
        Task,
        TaskQuery,
        TaskSteering,
        SecureCredentialCollectionRequest,
        SignupAutomationRequest,
    ],
) -> None:
    """Apply a completed or waiting task-turn result to local runtime state."""

    now_ts = datetime.now(timezone.utc).isoformat()
    if isinstance(task_result, Task):
        if task_result.task_type == MessageMetaType.RESPONSE:
            late_guidance = await consume_pending_proactive_guidance_message(
                self, task_id
            )
            if late_guidance:
                directive = (
                    "Runtime mid-turn requester steering arrived before the terminal task response "
                    "was committed. Discard the previous draft answer and continue using this "
                    "requester input as authoritative steering:\n"
                    f"{late_guidance}"
                )
                await self.task_manager.operations_runtime.run(
                    self.task_manager.append_runtime_resume_directive,
                    task_id,
                    directive,
                )
                await self.task_manager.operations_runtime.run(
                    self.task_manager.append_history_entry,
                    task_id,
                    "Terminal response deferred because mid-turn requester steering arrived before commit.",
                    entry_type=TaskHistoryType.TASK_EVENT,
                    importance=TaskHistoryImportance.HIGH,
                    timestamp=now_ts,
                    details={"event": "task_steering_terminal_commit_deferred"},
                )
                await self.task_manager.operations_runtime.run(
                    self.task_manager.update_main_task_state,
                    task_id,
                    ProgressState.ACCEPTED,
                    now_ts,
                )
                await self.task_manager.operations_runtime.run(
                    self.task_manager.enqueue_task, task_id, front=True
                )
                return
            if await self.task_manager.operations_runtime.run(
                self.task_manager.get_task_info, task_id
            ) is not None and not await self.task_manager.operations_runtime.run(
                self.task_manager.plan_coordinator.is_final_review_pending, task_id
            ):
                task_info = await self.task_manager.operations_runtime.run(
                    self.task_manager.update_task_result,
                    task_info.task.task_id,
                    TaskResultUpdate(
                        answer=task_result.answer, errors=task_result.errors
                    ),
                )
                if task_info is None:
                    return
                if task_result.task_plan:
                    await self.task_manager.operations_runtime.run(
                        self.task_manager.set_task_plan,
                        task_id,
                        task_result.task_plan,
                        agent_name=self.name,
                        agent_id=self.id,
                        rationale="Updated from completed task result.",
                    )
                await finalize_conversation_turn(
                    conversation_store=self.stores.conversation_store,
                    conversation_compactor=self.stores.conversation_compactor,
                    conversation_artifact_offloader=self.stores.conversation_artifact_offloader,
                    strands_messages=task_strands_messages(task_info.task.task_id),
                    task_manager=self.task_manager,
                    task_info=task_info,
                    task_status=ProgressState.COMPLETED.value,
                    logger=self.logger,
                    agent_id=self.id,
                    team_id=self.team_id,
                    named_agent_type=self.named_agent_type,
                    summary_generator=self.stores.conversation_summary_generator,
                    publish=getattr(self, "_publish_turn_outbound", None),
                    agent_name=getattr(self, "name", None),
                    schedule_background=background_compaction_scheduler_for_agent(self),
                    agent=self,
                )
                await self.notify_context_after_turn(
                    task_info=task_info,
                    task_status=ProgressState.COMPLETED.value,
                )
                await self._complete_task_and_schedule_aar_review(task_id, now_ts)
        elif task_result.task_type == MessageMetaType.REQUEST:
            if task_result.task_id == task_id:
                await _keep_held_answer_state(self, task_id)
                return
            self.logger.info(
                "Task %s generated a sub-Task REQUEST: %s", task_id, task_result.task_id
            )
            await self.task_manager.operations_runtime.run(
                self.task_manager.update_main_task_state,
                task_id,
                ProgressState.WAITING,
                now_ts,
            )
        return

    if isinstance(task_result, TaskQuery):
        self.logger.info(
            "Task %s generated a TaskQuery: %s", task_id, task_result.task_query_id
        )
        if task_result.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE:
            await self.task_manager.operations_runtime.run(
                self.task_manager.update_main_task_state,
                task_id,
                ProgressState.PAUSED,
                now_ts,
            )
        else:
            await self.task_manager.operations_runtime.run(
                self.task_manager.update_main_task_state,
                task_id,
                ProgressState.WAITING,
                now_ts,
            )
        return

    if (
        isinstance(task_result, SecureCredentialCollectionRequest)
        and task_result.request_type == MessageMetaType.REQUEST
    ):
        self.logger.info(
            "[%s] Task %s generated SecureCredentialCollectionRequest %s; waiting for broker result.",
            self.id,
            task_id,
            task_result.credential_request_id,
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.update_main_task_state,
            task_id,
            ProgressState.WAITING,
            now_ts,
        )
        return

    if (
        isinstance(task_result, SignupAutomationRequest)
        and task_result.request_type == MessageMetaType.REQUEST
    ):
        self.logger.info(
            "[%s] Task %s generated SignupAutomationRequest %s; waiting for signup or manual fallback result.",
            self.id,
            task_id,
            task_result.signup_request_id,
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.update_main_task_state,
            task_id,
            ProgressState.WAITING,
            now_ts,
        )
        return

    if isinstance(task_result, TaskSteering):
        self.logger.info(
            "Task %s generated TaskSteering: %s", task_id, task_result.steering_id
        )
        # send_interrupt_request_for_result already persisted WAITING for the local
        # wait; nothing is published. A fast local decision may already have resumed
        # this task.
        return


async def _keep_held_answer_state(self: Any, task_id: str) -> None:
    """Leave a task whose turn output was held back in the state its hold saved.

    A turn whose result is a request naming its own task had its output held
    back instead of sent: a final answer, or a delegation or question the
    plan-activation guard suppressed. Every hold saves the state the task
    needs before it returns that request:

    - delegated work or a TaskQuery still pending, a runtime plan running, or a
      delegation suppressed after plan activation: WAITING, until that work
      or answer wakes the task;
    - an open access workflow with unfinished steps: queued at the front to
      run again at once with a continuation note (``access_workflow_runtime``);
      the batch's state projection makes it PARTIAL.

    Only a delegated subtask (a request with another task id) makes the task
    wait here. Why: this handling used to write WAITING for a held answer too.
    On 2026-11-14 that removed the queue entry of a task its workflow hold had
    queued, so nothing ever ran it again and the person's later messages were
    accepted but never read.

    A task still in an executing state means a hold returned without saving
    one: nothing would release its slot except the orphaned-slot safety net,
    which hides the cause, so that is logged as a warning.
    """

    info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, task_id
    )
    state = info.state if info is not None else None
    if state is not None and self.task_manager.is_executing_state(state):
        self.logger.warning(
            "The turn's output was held back, but its hold saved no state for the task. "
            "event=held_output_state_not_saved task_id=%s state=%s",
            task_id,
            state.value,
        )
        return
    self.logger.info(
        "The turn's output was held back; the task keeps the state its hold saved. "
        "event=turn_output_held task_id=%s state=%s",
        task_id,
        state.value if state is not None else "missing",
    )


async def _maybe_offload_subtask_answer(
    self: Any,
    normalized_answer: Any,
    *,
    parent_task_id: str,
    subtask_id: str,
    subtask_info: Any,
    msg_header: Any,
    msg_meta: Any,
) -> tuple[Any, Optional[dict[str, Any]]]:
    """Offload an oversized worker answer into artifact storage before task-state update."""
    if not (isinstance(normalized_answer, str) and normalized_answer.strip()):
        return normalized_answer, None

    from custom_agents.worker_response_offloader import (
        bounded_worker_response_fallback,
        compress_offloaded_worker_response_async,
        maybe_offload_worker_response,
        resolve_worker_response_max_inline_tokens,
    )
    from runtime_settings.runtime_paths import agent_layout

    max_inline_tokens = resolve_worker_response_max_inline_tokens(self)
    # Byte-level BPE never produces more tokens than UTF-8 bytes; short answers skip thread dispatch.
    if len(normalized_answer.encode("utf-8")) <= max_inline_tokens:
        return normalized_answer, None

    active_model = getattr(getattr(self, "strands_runtime", None), "strands_model", None)
    parent_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, parent_task_id
    )
    parent_meta = getattr(parent_info, "meta", None) if parent_info is not None else None
    root_tid = getattr(parent_info, "protocol1_root_task_id", None) if parent_info is not None else None
    if not root_tid:
        root_tid = await self.task_manager.operations_runtime.run(
            self.task_manager.runtime_operations_coordinator.resolve_root_task_id,
            parent_task_id,
        )
    stores = getattr(self, "stores", None)
    is_lead = bool(getattr(self, "is_team_lead", False))
    exceeded_limit, offloaded = await asyncio.to_thread(
        maybe_offload_worker_response,
        normalized_answer,
        artifact_root=agent_layout(self).tool_results_dir,
        parent_task_id=parent_task_id,
        subtask_id=subtask_id,
        team_id=str(getattr(self, "team_id", "") or ""),
        agent_id=str(getattr(self, "id", "") or ""),
        named_agent_type=getattr(self, "named_agent_type", None),
        conversation_id=getattr(parent_meta, "conversation_id", None),
        owner_person_id=getattr(parent_info, "owner_person_id", None) if parent_info is not None else None,
        worker_agent_id=getattr(msg_header, "from_agent_id", None),
        worker_agent_type=(
            getattr(msg_meta, "from_named_agent_type", None)
            or getattr(getattr(subtask_info, "meta", None), "to_named_agent_type", None)
        ),
        root_task_id=root_tid,
        artifact_repository=getattr(stores, "artifact_repository", None) if stores is not None else None,
        conversation_store=getattr(stores, "conversation_store", None) if stores is not None else None,
        max_inline_tokens=max_inline_tokens,
        model=active_model,
        is_team_lead=is_lead,
        logger_=self.logger,
    )
    if offloaded is not None:
        # Artifact is already durably saved and registered; attempt optional System 1
        # executive compression off the storage lane (seamless fallback to head+tail preview).
        replacement_text = await compress_offloaded_worker_response_async(
            self,
            offloaded=offloaded,
            raw_answer=normalized_answer,
            subtask_id=subtask_id,
            owner_person_id=getattr(parent_info, "owner_person_id", None) if parent_info is not None else None,
            parent_meta=parent_meta,
            parent_found=(parent_info is not None),
            is_team_lead=is_lead,
            model=active_model,
            logger_=self.logger,
        )
        return replacement_text, offloaded.handle_dict()
    if exceeded_limit:
        fallback = await asyncio.to_thread(
            bounded_worker_response_fallback,
            normalized_answer,
            subtask_id=subtask_id,
            model=active_model,
            is_team_lead=is_lead,
        )
        return fallback, None
    return normalized_answer, None


async def _attach_offloaded_worker_handle(
    self: Any,
    *,
    parent_task_id: str,
    subtask_id: str,
    offloaded_handle: Optional[dict[str, Any]],
    now_ts: str,
) -> None:
    """Attach the offloaded artifact handle onto the WorkLedger subtask label after state transition."""
    if not offloaded_handle:
        return
    from custom_agents.label_intent import work_ledger_for_agent
    from custom_agents.work_ledger import (
        LABEL_KIND_SUBTASK,
        WorkLedgerChanges,
        WorkLedgerLabelStateUpdate,
    )

    ledger = work_ledger_for_agent(self)
    if ledger is None:
        return
    try:
        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(
                label_updates=(
                    WorkLedgerLabelStateUpdate(
                        task_id=parent_task_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=subtask_id,
                        state=None,
                        metadata_patch={"offloaded_answer_handle": offloaded_handle},
                        now=now_ts,
                    ),
                ),
            ),
            durable=False,
        )
    except Exception as exc:
        self.logger.warning(
            "Failed to attach offloaded worker-response handle to WorkLedger label. "
            "event=worker_response_ledger_handle_attach_failed parent_task_id=%s "
            "subtask_id=%s error=%s",
            parent_task_id,
            subtask_id,
            exc,
        )


async def _record_lead_worker_outcome_structural_tags(
    self: Any,
    *,
    parent_task_id: str,
    subtask_id: str,
    subtask_info: Any,
    sub_task_response: Task,
    msg_meta: MessageMeta,
) -> None:
    """Persist zero-LLM lead_worker structural outcome tags onto the parent conversation turn."""

    stores = getattr(self, "stores", None)
    conv_store = getattr(stores, "conversation_store", None) if stores is not None else None
    if conv_store is None:
        return

    from custom_agents.structural_turn_tagging import (
        INTERACTION_CLASS_LEAD_WORKER,
        persist_structural_tags_for_turn,
    )
    from custom_agents.worker_response_offloader import resolve_subtask_provenance

    def _write_outcome_tags() -> None:
        parent_info = self.task_manager.get_task_info(parent_task_id)
        turn_getter = getattr(conv_store, "get_turn_by_task_id", None)
        parent_turn = turn_getter(parent_task_id) if callable(turn_getter) else None
        if not isinstance(parent_turn, Mapping) or not parent_turn.get("conversation_id") or parent_turn.get("turn_index") is None:
            self.logger.debug(
                "Skipped lead_worker outcome structural tags because parent task has no conversation turn. "
                "event=lead_worker_outcome_tags_skipped_no_parent_turn parent_task_id=%s subtask_id=%s",
                parent_task_id,
                subtask_id,
            )
            return
        parent_owner = str(
            getattr(parent_info, "owner_person_id", None)
            or parent_turn.get("owner_canonical_user_id")
            or ""
        ).strip()
        root_tid = getattr(parent_info, "protocol1_root_task_id", None) if parent_info is not None else None
        prov = resolve_subtask_provenance(
            conv_store,
            subtask_id=subtask_id,
            parent_task_id=parent_task_id,
            root_task_id=root_tid,
            logger_=self.logger,
        )
        worker_type = (
            getattr(msg_meta, "from_named_agent_type", None)
            or getattr(getattr(subtask_info, "meta", None), "to_named_agent_type", None)
            or getattr(msg_meta, "from_agent_name", None)
        )
        persist_structural_tags_for_turn(
            conversation_store=conv_store,
            conversation_id=str(parent_turn["conversation_id"]),
            turn_index=int(parent_turn["turn_index"]),
            expected_owner_canonical_user_id=parent_owner,
            interaction_class=INTERACTION_CLASS_LEAD_WORKER,
            team_id=getattr(self, "team_id", None),
            agent_id=getattr(self, "id", None),
            from_tainted_turn=prov.external_content_tainted,
            task_info=subtask_info,
            subtask_response=sub_task_response,
            extra_worker_agent_type=str(worker_type or "").strip() or None,
            is_terminal_outcome=True,
            expected_task_id=parent_task_id,
        )

    try:
        await self.task_manager.operations_runtime.run(_write_outcome_tags)
    except Exception as exc:  # noqa: BLE001 - outcome tagging must never break subtask handling
        self.logger.warning(
            "Failed to record lead_worker outcome structural tags. "
            "event=lead_worker_outcome_tags_failed parent_task_id=%s subtask_id=%s error=%s",
            parent_task_id,
            subtask_id,
            exc,
        )


async def _handle_task_response(
    self,
    sub_task_response: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    from_runtime_mailbox: bool = False,
) -> None:
    """
    Handle a Task result returned by another agent for a subtask this agent initiated.

    Args:
        sub_task_response (Task): The Task object representing the completed subtask response.
        msg_header (MessageHeader): The MessageHeader of the incoming response message.
        msg_meta (MessageMeta): The MessageMeta of the incoming response message.
    """
    subtask_id = sub_task_response.task_id
    parent_task_id = sub_task_response.parent_task_id
    now_ts = datetime.now(timezone.utc).isoformat()

    if not parent_task_id:
        self.logger.error(
            f"[{self.id}] Received subtask response {subtask_id} without a parent_task_id. Discarding."
        )
        return

    if not from_runtime_mailbox:
        root_task_id = task_response_root_task_id(
            self.task_manager.runtime_operations_coordinator.resolve_root_task_id, sub_task_response
        )
        if await self.task_manager.operations_runtime.run(
            self.get_runtime_coordinator().defer_envelope_if_blocked,
            root_task_id=root_task_id,
            event_type="task_response",
            event_class="deferrable",
            content=sub_task_response,
            header=msg_header,
            meta=msg_meta,
            related_task_id=subtask_id,
        ):
            return

    if not await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, parent_task_id
    ):
        from custom_agents.orphaned_subtasks import stop_report_for_ended_parent

        # A worker still reporting progress on work whose request ended is told
        # to stop; a final result needs no reply.
        latest = sub_task_response.task_state[-1][0] if sub_task_response.task_state else None
        if latest is not None and await self.task_manager.operations_runtime.run(
            self.task_manager.is_terminal_state, latest
        ):
            stopped = False
        else:
            stopped = await stop_report_for_ended_parent(
                self,
                parent_task_id=parent_task_id,
                child_task_id=subtask_id,
                msg_header=msg_header,
            )
        if not stopped:
            self.logger.error(
                f"[{self.id}] Parent task {parent_task_id} for subtask {subtask_id} not found. Ignoring."
            )
        return

    subtask_info: TaskInfo = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, subtask_id
    )
    if not subtask_info:
        self.logger.error(
            f"[{self.id}] Received response for unknown subtask {subtask_id}. Discarding."
        )
        return
    from custom_agents.delegated_work_runtime import task_response_matches_holder

    if not await self.task_manager.operations_runtime.run(
        partial(task_response_matches_holder, self), subtask_info, sub_task_response, msg_header.from_agent_id
    ):
        return
    if subtask_info.state in {
        ProgressState.COMPLETED,
        ProgressState.FAILED,
        ProgressState.CANCELLED,
        ProgressState.ABANDONED,
    }:
        self.logger.warning(
            "[%s] event=duplicate_subtask_response_ignored subtask_id=%s parent_task_id=%s "
            "state=%s message_id=%s idempotency_key=%s",
            self.id,
            subtask_id,
            parent_task_id,
            subtask_info.state.value,
            getattr(msg_header, "message_id", None),
            getattr(msg_header, "idempotency_key", None),
        )
        return
    # The result of an escalation may bring the files the person sent the
    # team lead for it; they become the waiting task's own before it resumes.
    await SENT_FILES_PORT.require().keep_escalation_result_files(self, subtask_info, sub_task_response)

    if sub_task_response.task_state:
        next_state = sub_task_response.task_state[-1][0]
        next_state_timestamp = sub_task_response.task_state[-1][1]
    else:
        next_state = (
            ProgressState.COMPLETED
            if sub_task_response.task_type == MessageMetaType.RESPONSE
            else ProgressState.WAITING
        )
        next_state_timestamp = now_ts
        self.logger.info(
            f"[{self.id}] Subtask {subtask_id} omitted task_state; "
            f"inferring {next_state.value} at {next_state_timestamp}."
        )

    # Update subtask payload first; terminal state changes are compare-and-set
    # so a late timeout cannot overwrite a completed worker response.
    raw_answer = sub_task_response.answer
    normalized_answer = raw_answer.answer if isinstance(raw_answer, TaskAnswer) else raw_answer
    normalized_answer, offloaded_handle = await _maybe_offload_subtask_answer(
        self,
        normalized_answer,
        parent_task_id=parent_task_id,
        subtask_id=subtask_id,
        subtask_info=subtask_info,
        msg_header=msg_header,
        msg_meta=msg_meta,
    )
    from ua_kernel.shared_work_text import (
        SUBTASK_COORDINATION_SUMMARY_EVENT,
        extract_coordination_events_from_task,
        render_coordination_events_line,
    )

    non_coord_history: list[Any] = []
    if sub_task_response.execution_history:
        # Protocol 1 decoded coordination entries are appended (never passed to
        # update_task_result) so lead-side subtask history (e.g. redispatch counters) is preserved.
        non_coord_history = [
            entry
            for entry in sub_task_response.execution_history
            if not (
                isinstance(getattr(entry, "details", None), dict)
                and entry.details.get("event") == SUBTASK_COORDINATION_SUMMARY_EVENT
            )
        ]

    # Commit answer, history/plan, parent taint, and terminal state inside ONE serialized
    # task-lane operation so no concurrent writer can interleave between the terminal check
    # and the transition, while writing answer and taint BEFORE the terminal transition so
    # a failed write or process stop leaves the subtask non-terminal and safely redeliverable.
    allowed_from_states = {
        ProgressState.ACCEPTED,
        ProgressState.IN_PROGRESS,
        ProgressState.WAITING,
        ProgressState.PAUSED,
        ProgressState.PARTIAL,
        ProgressState.RETRYING,
        ProgressState.UNDEFINED,
    }

    def _commit_subtask_response_atomically() -> tuple[str, Any]:
        current = self.task_manager.get_task_info(subtask_id)
        if current is None or current.state in {
            ProgressState.COMPLETED,
            ProgressState.FAILED,
            ProgressState.CANCELLED,
            ProgressState.ABANDONED,
        }:
            return ("already_terminal", None)
        if self.task_manager.is_execution_cancelled(subtask_id):
            return ("cancelled", None)

        will_terminalize = self.task_manager.is_terminal_state(next_state)
        if will_terminalize and current.state not in allowed_from_states:
            return ("transition_rejected", None)

        updated = self.task_manager.update_task_result(
            subtask_id,
            TaskResultUpdate(
                answer=normalized_answer,
                errors=sub_task_response.errors,
                failure=sub_task_response.failure,
            ),
        )
        if updated is None:
            return ("result_rejected", None)

        if non_coord_history:
            history_source = sub_task_response.model_copy(
                update={"execution_history": non_coord_history}
            )
            from custom_agents import delegation_runtime

            updated_with_history = self.task_manager.update_task_result(
                updated.task.task_id,
                TaskResultUpdate(
                    execution_history=delegation_runtime._task_response_history_transport_copy(
                        history_source
                    )
                ),
            )
            if updated_with_history is None:
                return ("history_rejected", None)
            updated = updated_with_history

        if sub_task_response.task_plan:
            self.task_manager.set_task_plan(
                subtask_id,
                sub_task_response.task_plan,
                agent_name=msg_meta.from_agent_name,
                agent_id=msg_header.from_agent_id,
                rationale="Updated from delegated subtask response.",
            )

        if (
            isinstance(offloaded_handle, Mapping)
            and bool(offloaded_handle.get("external_content_tainted"))
        ):
            from custom_agents.turn_provenance import record_durable_task_taint

            taint_sources = tuple(offloaded_handle.get("taint_sources") or ()) or (
                f"worker_response:{subtask_id}",
            )
            record_durable_task_taint(
                self,
                tainted=True,
                taint_sources=taint_sources,
                task_id=parent_task_id,
            )

        if will_terminalize:
            transitioned = self.task_manager.runtime_operations_coordinator.try_transition_task_state(
                subtask_id,
                allowed_from=allowed_from_states,
                to_state=next_state,
                timestamp=next_state_timestamp,
                reason="Delegated subtask response arrived.",
                event_id=self.get_runtime_coordinator().replay_event_id,
                source="coordinator",
            )
            if not transitioned:
                return ("transition_rejected", None)
        else:
            self.task_manager.update_main_task_state(
                subtask_id,
                next_state,
                next_state_timestamp,
            )

        return ("committed", updated)

    commit_status, subtask_info = await self.task_manager.operations_runtime.run(
        _commit_subtask_response_atomically
    )
    if commit_status != "committed" or subtask_info is None:
        self.logger.warning(
            "[%s] Dropped subtask response commit without terminalizing subtask. "
            "event=subtask_response_commit_dropped subtask_id=%s parent_task_id=%s reason=%s",
            self.id,
            subtask_id,
            parent_task_id,
            commit_status,
        )
        return
    await _attach_offloaded_worker_handle(
        self,
        parent_task_id=parent_task_id,
        subtask_id=subtask_id,
        offloaded_handle=offloaded_handle,
        now_ts=now_ts,
    )
    await self.task_manager.operations_runtime.run(
        self.task_manager.bubble_subtask_result,
        parent_task_id,
        subtask_info.task.task_id,
    )
    if next_state in (ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED):
        await _record_lead_worker_outcome_structural_tags(
            self,
            parent_task_id=parent_task_id,
            subtask_id=subtask_id,
            subtask_info=subtask_info,
            sub_task_response=sub_task_response,
            msg_meta=msg_meta,
        )
    subtask_coordination = extract_coordination_events_from_task(sub_task_response)
    if subtask_coordination:
        coord_line = render_coordination_events_line(subtask_coordination)
        if coord_line:
            await self.task_manager.operations_runtime.run(
                partial(
                    self.task_manager.append_history_entry,
                    subtask_info.task.task_id,
                    f"Coordination: {coord_line}",
                    entry_type=TaskHistoryType.SUBTASK_EVENT,
                    importance=TaskHistoryImportance.HIGH,
                    agent_name=msg_meta.from_agent_name,
                    details={
                        "event": SUBTASK_COORDINATION_SUMMARY_EVENT,
                        "coordination": subtask_coordination,
                    },
                )
            )
            await self.task_manager.operations_runtime.run(
                partial(
                    self.task_manager.append_history_entry,
                    parent_task_id,
                    f"Subtask {subtask_info.task.task_id} coordination: {coord_line}",
                    entry_type=TaskHistoryType.SUBTASK_EVENT,
                    importance=TaskHistoryImportance.HIGH,
                    related_task_id=subtask_info.task.task_id,
                    agent_name=msg_meta.from_agent_name,
                    details={
                        "event": SUBTASK_COORDINATION_SUMMARY_EVENT,
                        "coordination": subtask_coordination,
                    },
                )
            )
    if next_state == ProgressState.PAUSED:
        paused_trigger = (
            self._recoverable_trigger_from_task_history(sub_task_response)
            or RecoverablePauseTrigger.SPECIALIST_RUNTIME_BUDGET_PAUSE
        )
        should_ask_requester = (
            paused_trigger == RecoverablePauseTrigger.PROVIDER_OVERLOADED
            and self._runtime_budget_trigger_enabled(paused_trigger)
        ) or (
            paused_trigger == RecoverablePauseTrigger.SPECIALIST_RUNTIME_BUDGET_PAUSE
            and self._runtime_budget_policy_mode()
            == RuntimeBudgetPolicyMode.USER_GUIDED.value
            and self._runtime_budget_trigger_enabled(paused_trigger)
        )
        parent_task_info = await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_info, parent_task_id
        )
        if (
            parent_task_info is not None
            and should_ask_requester
            and await self.task_manager.operations_runtime.run(
                self.task_manager.count_recoverable_pauses,
                parent_task_info.task.task_id,
            )
            < self._max_user_guided_pauses_per_task()
        ):
            target_label = (
                msg_meta.from_agent_name
                or msg_header.from_agent_id
                or getattr(msg_meta, "from_named_agent_type", None)
                or "a delegated worker"
            )
            detail = f"{target_label} reached a runtime budget while working on a delegated part of the task"
            error_detail = " ".join(
                str(error)
                for error in (sub_task_response.errors or [])
                if str(error).strip()
            )
            friendly_reason = self._friendly_budget_reason(
                trigger=paused_trigger,
                msg_content=parent_task_info.task,
                detail=(error_detail or detail),
            )
            await self._send_runtime_pause_query(
                task_info=parent_task_info,
                trigger=paused_trigger,
                friendly_reason=friendly_reason,
                base_tool_call_limit=self.resolved_max_tool_calls_per_task(),
                affected_subtask_id=subtask_id,
                affected_agent_id=msg_header.from_agent_id,
                affected_named_agent_type=getattr(
                    msg_meta, "from_named_agent_type", None
                ),
            )
            return
        if parent_task_info is not None:
            failure_summary = (
                "Delegated work paused after a recoverable runtime error, but requester guidance is unavailable; "
                "marking the subtask failed so the parent can continue with the recorded error."
            )
            subtask_info = await self.task_manager.operations_runtime.run(
                self.task_manager.update_task_result,
                subtask_info.task.task_id,
                TaskResultUpdate(
                    errors=list(
                        dict.fromkeys(
                            [*(subtask_info.task.errors or []), failure_summary]
                        )
                    )
                ),
            )
            if subtask_info is None:
                return
            await self.task_manager.operations_runtime.run(
                self.task_manager.runtime_operations_coordinator.try_transition_task_state,
                subtask_info.task.task_id,
                allowed_from={ProgressState.PAUSED},
                to_state=ProgressState.FAILED,
                timestamp=now_ts,
                source="runtime_pause_resolution",
                reason=failure_summary,
            )
            await self.task_manager.operations_runtime.run(
                self.task_manager.bubble_subtask_result,
                parent_task_id,
                subtask_info.task.task_id,
            )
            await self.task_manager.operations_runtime.run(
                self.task_manager.append_history_entry,
                parent_task_id,
                failure_summary,
                entry_type=TaskHistoryType.SUBTASK_EVENT,
                importance=TaskHistoryImportance.CRITICAL,
                timestamp=now_ts,
                agent_name=self.name,
                agent_id=self.id,
                related_task_id=subtask_id,
                details={
                    "action": "paused_subtask_failed_without_requester_guidance",
                    "subtask_id": subtask_id,
                    "trigger": paused_trigger.value,
                },
            )
            await self.resume_parent_task_if_ready(parent_task_id)
        return
    if getattr(sub_task_response, "failure", None) is not None:
        from custom_agents.delegation_wake import wake_for_failed_delegation

        # A typed failure (provider limits, lost workers) needs a decision now,
        # even while other delegated tasks still run.
        if await wake_for_failed_delegation(
            self, parent_task_id=parent_task_id, subtask_info=subtask_info
        ):
            return
    await self.resume_parent_task_if_ready(parent_task_id)

"""Task request, response, query, and local execution-loop helpers."""

from __future__ import annotations

from custom_agents.strands_parts import task_strands_messages
from custom_messages.records.task_results import TaskResultUpdate

import asyncio
import json
from datetime import datetime, timezone
from functools import partial
from typing import Any, Awaitable, Callable, Optional, Union


from custom_tools.runtime_context import DurableWaitPaused, task_work
from runtime_hosting.agent_execution import MAIN_LANE
from custom_agents.control_runtime import handle_interrupted_turn
from custom_agents.lease_loss_wind_down import may_start_next_task
from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.task_terminalization_runtime import (
    mark_requester_notified_best_effort,
    mark_turn_finalized_best_effort,
    run_fail_task,
)
from custom_agents.delegated_work_runtime import send_task_claim
from custom_agents.task_custody import (
    CUSTODY_FINISHED_MEANWHILE,
    CUSTODY_HANDED_BACK,
    CUSTODY_RELEASED_MEANWHILE,
    CUSTODY_TAKEN_MEANWHILE,
    CustodyDecision,
    log_dropped_copy,
)
from custom_agents.task_custody import check_admission as check_task_custody
from storage.task_custody_repository import TaskCustodyConflict, TaskCustodyFinished, TaskCustodyReleased
from custom_agents.worker_handback_runtime import apply_redispatch_notice
from custom_agents.conversation_attachments import (
    QUESTION_ANSWER_MESSAGE_TYPE,
    TASK_NOT_FOUND_REASON,
    UploadFolders,
    admit_request_files,
    answer_files_check,
    log_refused_files,
)
from custom_agents.sent_files_runtime import keep_escalation_result_files, keep_sent_files
from custom_agents.conversation_delivery_runtime import handle_delivery_receipt
from custom_agents.conversation_runtime import (
    ensure_task_conversation_context,
    finalize_conversation_turn,
    record_task_conversation_history,
)
from custom_agents.message_routing import (
    build_outgoing_meta,
    construct_header,
    resolve_outgoing_routing,
)
from custom_agents.model_failover_runtime import ProviderFailoverRequeued
from custom_agents.runtime_budget_policy import runtime_pause_identity
from access_control.identity import ISSUER_GATEWAY, ISSUER_SCHEDULER, IdentityRejected
from access_control.ownership import (
    request_context_id,
    scheduler_request_access,
    task_request_access,
)
from custom_agents.access_runtime import (
    ResolvedMetaIdentity,
    meta_has_signed_identity,
    report_verified_person_claim,
    resolve_meta_identity_strict,
)
from custom_agents.task_context_runtime import (
    context_verifier,
    lookup_team_lead_parent_context,
    matches_own_top_level_scheduled_run,
    matches_worker_scheduled_parent,
    parent_context_matches,
    sign_system_escalation,
    validate_system_escalation_source,
)
from custom_agents.provider_error_runtime import (
    PROVIDER_TIMEOUT_USER_MESSAGE,
)
from custom_agents.task_manager import TaskInfo
from custom_agents.task_admission_runtime import report_failed_admission
from custom_agents.task_queue_notifications import check_queue_pressure
from custom_messages.contracts.runtime_snapshot_v3 import RecoverablePauseRecord
from custom_agents.task_steering_runtime import (
    consume_pending_proactive_guidance_message,
)
from custom_agents.task_runtime_coordinator import (
    task_query_response_root_task_id,
    task_response_root_task_id,
)
from custom_agents.task_resume_runtime import resume_task_with_directive
from custom_agents.turn_action_outbox_runtime import TurnActionRecoveryScheduled
from custom_agents.turn_failure_runtime import (
    fail_task_after_turn_error,
    release_orphaned_execution_slot,
    settle_failed_turn,
)
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SignupAutomationRequest,
)
from custom_messages.contracts.access_v2 import TaskContextV1
from custom_messages.contracts.delivery_v1 import DeliveryReceipt
from custom_messages.contracts.envelope_v1 import CommsMessage, MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering, TaskQuery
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

# What a specialist that asked for a credential form or signup is told: only
# TeamArchitect may ask the person (ADR-018), so it escalates instead.
DELEGATE_CREDENTIAL_REQUEST_REFUSAL = (
    "Only TeamArchitect may ask the person for credentials, sign-ins or accounts. "
    "Use manager_escalation with escalation_type needs_user_input: name the service "
    "and what the task needs it for. TeamArchitect sets it up with the person and "
    "answers; then continue the task."
)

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
        self.task_manager.try_transition_task_state,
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
        "signup action. When the credential was stored, go on with the next step of "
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

    if _is_credential_deletion_result(credential_result):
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
        repair_recorder=getattr(self, "_record_runtime_repair_anomaly", None),
    )
    header = await construct_header(
        comms_message=CommsMessage(
            msg_content=response_task,
            msg_meta=response_meta,
        ),
        explicit_to_path=None,
        route_response_to_self=False,
        agent_id=self.id,
        agent_name=self.name,
        team_id=self.team_id,
        named_agent_type_queue_map=self.named_agent_type_queue_map,
        agent_id_by_name=self._agent_id_by_name,
        logger=self._logger,
        repair_recorder=getattr(self, "_record_runtime_repair_anomaly", None),
    )
    routing_key = await resolve_outgoing_routing(
        content=response_task,
        header=header,
        incoming_header=incoming_header,
        incoming_meta=incoming_meta,
        agent_id_by_name=self._agent_id_by_name,
        named_agent_type_queue_map=self.named_agent_type_queue_map,
        team_id=self.team_id,
        logger=self._logger,
        agent_id=self.id,
        repair_recorder=getattr(self, "_record_runtime_repair_anomaly", None),
    )
    publish_team_id = self._extract_team_id_from_routing_value(routing_key)
    await self.team_comms.send_message(
        message=MessageEnvelope(
            msg_content=response_task,
            msg_meta=response_meta,
            msg_header=header,
        ),
        routing_key=routing_key,
        team_id=(
            publish_team_id
            if publish_team_id and publish_team_id != self.team_id
            else None
        ),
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


async def refuse_credential_request_from_delegate(
    self,
    request: Union[SecureCredentialCollectionRequest, SignupAutomationRequest],
    incoming_header: MessageHeader,
    incoming_meta: MessageMeta,
) -> None:
    """Answer a credential-form or signup request another agent sent here.

    Specialists have no such actions, and TeamArchitect's own requests go to the
    person's chat (``message_routing.requester_bound_primary_route``), so a
    request reaching an agent comes from a specialist of another release or a
    legacy output path. Until 2026-10-07 it was dropped as an unhandled type and
    the specialist waited until the watchdog failed its task. The refusal is a
    non-terminal ``SecureCredentialCollectionResult`` with ``continue_task``, so
    the specialist's task resumes and its model escalates instead.
    """

    request_id = (
        request.credential_request_id
        if isinstance(request, SecureCredentialCollectionRequest)
        else request.signup_request_id
    )
    route = incoming_header.from_agent_id or incoming_header.response_routing_key
    self._logger.warning(
        "[%s] Refused a credential request another agent sent here. "
        "event=delegate_credential_request_refused request_type=%s request_id=%s "
        "sender_agent_id=%s parent_task_id=%s service_name=%s",
        self.id,
        type(request).__name__,
        request_id,
        route or "-",
        request.parent_task_id or "-",
        request.service_name,
    )
    if not route or route == self.id:
        self._logger.error(
            "[%s] Cannot answer a refused credential request without its sender. "
            "event=delegate_credential_request_refusal_unroutable request_id=%s",
            self.id,
            request_id,
        )
        return
    refusal = SecureCredentialCollectionResult(
        credential_request_id=request_id,
        status="credential_unavailable",
        credential_key=request.credential_key,
        service_name=request.service_name,
        display_name=getattr(request, "display_name", None),
        parent_task_id=request.parent_task_id,
        message=DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
        error=DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
        continue_task=True,
    )
    await self.team_comms.send_message(
        message=MessageEnvelope(
            msg_content=refusal,
            msg_header=MessageHeader(
                from_agent_id=self.id,
                to_routing_path=route,
                response_routing_key=self.id,
                idempotency_key=f"{request_id}:refused",
            ),
            msg_meta=MessageMeta(
                from_agent_name=self.name,
                msg_correlation_id=incoming_meta.msg_correlation_id,
                conversation_id=incoming_meta.conversation_id,
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=False,
            ),
        ),
        routing_key=route,
    )


async def _handle_secure_credential_collection_result(
    self,
    credential_result: SecureCredentialCollectionResult,
    incoming_msg_header: MessageHeader,
    incoming_msg_meta: MessageMeta,
):
    """Resume a task after broker-owned credential collection completes."""
    parent_task_id = credential_result.parent_task_id
    self._logger.info(
        "[%s] Received secure credential result %s status=%s parent_task_id=%s credential_key=%s.",
        self.id,
        credential_result.credential_request_id,
        credential_result.status,
        parent_task_id,
        credential_result.credential_key,
    )
    if not parent_task_id:
        self._logger.error(
            "[%s] Secure credential result %s lacks parent_task_id. Closing the "
            "requester continuation without resuming a task.",
            self.id,
            credential_result.credential_request_id,
        )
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
    if not parent_task_info:
        self._logger.error(
            "[%s] Parent task %s for secure credential result %s was not active. "
            "Closing the requester continuation without reviving the task.",
            self.id,
            parent_task_id,
            credential_result.credential_request_id,
        )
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

    now_ts = datetime.now(timezone.utc).isoformat()
    await self.task_manager.operations_runtime.run(
        self.task_manager.append_history_entry,
        parent_task_id,
        f"Secure credential result for {credential_result.credential_key}: {credential_result.status}.",
        source=TaskHistorySource.SYSTEM,
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=now_ts,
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
    if self._conversation_store and getattr(
        parent_task_info.meta, "conversation_id", None
    ):
        await self.task_manager.operations_runtime.run(
            self._conversation_store.append_clarification,
            task_id=parent_task_id,
            message=(
                f"secure credential result for {credential_result.credential_key}: "
                f"{credential_result.status}. {credential_result.message}"
            ).strip(),
        )

    terminal_result_kind: Optional[str] = None
    terminal_succeeded = False
    terminal_answer = ""
    if credential_result.continue_task:
        # The task has more to do after the form (it said so in its request):
        # it resumes through the model below instead of ending here.
        pass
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
                conversation_store=self._conversation_store,
                conversation_compactor=self._conversation_compactor,
                conversation_artifact_offloader=self._conversation_artifact_offloader,
                strands_messages=task_strands_messages(parent_task_info.task.task_id),
                task_manager=self.task_manager,
                task_info=parent_task_info,
                task_status=ProgressState.COMPLETED.value,
                logger=self._logger,
                agent_id=self.id,
                team_id=self.team_id,
                named_agent_type=self.named_agent_type,
                summary_generator=self._conversation_summary_generator,
            )
            await self._notify_context_after_turn(
                task_info=parent_task_info,
                task_status=ProgressState.COMPLETED.value,
            )
            await self._complete_task_and_schedule_aar_review(parent_task_id, now_ts)
        else:
            failure_summary = (
                credential_result.error or credential_result.message or terminal_answer
            )
            outcome = await run_fail_task(
                self,
                parent_task_id,
                failure_summary,
                now_ts,
                post_write_event="credential_result_fail_post_write_error",
                custody_moved_event="credential_result_fail_custody_moved",
                defer_archive_until_notified=False,
                requester_notified=True,
            )
            if not outcome.custody_lost:
                # Response was already sent above; record notification if task stays unarchived.
                await mark_requester_notified_best_effort(
                    self,
                    self.task_manager,
                    parent_task_id,
                    finish_archive=False,
                )
            await finalize_conversation_turn(
                conversation_store=self._conversation_store,
                conversation_compactor=self._conversation_compactor,
                conversation_artifact_offloader=self._conversation_artifact_offloader,
                strands_messages=task_strands_messages(parent_task_info.task.task_id),
                task_manager=self.task_manager,
                task_info=parent_task_info,
                task_status=ProgressState.FAILED.value,
                logger=self._logger,
                agent_id=self.id,
                team_id=self.team_id,
                named_agent_type=self.named_agent_type,
                summary_generator=self._conversation_summary_generator,
            )
            await self._notify_context_after_turn(
                task_info=parent_task_info,
                task_status=ProgressState.FAILED.value,
            )
            if not outcome.custody_lost:
                await mark_turn_finalized_best_effort(
                    self,
                    self.task_manager,
                    parent_task_id,
                    custody_moved_event="credential_result_fail_custody_moved",
                )
        self._logger.info(
            "[%s] Handled %s result %s status=%s as terminal task response for parent_task_id=%s.",
            self.id,
            terminal_result_kind,
            credential_result.credential_request_id,
            credential_result.status,
            parent_task_id,
        )
        return

    await resume_task_with_directive(
        self,
        parent_task_info,
        _credential_result_resume_directive(credential_result),
    )


async def _handle_task_query_message(
    self: Any,
    task_query_msg: TaskQuery,
    incoming_msg_header: MessageHeader,
    incoming_msg_meta: MessageMeta,
    *,
    from_runtime_mailbox: bool = False,
) -> None:
    """Handle a TaskQuery as the handling of its parent task (``runtime_context.task_work``)."""

    with task_work(task_query_msg.parent_task_id):
        await _handle_task_query_for_parent(
            self,
            task_query_msg,
            incoming_msg_header,
            incoming_msg_meta,
            from_runtime_mailbox=from_runtime_mailbox,
        )


async def _handle_task_query_for_parent(
    self,
    task_query_msg: TaskQuery,
    incoming_msg_header: MessageHeader,
    incoming_msg_meta: MessageMeta,
    *,
    from_runtime_mailbox: bool = False,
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
    self._logger.info(
        f"[{self.id}] Received TaskQuery {task_query_msg.task_query_id} of type {task_query_msg.query_type} for parent task {task_query_msg.parent_task_id}."
    )

    parent_task_id = task_query_msg.parent_task_id
    if not parent_task_id:
        self._logger.error(
            f"[{self.id}] TaskQuery {task_query_msg.task_query_id} lacks a parent_task_id. Discarding."
        )
        return

    if (
        task_query_msg.query_type == MessageMetaType.RESPONSE
        and not from_runtime_mailbox
    ):
        root_task_id = task_query_response_root_task_id(
            self.task_manager.resolve_root_task_id, task_query_msg
        )
        if await self.task_manager.operations_runtime.run(
            self._runtime_coordinator().defer_envelope_if_blocked,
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
            self._logger.error(
                f"[{self.id}] Parent task {parent_task_id} for TaskQuery not found. Discarding."
            )
        return

    # Files on the message are kept with its text, and only those the gateway
    # sent with this answer: the stored query and everything after use the copy.
    accepted_query = await _accept_answer_files(self, parent_task_info, task_query_msg, incoming_msg_meta)
    if accepted_query is None:
        self._logger.warning(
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
    )
    if self._conversation_store and getattr(
        parent_task_info.meta, "conversation_id", None
    ):
        actor = (
            getattr(incoming_msg_meta, "from_agent_name", None)
            or getattr(incoming_msg_header, "from_agent_id", None)
            or "unknown"
        )
        await self.task_manager.operations_runtime.run(
            self._conversation_store.append_clarification,
            task_id=parent_task_id,
            message=f"{task_query_msg.query_type.value} from {actor}: {task_query_msg.message}",
        )

    if task_query_msg.query_type == MessageMetaType.REQUEST:
        self._logger.info(
            f"[{self.id}] Processing TaskQuery REQUEST {task_query_msg.task_query_id} for LLM response."
        )
        try:
            return_query: TaskQuery = await self.process_llm_interaction(
                msg_content=task_query_msg,
                msg_header=incoming_msg_header,
                msg_meta=incoming_msg_meta,
            )
        except asyncio.CancelledError:
            # Runtime shutdown cancels this owner; a user stop cancels its child turn.
            if (owner := asyncio.current_task()) is not None and owner.cancelling():
                raise
            await handle_interrupted_turn(
                self, task_id=parent_task_id, task_info=parent_task_info
            )
            return
        self._logger.info(
            f"[{self.id}] Generated TaskQuery RESPONSE: [{return_query.task_query_id}]"
        )

    elif task_query_msg.query_type == MessageMetaType.RESPONSE:
        self._logger.info(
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
            decision = self._parse_runtime_pause_decision(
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
                    repair_recorder=getattr(
                        self, "_record_runtime_repair_anomaly", None
                    ),
                )
                header = await construct_header(
                    comms_message=CommsMessage(
                        msg_content=clarification, msg_meta=outgoing_meta
                    ),
                    explicit_to_path=None,
                    route_response_to_self=False,
                    agent_id=self.id,
                    agent_name=self.name,
                    team_id=self.team_id,
                    named_agent_type_queue_map=self.named_agent_type_queue_map,
                    agent_id_by_name=self._agent_id_by_name,
                    logger=self._logger,
                    repair_recorder=getattr(
                        self, "_record_runtime_repair_anomaly", None
                    ),
                )
                routing_key = await resolve_outgoing_routing(
                    content=clarification,
                    header=header,
                    incoming_header=parent_task_info.header,
                    incoming_meta=parent_task_info.meta,
                    agent_id_by_name=self._agent_id_by_name,
                    named_agent_type_queue_map=self.named_agent_type_queue_map,
                    team_id=self.team_id,
                    logger=self._logger,
                    agent_id=self.id,
                    repair_recorder=getattr(
                        self, "_record_runtime_repair_anomaly", None
                    ),
                )
                await self.team_comms.send_message(
                    message=MessageEnvelope(
                        msg_content=clarification,
                        msg_meta=outgoing_meta,
                        msg_header=header,
                    ),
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
                await self._cancel_task_tree_locally(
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
                    self._runtime_resume_directive(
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
                            self._resolved_max_tool_calls_per_task()
                        )
                    ),
                )
                await self.task_manager.operations_runtime.run(
                    self.task_manager.append_runtime_resume_directive,
                    parent_task_id,
                    self._runtime_resume_directive(decision, trigger_value),
                )
            if decision in {
                TaskQueryDecision.RESUME.value,
                TaskQueryDecision.RETRY.value,
            }:
                await self.task_manager.operations_runtime.run(
                    self.task_manager.append_runtime_resume_directive,
                    parent_task_id,
                    self._runtime_resume_directive(decision, trigger_value),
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

        if parent_task_info.state in {ProgressState.WAITING, ProgressState.PAUSED}:
            await self.task_manager.operations_runtime.run(
                self.task_manager.update_main_task_state,
                parent_task_id,
                ProgressState.IN_PROGRESS,
                now_ts,
            )

        try:
            result = await self.process_llm_interaction(
                msg_content=parent_task_info.task,
                msg_header=parent_task_info.header,
                msg_meta=parent_task_info.meta,
            )
        except asyncio.CancelledError:
            # Runtime shutdown cancels this owner; a user stop cancels its child turn.
            if (owner := asyncio.current_task()) is not None and owner.cancelling():
                raise
            await handle_interrupted_turn(
                self, task_id=parent_task_id, task_info=parent_task_info
            )
            return
        except Exception as exc:
            # The parent holds the execution slot (IN_PROGRESS above); release it.
            await settle_failed_turn(self, parent_task_id, parent_task_info, exc)
            return

        if (
            isinstance(result, Task)
            and result.answer
            and not await self.task_manager.operations_runtime.run(
                self.task_manager.is_final_review_pending, parent_task_id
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
                self._logger.info(
                    f"[{self.id}] Task: {parent_task_id} is now marked as COMPLETED"
                )
    else:
        self._logger.warning(
            f"[{self.id}] Received TaskQuery with unknown query_type: {task_query_msg.query_type}"
        )


async def _accept_answer_files(
    self: Any, task_info: TaskInfo, task_query: TaskQuery, msg_meta: MessageMeta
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
    decision = answer_files_check(task_info, task_query, msg_meta, team_id=str(getattr(self, "team_id", "") or ""))
    kept = await keep_sent_files(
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
    self._logger.warning(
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
    custody: CustodyDecision,
    admit: Callable[[Optional[str]], Awaitable[bool]],
    task_id: str,
    msg_header: MessageHeader,
    source_queue_name: Optional[str],
) -> Optional[bool]:
    """Run the admission save with the custody decision; None when the copy was dropped (logged)."""
    try:
        return await admit(custody.takeover_from)
    except TaskCustodyFinished as finished:
        await _drop_finished_copy(self, finished, msg_header, source_queue_name)
        return None
    except TaskCustodyReleased as released:
        return await _admit_after_holder_released(
            self, custody, released, admit, msg_header, source_queue_name
        )
    except TaskCustodyConflict as conflict:
        # Another agent claimed it between the check and the save.
        log_dropped_copy(self, task_id, CUSTODY_TAKEN_MEANWHILE, conflict.holder_agent_id)
        return None


async def _admit_after_holder_released(
    self: Any,
    custody: CustodyDecision,
    released: TaskCustodyReleased,
    admit: Callable[[Optional[str]], Awaitable[bool]],
    msg_header: MessageHeader,
    source_queue_name: Optional[str],
) -> Optional[bool]:
    """Admit or drop a copy whose holder released the task before the takeover's save.

    The holder named by the takeover was alive after all (2026-10-17). A
    task it finished is in the team's archive: the copy is dropped. A task it
    handed back after losing its lease is free, and this copy is the one the
    lead re-sent for it: it is admitted without a takeover. A holder judged
    gone that released the task otherwise (it handed it back, or dropped it
    because another agent holds it) left it to someone else: the copy is
    dropped, never claimed afresh. Returns the admission result, or None when
    the copy was dropped.
    """
    task_id = released.task_id
    if await _finished_by_team(self, task_id, msg_header, source_queue_name):
        return None
    if custody.reason != CUSTODY_HANDED_BACK:
        log_dropped_copy(self, task_id, CUSTODY_RELEASED_MEANWHILE, released.holder_agent_id)
        return None
    try:
        return await admit(None)
    except TaskCustodyFinished as finished:
        await _drop_finished_copy(self, finished, msg_header, source_queue_name)
        return None
    except TaskCustodyConflict as conflict:
        log_dropped_copy(self, task_id, CUSTODY_TAKEN_MEANWHILE, conflict.holder_agent_id)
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


_MAX_LOGGED_DROPPED_HISTORY_EVENTS = 5
_MAX_DROPPED_HISTORY_EVENT_CHARS = 60


def _format_dropped_history_events(entries: list[Any]) -> str:
    """Return a bounded, single-line sample of dropped incoming history labels."""

    labels: set[str] = set()
    for entry in entries:
        details = getattr(entry, "details", None) or {}
        raw_event = details.get("event") if isinstance(details, dict) else None
        if raw_event is not None and raw_event != "":
            text = str(raw_event)
            if len(text) > _MAX_DROPPED_HISTORY_EVENT_CHARS:
                text = text[:_MAX_DROPPED_HISTORY_EVENT_CHARS] + "..."
            labels.add(repr(text))
        else:
            entry_type = getattr(entry, "entry_type", None)
            entry_type_value = getattr(entry_type, "value", None)
            label = str(entry_type_value if entry_type_value is not None else (entry_type or "unknown"))
            labels.add(repr(label[:_MAX_DROPPED_HISTORY_EVENT_CHARS]))
    ordered = sorted(labels)
    sample = ordered[:_MAX_LOGGED_DROPPED_HISTORY_EVENTS]
    if len(ordered) > _MAX_LOGGED_DROPPED_HISTORY_EVENTS:
        sample.append(f"(+{len(ordered) - _MAX_LOGGED_DROPPED_HISTORY_EVENTS} more)")
    return ",".join(sample)


def _drop_incoming_task_history(agent: Any, task_request: Task) -> Task:
    """Drop any execution_history entries arriving on an incoming task request.

    Task requests arrive with no trusted runtime history; only the holding
    runtime writes files, guidance, turn-work, wait, and queue-safety entries.
    """

    history = list(task_request.execution_history or [])
    if not history:
        return task_request
    agent._logger.warning(
        "[%s] A task request arrived with execution_history entries; they were dropped at admission. "
        "event=incoming_task_history_entries_dropped task_id=%s count=%d events=%s",
        agent.id,
        task_request.task_id,
        len(history),
        _format_dropped_history_events(history),
    )
    return task_request.model_copy(update={"execution_history": []})


_GATEWAY_CONTEXT_REJECTED_USER_MESSAGE = (
    "This request could not be accepted because its signed gateway context does not match "
    "the request. Please send your message again. If this keeps happening after an update, "
    "make sure the gateway and agent runtime are running the same version."
)
_AGENT_CONTEXT_REJECTED_MESSAGE = (
    "This delegated task could not be accepted because its signed context could not be "
    "verified for this request."
)
_GATEWAY_REPLYABLE_REASONS = frozenset(
    {"context_not_for_message", "unexpected_request_fields"}
)
_ALLOWED_GATEWAY_REQUEST_FIELDS = frozenset(
    {
        "message_class",
        "task_id",
        "parent_task_id",
        "task_type",
        "problem_statement",
        "attachments",
        "replied_message",
        # Dropped at admission by _drop_incoming_task_history before identity checks.
        "execution_history",
    }
)
_DISALLOWED_GATEWAY_REQUEST_FIELDS = tuple(
    name for name in Task.model_fields if name not in _ALLOWED_GATEWAY_REQUEST_FIELDS
)


def _unexpected_gateway_request_fields(task_request: Task) -> tuple[str, ...]:
    """Return non-user-input ``Task`` fields populated on a top-level gateway request."""

    found: list[str] = []
    for name in _DISALLOWED_GATEWAY_REQUEST_FIELDS:
        value = getattr(task_request, name, None)
        if isinstance(value, (list, tuple, dict, set)):
            if value:
                found.append(name)
        elif value is not None:
            found.append(name)
    return tuple(found)


def _reply_route_for_task(agent: Any, msg_header: MessageHeader) -> str | None:
    """Return a non-self reply route for an incoming task, or None."""

    reply_route = getattr(msg_header, "response_routing_key", None) or getattr(
        msg_header, "from_agent_id", None
    )
    if not reply_route or reply_route == getattr(agent, "id", None):
        return None
    return str(reply_route)


def _should_send_gateway_context_error_reply(
    agent: Any,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    reason: str,
    verified_gateway_context: Optional[TaskContextV1],
    expected_task_id: Optional[str],
) -> bool:
    """Whether a refused top-level gateway request should send a plain reply to its requester.

    Only sends when a cryptographically verified gateway context names this
    exact task (or automation id) and failed only on its message binding or
    unexpected fields. Replays on another task id, another conversation,
    unbound contexts, and signature/expiry failures are logged only so an
    attacker cannot trigger unsolicited error replies in a person's chat.
    """

    if task_request.parent_task_id is not None:
        return False
    if verified_gateway_context is None or verified_gateway_context.issuer != ISSUER_GATEWAY:
        return False
    if reason not in _GATEWAY_REPLYABLE_REASONS:
        return False
    target_id = expected_task_id or task_request.task_id
    if not target_id or verified_gateway_context.root_task_id != target_id:
        return False
    if getattr(msg_meta, "requester_type", None) == RequesterType.AGENT_REQUESTER:
        return False
    if not getattr(msg_meta, "is_response_requested", False):
        return False
    return _reply_route_for_task(agent, msg_header) is not None


def _should_send_agent_context_error_reply(
    agent: Any,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
) -> bool:
    """Whether a refused parented task expects an agent-to-agent error reply.

    Sends a rejection claim plus FAILED response back to the sending agent so a
    waiting delegation or ``needs_user_input`` escalation ends cleanly instead
    of hanging. No-reply tasks (``worker_result``, ``manager_review``, memory
    reviews) and person-facing routes receive nothing.
    """

    if task_request.parent_task_id is None:
        return False
    if getattr(msg_meta, "requester_type", None) != RequesterType.AGENT_REQUESTER:
        return False
    if not getattr(msg_meta, "is_response_requested", False):
        return False
    return _reply_route_for_task(agent, msg_header) is not None


def _scheduler_signature_verified_ignoring_expiry(
    agent: Any, msg_meta: MessageMeta
) -> tuple[bool, str | None]:
    """Whether ``msg_meta`` carries a scheduler context or permit signed by a trusted key.

    Returns ``(verified, schedule_id)``. Used on verification failures so a
    live-check refusal (disabled schedule, inactive owner, expired run) can
    still supersede the run's occurrence, while a forged or unknown signature
    never alters stored state.
    """

    gateway_context = getattr(msg_meta, "gateway_context", None)
    if gateway_context is None:
        return False, None
    team_id = str(getattr(agent, "team_id", "") or "")
    schedule_run = getattr(gateway_context, "schedule_run", None)
    signed = getattr(gateway_context, "task_context", None)
    if schedule_run is not None and signed is not None:
        return False, None
    if schedule_run is not None:
        try:
            permit = context_verifier().verify_permit(
                schedule_run.permit, team_id=team_id, check_expiry=False
            )
            return True, permit.schedule_id
        except (IdentityRejected, ValueError):
            return False, None
    if signed is not None:
        try:
            ctx = context_verifier().verify(
                signed, team_id=team_id or None, check_expiry=False
            )
            return (ctx.issuer == ISSUER_SCHEDULER), (
                ctx.schedule_id if ctx.issuer == ISSUER_SCHEDULER else None
            )
        except (IdentityRejected, ValueError):
            return False, None
    return False, None


async def _supersede_rejected_scheduled_run(
    agent: Any,
    task_id: str,
    reason: str,
    *,
    msg_meta: MessageMeta,
    schedule_id: str | None = None,
) -> None:
    """Close the open worker_records occurrence for a refused scheduled run.

    On a redispatched worker run (``msg_meta.redispatch_notice``), custody has
    not yet transferred to this worker at admission time, so the fence matches
    ``notice.prior_worker_agent_id`` (the same fence ``reassign_run`` uses)
    plus this worker's ``named_agent_type`` and the verified ``schedule_id``.
    """

    records = getattr(getattr(agent, "_schedule_store", None), "worker_records", None)
    if records is None:
        return
    notice = getattr(msg_meta, "redispatch_notice", None)
    prior_worker = getattr(notice, "prior_worker_agent_id", None)
    if prior_worker and not getattr(agent, "is_team_lead", False):
        expected_agent_id = prior_worker
        expected_named_agent_type = getattr(agent, "named_agent_type", None)
    else:
        expected_agent_id = agent.id
        expected_named_agent_type = None
    try:
        await agent.task_manager.operations_runtime.run(
            partial(
                records.supersede_run,
                task_id,
                agent.team_id,
                expected_agent_id=expected_agent_id,
                expected_schedule_id=schedule_id,
                expected_named_agent_type=expected_named_agent_type,
            ),
            reason=f"admission_context_rejected:{reason}",
        )
    except Exception as exc:  # noqa: BLE001 - best-effort cleanup after refusal
        agent._logger.warning(
            "[%s] Could not supersede rejected scheduled run %s: %s",
            agent.id,
            task_id,
            exc,
        )


def _raw_context_origin(msg_meta: MessageMeta) -> tuple[bool, bool, str | None, str | None, str | None, str | None, bool]:
    """Read unverified issuer/binding fields purely for structured refusal logging and reply routing."""

    gateway_context = getattr(msg_meta, "gateway_context", None)
    schedule_run = getattr(gateway_context, "schedule_run", None)
    signed = getattr(gateway_context, "task_context", None)
    ctx = getattr(signed, "context", None)
    if schedule_run is not None:
        permit = getattr(getattr(schedule_run, "permit", None), "permit", None)
        return (
            False,
            True,
            ISSUER_SCHEDULER,
            None,
            getattr(schedule_run, "conversation_id", None),
            getattr(permit, "schedule_id", None),
            True,
        )
    issuer = getattr(ctx, "issuer", None)
    return (
        issuer == ISSUER_GATEWAY,
        issuer == ISSUER_SCHEDULER,
        issuer,
        getattr(ctx, "root_task_id", None),
        getattr(ctx, "conversation_id", None),
        getattr(ctx, "schedule_id", None),
        False,
    )


async def _reject_task_request_context(
    agent: Any,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    reason: str,
    can_supersede_scheduled_run: bool,
    verified_scheduler_schedule_id: str | None = None,
    verified_gateway_context: Optional[TaskContextV1] = None,
    expected_task_id: Optional[str] = None,
    issuer: str | None = None,
    context_root_task_id: str | None = None,
    context_conversation_id: str | None = None,
    schedule_id: str | None = None,
    from_permit: bool = False,
    unexpected_fields: tuple[str, ...] = (),
    error: str | None = None,
) -> None:
    """Log an admission context refusal and route any appropriate cleanup or requester reply."""

    agent._logger.warning(
        "[%s] Refused task request %s because its signed context did not match admission rules. "
        "event=task_request_context_rejected task_id=%s parent_task_id=%s conversation_id=%s "
        "sender=%s reason=%s issuer=%s context_root_task_id=%s context_conversation_id=%s "
        "schedule_id=%s from_permit=%s unexpected_fields=%s error=%s",
        agent.id,
        task_request.task_id,
        task_request.task_id,
        task_request.parent_task_id or "-",
        getattr(msg_meta, "conversation_id", None) or "-",
        getattr(msg_header, "from_agent_id", None) or "-",
        reason,
        issuer or "-",
        context_root_task_id or "-",
        context_conversation_id or "-",
        schedule_id or "-",
        from_permit,
        ",".join(unexpected_fields) if unexpected_fields else "-",
        error or "-",
    )
    if can_supersede_scheduled_run and task_request.parent_task_id is None:
        await _supersede_rejected_scheduled_run(
            agent,
            task_request.task_id,
            reason,
            msg_meta=msg_meta,
            schedule_id=verified_scheduler_schedule_id,
        )
    if _should_send_agent_context_error_reply(agent, task_request, msg_header, msg_meta):
        await agent._send_task_error_response(
            task_request,
            msg_header,
            msg_meta,
            _AGENT_CONTEXT_REJECTED_MESSAGE,
        )
        return
    if _should_send_gateway_context_error_reply(
        agent,
        task_request,
        msg_header,
        msg_meta,
        reason=reason,
        verified_gateway_context=verified_gateway_context,
        expected_task_id=expected_task_id,
    ):
        await agent._send_task_error_response(
            task_request,
            msg_header,
            msg_meta,
            _GATEWAY_CONTEXT_REJECTED_USER_MESSAGE,
        )


async def _check_top_level_identity(
    agent: Any,
    task_request: Task,
    msg_meta: MessageMeta,
    resolved: ResolvedMetaIdentity,
    *,
    expected_request_binding: Optional[tuple[str, str]],
    allow_in_process_scheduler_task: bool = False,
) -> tuple[bool, str | None, tuple[str, ...], bool]:
    """Validate a verified identity for a top-level task.

    Returns ``(allowed, refusal_reason, unexpected_fields, needs_system_escalation_resign)``.
    """

    context = resolved.context
    conversation_id = getattr(msg_meta, "conversation_id", None)
    if context.issuer == ISSUER_GATEWAY:
        if expected_request_binding is not None:
            expected_task_id, expected_context_id = expected_request_binding
        else:
            expected_task_id = task_request.task_id
            expected_context_id = request_context_id(task_request)
        decision = task_request_access(
            sender=context,
            task_id=expected_task_id,
            conversation_id=conversation_id,
            message_context_id=expected_context_id,
        )
        if not decision.allowed:
            return False, decision.reason, (), False
        unexpected = _unexpected_gateway_request_fields(task_request)
        if unexpected:
            return False, "unexpected_request_fields", unexpected, False
        return True, None, (), False
    if context.issuer == ISSUER_SCHEDULER:
        if (
            getattr(agent, "is_team_lead", False)
            and context.person_id is None
            and getattr(msg_meta, "manager_escalation", None) is not None
        ):
            # Legitimate system-work escalations (needs_user_input, worker_result,
            # interruption reviews) are always parented to their maintenance run.
            return False, "system_escalation_requires_parent", (), False
        decision = scheduler_request_access(
            sender=context,
            task_id=task_request.task_id,
            conversation_id=conversation_id,
            from_permit=resolved.from_permit,
        )
        if not decision.allowed:
            return False, decision.reason, (), False
        if allow_in_process_scheduler_task:
            return True, None, (), False
        owned, owned_reason = await matches_own_top_level_scheduled_run(
            agent,
            task_request.task_id,
            context,
            from_permit=resolved.from_permit,
            redispatch_notice=getattr(msg_meta, "redispatch_notice", None),
        )
        if not owned:
            return False, owned_reason, (), False
        return True, None, (), False
    return False, "unknown_issuer", (), False


async def _check_team_lead_parented_identity(
    agent: Any,
    task_request: Task,
    msg_meta: MessageMeta,
    resolved: ResolvedMetaIdentity,
    *,
    verified_parent_context: Optional[TaskContextV1],
) -> tuple[bool, str | None, bool]:
    """Validate a verified identity for a parented task arriving on TeamLead.

    Returns ``(allowed, refusal_reason, needs_system_escalation_resign)``.
    """

    context = resolved.context
    parent_task_id = task_request.parent_task_id
    assert parent_task_id is not None

    is_system_escalation = (
        context.issuer == ISSUER_SCHEDULER
        and context.person_id is None
        and getattr(msg_meta, "manager_escalation", None) is not None
    )

    if verified_parent_context is not None:
        if not parent_context_matches(context, verified_parent_context):
            return False, "parent_context_mismatch", False
        if is_system_escalation:
            validated = await asyncio.to_thread(
                validate_system_escalation_source,
                agent,
                context,
                from_permit=resolved.from_permit,
                task_id=task_request.task_id,
                parent_task_id=parent_task_id,
            )
            if isinstance(validated, str):
                return False, validated, False
            return True, None, True
        return True, None, False

    if is_system_escalation:
        validated = await asyncio.to_thread(
            validate_system_escalation_source,
            agent,
            context,
            from_permit=resolved.from_permit,
            task_id=task_request.task_id,
            parent_task_id=parent_task_id,
        )
        if isinstance(validated, str):
            return False, validated, False
        found_parent, parent_ctx = await lookup_team_lead_parent_context(agent, parent_task_id)
        if found_parent and parent_ctx is not None and parent_context_matches(context, parent_ctx):
            return True, None, True
        if await matches_worker_scheduled_parent(
            agent, parent_task_id, context, from_permit=False, allow_heartbeat=False
        ):
            return True, None, True
        return False, ("parent_context_mismatch" if found_parent else "unknown_parent_task"), False

    found_parent, parent_ctx = await lookup_team_lead_parent_context(agent, parent_task_id)
    if found_parent and parent_ctx is not None and parent_context_matches(context, parent_ctx):
        return True, None, False

    if context.issuer == ISSUER_SCHEDULER:
        if await matches_worker_scheduled_parent(
            agent, parent_task_id, context, from_permit=resolved.from_permit
        ):
            return True, None, False
        return False, ("parent_context_mismatch" if found_parent else "unknown_parent_task"), False

    if found_parent:
        return False, "parent_context_mismatch", False

    if context.issuer == ISSUER_GATEWAY:
        return False, "unknown_parent_task", False

    return False, "unknown_issuer", False


async def _admit_task_identity(
    agent: Any,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    expected_request_binding: Optional[tuple[str, str]],
    verified_parent_context: Optional[TaskContextV1],
    allow_in_process_scheduler_task: bool = False,
) -> Optional[tuple[MessageMeta, Optional[str]]]:
    """Verify and bind a task's identity at admission before any turn or task record is created.

    Returns ``(admitted_meta, owner_person_id)`` when admitted, or ``None`` when
    refused (logged as ``event=task_request_context_rejected`` and never
    downgraded to ownerless work). Storage and ``RuntimeError`` infrastructure
    failures are not caught here so NATS redelivery retries them.
    """

    if not meta_has_signed_identity(msg_meta):
        report_verified_person_claim(
            agent,
            msg_meta,
            verified_person_id=None,
            unverified_reason="A task has neither a signed task context nor a schedule run identity.",
        )
        return msg_meta, None

    try:
        resolved = await asyncio.to_thread(resolve_meta_identity_strict, agent, msg_meta)
    except (IdentityRejected, ValueError) as exc:
        (
            _is_gateway_origin,
            is_scheduler_origin,
            raw_issuer,
            raw_root_task_id,
            raw_conversation_id,
            raw_schedule_id,
            raw_from_permit,
        ) = _raw_context_origin(msg_meta)
        can_supersede = False
        verified_sched_id: str | None = None
        if is_scheduler_origin and task_request.parent_task_id is None:
            can_supersede, verified_sched_id = await asyncio.to_thread(
                _scheduler_signature_verified_ignoring_expiry, agent, msg_meta
            )
        await _reject_task_request_context(
            agent,
            task_request,
            msg_header,
            msg_meta,
            reason="context_verification_failed",
            can_supersede_scheduled_run=can_supersede,
            verified_scheduler_schedule_id=verified_sched_id,
            issuer=raw_issuer,
            context_root_task_id=raw_root_task_id,
            context_conversation_id=raw_conversation_id,
            schedule_id=raw_schedule_id,
            from_permit=raw_from_permit,
            error=str(exc),
        )
        return None
    assert resolved is not None
    context = resolved.context

    unexpected_fields: tuple[str, ...] = ()
    needs_system_resign = False
    if task_request.parent_task_id is None:
        allowed, refusal_reason, unexpected_fields, needs_system_resign = (
            await _check_top_level_identity(
                agent,
                task_request,
                msg_meta,
                resolved,
                expected_request_binding=expected_request_binding,
                allow_in_process_scheduler_task=allow_in_process_scheduler_task,
            )
        )
    elif getattr(agent, "is_team_lead", False):
        allowed, refusal_reason, needs_system_resign = (
            await _check_team_lead_parented_identity(
                agent,
                task_request,
                msg_meta,
                resolved,
                verified_parent_context=verified_parent_context,
            )
        )
    else:
        # Worker-side parent lineage checks are outside this boundary; strict
        # signature/expiry/team/permit verification above still applies.
        allowed, refusal_reason = True, None

    if not allowed:
        await _reject_task_request_context(
            agent,
            task_request,
            msg_header,
            msg_meta,
            reason=refusal_reason or "context_rejected",
            can_supersede_scheduled_run=(
                context.issuer == ISSUER_SCHEDULER or resolved.from_permit
            ),
            verified_scheduler_schedule_id=(
                context.schedule_id
                if context.issuer == ISSUER_SCHEDULER or resolved.from_permit
                else None
            ),
            verified_gateway_context=(
                context if context.issuer == ISSUER_GATEWAY else None
            ),
            expected_task_id=(
                expected_request_binding[0] if expected_request_binding is not None else None
            ),
            issuer=context.issuer,
            context_root_task_id=context.root_task_id,
            context_conversation_id=context.conversation_id,
            schedule_id=context.schedule_id,
            from_permit=resolved.from_permit,
            unexpected_fields=unexpected_fields,
        )
        return None

    admitted_meta = msg_meta
    admitted_context = context
    if needs_system_resign:
        admitted_meta = await asyncio.to_thread(
            sign_system_escalation,
            agent,
            msg_meta,
            task_id=task_request.task_id,
            parent_task_id=task_request.parent_task_id,
            verified_identity=resolved,
        )
        if admitted_meta is not msg_meta:
            resigned = await asyncio.to_thread(resolve_meta_identity_strict, agent, admitted_meta)
            if resigned is not None:
                admitted_context = resigned.context
    report_verified_person_claim(
        agent,
        admitted_meta,
        verified_person_id=admitted_context.person_id,
        context_id=admitted_context.context_id,
    )
    return admitted_meta, admitted_context.person_id


async def _handle_task_request(
    self,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    *,
    message_handled_at: Optional[str] = None,
    source_queue_name: Optional[str] = None,
    expected_request_binding: Optional[tuple[str, str]] = None,
    verified_parent_context: Optional[TaskContextV1] = None,
    allow_in_process_scheduler_task: bool = False,
) -> None:
    """
    Handles a new incoming task request using the TaskManager.

    Args:
        task_request (Task): The incoming Task object representing the request.
        msg_header (MessageHeader): The header of the incoming message.
        msg_meta (MessageMeta): The metadata of the incoming message.
    """
    self._logger.info(
        f"Received task request {task_request.task_id} from {msg_header.from_agent_id}"
    )

    if not isinstance(task_request, Task):
        self._logger.error(
            f"Invalid task request content type: {type(task_request)}. Discarding."
        )
        return
    task_request = _drop_incoming_task_history(self, task_request)

    if (
        await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_info, task_request.task_id
        )
        is not None
    ):
        self._logger.warning(
            "[%s] event=duplicate_delivery_ignored task_id=%s message_id=%s queue=%s",
            self.id,
            task_request.task_id,
            getattr(msg_header, "message_id", None),
            source_queue_name,
        )
        return
    custody = await _custody_for_new_task(self, task_request, msg_header, msg_meta, source_queue_name)
    if custody is None:
        return

    if await self.task_manager.operations_runtime.run(self.task_manager.is_buffer_full):
        await report_failed_admission(self, task_request, msg_header, msg_meta)
        return

    admitted_identity = await _admit_task_identity(
        self,
        task_request,
        msg_header,
        msg_meta,
        expected_request_binding=expected_request_binding,
        verified_parent_context=verified_parent_context,
        allow_in_process_scheduler_task=allow_in_process_scheduler_task,
    )
    if admitted_identity is None:
        return
    msg_meta, owner_person_id = admitted_identity
    normalized_meta = self._ensure_request_timezone(
        msg_meta,
        top_level_request=task_request.parent_task_id is None,
    )
    if task_request.parent_task_id is None:
        admitted_request = await _admit_request_turn(
            self, task_request, msg_header, msg_meta, normalized_meta, owner_person_id
        )
        if admitted_request is None:
            return
        task_request, normalized_meta = admitted_request

    async def admit(takeover_from: Optional[str]) -> bool:
        return await self.task_manager.operations_runtime.run(
            self.task_manager.add_task,
            task_request,
            msg_header,
            normalized_meta,
            owner_person_id=owner_person_id,
            handled_at=message_handled_at,
            handled_queue_name=source_queue_name,
            custody_takeover_from=takeover_from,
        )

    admitted = await _admit_with_custody(
        self, custody, admit, task_request.task_id, msg_header, source_queue_name
    )
    if admitted is None:
        return
    if not admitted:
        await report_failed_admission(
            self, task_request, msg_header, normalized_meta, conversation_admitted=True,
        )
        return
    if not await apply_redispatch_notice(self, task_request.task_id, normalized_meta):
        return
    # Delegated work: tell the requester this worker holds the task, so it
    # checks this worker and counts a move if the task changes workers.
    await send_task_claim(
        self,
        task_id=task_request.task_id,
        parent_task_id=task_request.parent_task_id,
        header=msg_header,
        meta=normalized_meta,
    )
    if task_request.parent_task_id is None and getattr(
        normalized_meta, "conversation_id", None
    ):
        record_task_conversation_history(
            task_manager=self.task_manager,
            task_id=task_request.task_id,
            conversation_id=normalized_meta.conversation_id,
            followup_to_task_id=getattr(normalized_meta, "followup_to_task_id", None),
        )

    await check_queue_pressure(self)
    schedule_pending_work(self)


async def _admit_request_turn(
    self: Any,
    task_request: Task,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
    normalized_meta: MessageMeta,
    owner_person_id: Optional[str],
) -> Optional[tuple[Task, MessageMeta]]:
    """A top-level request with the files admission keeps, and its meta once its turn is recorded.

    The files go through the one admission rule
    (``conversation_attachments.admit_request_files``) in a thread, because
    it verifies the signed context and reads the upload folders' settings.
    The task then holds only the kept files, plus the record of how many
    were dropped, which ``add_task`` saves with it; the turn records exactly
    those files and whether all of the request's files were kept
    (``ensure_task_conversation_context``). None when the request names
    someone else's conversation: it is refused here with an error response.
    """

    request_files = await asyncio.to_thread(
        admit_request_files,
        task_request,
        normalized_meta,
        team_id=str(self.team_id or ""),
        person_id=owner_person_id,
        folders=partial(UploadFolders.for_agent, self),
    )
    try:
        meta = ensure_task_conversation_context(
            conversation_store=self._conversation_store,
            team_id=self.team_id,
            owner_agent_id=self.id,
            owner_agent_name=self.name,
            task_request=request_files.task,
            msg_header=msg_header,
            msg_meta=normalized_meta,
            owner_person_id=owner_person_id,
            owner_named_agent_type=self.named_agent_type,
            request_files=request_files,
        )
    except ValueError as exc:
        self._logger.warning(f"[{self.id}] Rejecting task {task_request.task_id}: {exc}")
        await self._send_task_error_response(task_request, msg_header, msg_meta, str(exc))
        return None
    return request_files.task, meta


async def _handle_delivery_receipt(
    self,
    *,
    receipt: DeliveryReceipt,
    msg_header: MessageHeader,
    msg_meta: MessageMeta,
) -> None:
    await handle_delivery_receipt(
        self,
        receipt=receipt,
        msg_header=msg_header,
        msg_meta=msg_meta,
    )


@staticmethod
async def _check_and_process_next_task(self, lane: str = MAIN_LANE) -> bool:
    """Start the next queued task of ``lane`` and run its turn; the caller holds that lane.

    The main lane takes ordinary work while its slot is free; a parallel
    request's lane takes only that request's tasks (custom_agents.execution_lanes).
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
    with task_work(next_task_id):
        self._logger.info(f"Starting processing for task {next_task_id}")
        now_ts = datetime.now(timezone.utc).isoformat()
        if not await self.task_manager.operations_runtime.run(
            self.task_manager.update_main_task_state,
            next_task_id,
            ProgressState.IN_PROGRESS,
            now_ts,
        ):
            return False

        try:
            await self._announce_execution_state()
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
            await _apply_task_processing_result(self, next_task_id, task_info, task_result)
        except asyncio.CancelledError:
            # Runtime shutdown cancels this owner; a user stop cancels its child turn.
            if (owner := asyncio.current_task()) is not None and owner.cancelling():
                raise
            await handle_interrupted_turn(
                self, task_id=next_task_id, task_info=task_info
            )
        except TurnActionRecoveryScheduled as e:
            self._logger.warning(
                "[%s] Paused task %s for runtime action outbox recovery: %s",
                self.id,
                next_task_id,
                e,
            )
        except ProviderFailoverRequeued as e:
            self._logger.warning(
                "[%s] Requeued task %s after model-provider failover: %s",
                self.id,
                next_task_id,
                e,
            )
        except Exception as e:
            await fail_task_after_turn_error(self, next_task_id, task_info, e)
        finally:
            await self._refresh_self_agent_state()

    return True


async def _apply_task_processing_result(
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
                self.task_manager.is_final_review_pending, task_id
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
                    conversation_store=self._conversation_store,
                    conversation_compactor=self._conversation_compactor,
                    conversation_artifact_offloader=self._conversation_artifact_offloader,
                    strands_messages=task_strands_messages(task_info.task.task_id),
                    task_manager=self.task_manager,
                    task_info=task_info,
                    task_status=ProgressState.COMPLETED.value,
                    logger=self._logger,
                    agent_id=self.id,
                    team_id=self.team_id,
                    named_agent_type=self.named_agent_type,
                    summary_generator=self._conversation_summary_generator,
                )
                await self._notify_context_after_turn(
                    task_info=task_info,
                    task_status=ProgressState.COMPLETED.value,
                )
                await self._complete_task_and_schedule_aar_review(task_id, now_ts)
        elif task_result.task_type == MessageMetaType.REQUEST:
            if task_result.task_id == task_id:
                await _keep_held_answer_state(self, task_id)
                return
            self._logger.info(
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
        self._logger.info(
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
        self._logger.info(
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
        self._logger.info(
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

    if isinstance(task_result, DurableWaitPaused):
        self._logger.info(
            "Task %s paused on durable wait (%s: %s).",
            task_id,
            task_result.kind,
            task_result.wait_id,
        )
        # durable_wait_runtime.pause_for_durable_wait persisted WAITING before
        # post-WAITING hooks ran; a fast resolution may already have resumed it.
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
        self._logger.warning(
            "The turn's output was held back, but its hold saved no state for the task. "
            "event=held_output_state_not_saved task_id=%s state=%s",
            task_id,
            state.value,
        )
        return
    self._logger.info(
        "The turn's output was held back; the task keeps the state its hold saved. "
        "event=turn_output_held task_id=%s state=%s",
        task_id,
        state.value if state is not None else "missing",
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
        self._logger.error(
            f"[{self.id}] Received subtask response {subtask_id} without a parent_task_id. Discarding."
        )
        return

    if not from_runtime_mailbox:
        root_task_id = task_response_root_task_id(
            self.task_manager.resolve_root_task_id, sub_task_response
        )
        if await self.task_manager.operations_runtime.run(
            self._runtime_coordinator().defer_envelope_if_blocked,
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
            self._logger.error(
                f"[{self.id}] Parent task {parent_task_id} for subtask {subtask_id} not found. Ignoring."
            )
        return

    subtask_info: TaskInfo = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, subtask_id
    )
    if not subtask_info:
        self._logger.error(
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
        self._logger.warning(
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
    await keep_escalation_result_files(self, subtask_info, sub_task_response)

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
        self._logger.info(
            f"[{self.id}] Subtask {subtask_id} omitted task_state; "
            f"inferring {next_state.value} at {next_state_timestamp}."
        )

    # Update subtask payload first; terminal state changes are compare-and-set
    # so a late timeout cannot overwrite a completed worker response.
    subtask_info = await self.task_manager.operations_runtime.run(
        self.task_manager.update_task_result,
        subtask_info.task.task_id,
        TaskResultUpdate(
            answer=sub_task_response.answer,
            errors=sub_task_response.errors,
            failure=sub_task_response.failure,
        ),
    )
    if subtask_info is None:
        return
    if sub_task_response.execution_history:
        subtask_info = await self.task_manager.operations_runtime.run(
            self.task_manager.update_task_result,
            subtask_info.task.task_id,
            TaskResultUpdate(
                execution_history=self._task_response_history_transport_copy(
                    sub_task_response
                )
            ),
        )
        if subtask_info is None:
            return
    if sub_task_response.task_plan:
        await self.task_manager.operations_runtime.run(
            self.task_manager.set_task_plan,
            subtask_id,
            sub_task_response.task_plan,
            agent_name=msg_meta.from_agent_name,
            agent_id=msg_header.from_agent_id,
            rationale="Updated from delegated subtask response.",
        )
    if await self.task_manager.operations_runtime.run(
        self.task_manager.is_terminal_state, next_state
    ):
        transitioned = await self.task_manager.operations_runtime.run(
            self.task_manager.try_transition_task_state,
            subtask_id,
            allowed_from={
                ProgressState.ACCEPTED,
                ProgressState.IN_PROGRESS,
                ProgressState.WAITING,
                ProgressState.PAUSED,
                ProgressState.PARTIAL,
                ProgressState.RETRYING,
                ProgressState.UNDEFINED,
            },
            to_state=next_state,
            timestamp=next_state_timestamp,
            reason="Delegated subtask response arrived.",
            event_id=self._runtime_coordinator().replay_event_id,
            source="coordinator",
        )
        if not transitioned:
            return
    else:
        await self.task_manager.operations_runtime.run(
            self.task_manager.update_main_task_state,
            subtask_id,
            next_state,
            next_state_timestamp,
        )
    await self.task_manager.operations_runtime.run(
        self.task_manager.bubble_subtask_result,
        parent_task_id,
        subtask_info.task.task_id,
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
                base_tool_call_limit=self._resolved_max_tool_calls_per_task(),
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
                self.task_manager.try_transition_task_state,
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
            await self._resume_parent_task_if_ready(parent_task_id)
        return
    if getattr(sub_task_response, "failure", None) is not None:
        from custom_agents.delegation_wake import wake_for_failed_delegation

        # A typed failure (provider limits, lost workers) needs a decision now,
        # even while other delegated tasks still run.
        if await wake_for_failed_delegation(
            self, parent_task_id=parent_task_id, subtask_info=subtask_info
        ):
            return
    await self._resume_parent_task_if_ready(parent_task_id)

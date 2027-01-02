"""LLM turn processing and context assembly helpers for UniversalAgent."""

from __future__ import annotations

from custom_agents.turn_failure_runtime import UnroutableTaskInterruptError
from ua_kernel.task_wait_limit import TaskWaitLimitReached
from ua_kernel.turn_errors import OUTPUT_LIMIT_STOP_REASON, ModelReplyUnfinished, TurnActionRefused
from ua_kernel.turn_errors import TurnActionRecoveryScheduled

import asyncio
import contextvars
import hashlib
import mimetypes
import sys
import time
from dataclasses import dataclass, field, replace
from functools import partial
import logging
from uuid import uuid4
from strands import Agent
from custom_agents.context_engine import ContextEngine
from custom_agents.model_turn import TurnDecisionOutcome
from custom_agents._task_runtime_ports import TaskOperationRuntimeHandle
from custom_agents.sdk.strands.turn_tool_stop import (
    TURN_CANCELLED_REASON,
    invoke_with_tool_stop,
    refuse_unfinished_reply,
    stop_tool_calls,
)
from custom_agents.sdk.strands.paused_tool_calls import call_paused
from custom_agents.strands_parts import mark_paused
from storage.task_runtime_state import TurnStartNotes
from custom_agents.sdk.strands.turn_ports import (
    TurnRuntimeSettings,
    TurnRuntimeEffects,
    TurnTaskOperations,
)
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from strands.types.content import ContentBlock
from strands.types.media import ImageFormat

from pydantic import BaseModel, ValidationError
from strands.agent.agent_result import AgentResult
from strands.handlers.callback_handler import CompositeCallbackHandler

from access_catalog.tool_use_unwrap import NameResolver, StreamingToolUseUnwrapper
from custom_agents.context_engine import (
    AssembledContext,
    ContextAssemblyRequest,
    ContextBudgetExceededError,
    ContextCompactionReason,
    ContextSection,
)
from custom_agents.context_engine.config import merge_context_engine_config
from custom_agents.context_recovery import (
    ProviderContextRetryDecision,
    decide_provider_context_retry,
    max_total_recovery_attempts,
)
from custom_agents import model_failover_runtime
from custom_agents.litellm_compatibility import (
    api_base_hostname,
    uses_litellm_compatible_schema,
)
from custom_agents.context_cache_diagnostics import (
    PROMPT_CACHE_TURN_CONTEXT_KEY,
    compute_cache_cost_telemetry,
    count_offloaded_tool_events,
    is_prompt_cache_middleware_registered,
    summarize_prompt_cache_checks,
    update_context_manifest_offloaded,
)
from custom_agents.prompt_caching import (
    PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY,
    is_upkeep_agent_type,
)
from ua_kernel.ports.conversation import UploadFolderProtocol
from ua_kernel.ports.observation import (
    CONTEXT_DEBUG_DUMP_INVOCATION_KEY,
    ContextDebugDumpPluginProtocol,
)
from ua_kernel.provider_errors import (
    ModelStreamTimeoutError,
    ProviderConnectivityError,
    ProviderTimeoutError,
    classify_provider_error,
)
from custom_agents.reasoning_summary_recovery import (
    ReasoningSummaryRepair,
    disable_unsupported_reasoning_summary,
    is_unsupported_reasoning_summary_error,
)
from custom_agents.runtime_guardrails import RuntimeGuardrailsPlugin
from custom_agents.structured_llm_messages import (
    COMPATIBLE_MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
    COMPATIBLE_WORKER_TURN_DECISION_FORCE_PROMPT,
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
    MODEL_WORKER_TURN_DECISION_FORCE_PROMPT,
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
)
from custom_agents._ports import (
    CONVERSATION_ATTACHMENTS_PORT,
    CONVERSATION_FINALIZE_PORT,
    RUNTIME_TRACING_PORT,
    TURN_CALLBACK_FACTORY_PORT,
    TURN_CONTEXT_PORT,
)
from ua_kernel.ports.tool_stop import ToolStopHandle
from access_catalog.tool_call_limits import (
    ToolCallLimitExceeded,
    ToolCallLimitCallbackHandler,
    compact_debug_preview as _compact_debug_preview,
)
from custom_messages.contracts.notification_v1 import (
    MODEL_PROVIDER_FAILOVER_NOTIFICATION_REASON,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import (
    CommsMessage,
    ContentType,
    MessageEnvelope,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.enums import ObjectiveWorkSessionStatus
from custom_messages.enums import (
    MessageMetaType,
    RecoverablePauseTrigger,
    RuntimeBudgetPolicyMode,
    RequesterType,
    TaskHistoryImportance,
    TaskHistoryType,
)
from reply_routing_trace import is_reply_routing_trace_enabled
from custom_agents.turn_work_notes import (
    ENDED_BY_ANSWER_HELD,
    ENDED_BY_FAILOVER_REQUEUE,
    ENDED_BY_LATE_GUIDANCE,
    ENDED_BY_OPEN,
    ENDED_BY_TOOL_LIMIT,
    ENDED_BY_WAIT,
    decision_starts_wait,
    leaves_task_open,
    note_details,
    render_restart_work_summary,
    sent_items,
    tool_calls_from_messages,
)

# Defensive hard upper bound on inline Strands reinvocations in one turn so no
# recovery or guidance path can ever spin indefinitely.
MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN = 20


async def _apply_objective_work_invocation_limits(
    *,
    coordinator: Any,
    runtime: TaskOperationRuntimeHandle,
    session: Any,
    invoke_kwargs: dict[str, Any],
    runtime_instruction_parts: list[str],
    explicit_tool_call_limit: Optional[int],
) -> Optional[int]:
    runtime_instruction_parts.append(
        await runtime.run(coordinator.prompt_context, session)
    )
    invoke_kwargs["limits"] = await runtime.run(coordinator.invocation_limits, session)
    remaining_tool_calls = int(
        await runtime.run(coordinator.remaining_work_tool_calls, session)
    )
    if explicit_tool_call_limit is None:
        return remaining_tool_calls
    return min(explicit_tool_call_limit, remaining_tool_calls)


def _objective_work_invocation_usage(result: Any) -> tuple[dict[str, Any], list[Any]]:
    from custom_agents.telemetry_capture import latest_invocation_usage_and_cycles

    return latest_invocation_usage_and_cycles(result)


class _FirstTokenTracker:
    """Measure time-to-first-streamed-chunk for one Strands model invocation (C88)."""

    def __init__(self) -> None:
        self._started_at: Optional[float] = None
        self.first_token_ms: Optional[int] = None

    def reset(self, started_at: float) -> None:
        self._started_at = started_at
        self.first_token_ms = None

    def __call__(self, **kwargs: Any) -> None:
        if self.first_token_ms is not None or self._started_at is None:
            return
        if (
            kwargs.get("data")
            or kwargs.get("reasoningText")
            or kwargs.get("reasoning_text")
            or kwargs.get("current_tool_use")
        ):
            self.first_token_ms = max(
                0, int(round((time.monotonic() - self._started_at) * 1000.0))
            )


def _missing_skills_reason(missing_skills: list[str]) -> str:
    return "Required work-session skills were not activated: " + ", ".join(missing_skills)


async def _saved_work_checkpoint(
    *, coordinator: Any, runtime: TaskOperationRuntimeHandle, session: Any
) -> Any:
    """The checkpoint the work session already points to, if it has one."""

    if not session.checkpoint_id:
        return None
    checkpoints = await runtime.run(
        coordinator.objective_work_repository.list_checkpoints,
        session.objective_id,
        owner_agent_id=session.owner_agent_id,
        limit=1,
    )
    return next(
        (item for item in checkpoints if item.checkpoint_id == session.checkpoint_id),
        None,
    )


def _objective_work_yield_response(
    *, msg_content: ContentType, active_task_id: Optional[str], checkpoint: Any, reason: str
) -> Task:
    """The task's response when its work session stops at a boundary (a fresh or a resumed turn)."""

    return Task(
        task_id=msg_content.task_id
        if isinstance(msg_content, Task)
        else active_task_id,
        parent_task_id=msg_content.parent_task_id
        if isinstance(msg_content, Task)
        else None,
        task_type=MessageMetaType.RESPONSE,
        problem_statement=msg_content.problem_statement
        if isinstance(msg_content, Task)
        else None,
        answer=(
            "The bounded Objective work session yielded safely. "
            f"Checkpoint {checkpoint.checkpoint_id} preserves the continuation state."
        ),
        errors=["objective_work_session_yield", reason],
    )


async def _finalize_objective_work_invocation(
    *,
    model: Agent,
    logger: logging.Logger,
    coordinator: Any,
    runtime: TaskOperationRuntimeHandle,
    session: Any,
    result: Any,
    invocation_started: float,
    invoke_kwargs: dict[str, Any],
    tool_call_limit_handler: Optional[ToolCallLimitCallbackHandler],
    msg_content: ContentType,
    active_task_id: Optional[str],
    tool_stop: ToolStopHandle,
    resolve_tool_name: Optional[NameResolver] = None,
) -> Optional[Task]:
    """Account one bounded invocation and produce a durable-yield response if needed.

    A call that paused is accounted but never yields: its turn keeps the pause.
    """
    usage, cycles = _objective_work_invocation_usage(result)
    session = await runtime.run(
        coordinator.account_invocation,
        session,
        elapsed_seconds=time.monotonic() - invocation_started,
        turns=len(cycles),
        input_tokens=int(usage.get("inputTokens", 0) or 0),
        output_tokens=int(usage.get("outputTokens", 0) or 0),
        total_tokens=int(usage.get("totalTokens", 0) or 0),
        cache_read_input_tokens=int(usage.get("cacheReadInputTokens", 0) or 0),
        cache_write_input_tokens=int(usage.get("cacheWriteInputTokens", 0) or 0),
        tool_calls=len(
            tool_call_limit_handler.tool_sequence
            if tool_call_limit_handler is not None
            else []
        ),
        stop_reason=getattr(result, "stop_reason", None),
    )
    missing_skills = await runtime.run(coordinator.missing_required_skills, session)
    limit_reached = str(getattr(result, "stop_reason", "") or "").startswith("limit_")
    session_boundary = session.status in {
        ObjectiveWorkSessionStatus.YIELD_REQUESTED,
        ObjectiveWorkSessionStatus.OVERRUN,
    }
    if not (missing_skills or limit_reached or session_boundary):
        return None
    if missing_skills:
        reason = _missing_skills_reason(missing_skills)
    elif limit_reached:
        reason = (
            f"Strands stopped at the configured {result.stop_reason} safe boundary."
        )
    else:
        reason = (
            session.yield_reason or "The configured work-session boundary was reached."
        )
    if call_paused(result):
        # The call paused for a person (an access decision, a setup step), so
        # the turn's work is not finished and the turn saves its pause next
        # (_complete_turn). The checkpoint-only call below would fail on the
        # paused agent, which takes only interrupt answers, and a yield here
        # would drop the pause. The usage up to the pause is recorded above;
        # the work after the resume is not counted against the session budget:
        # each resumed call gets this turn's per-call limits again, and the
        # tool-call cap is not checked after a resume. The boundary applies
        # after the resume: missing skills stop the resumed turn before its
        # decision is carried out (LLMTurnExecutor.yield_for_missing_work_skills),
        # and the saved session status refuses the next plan step
        # (ObjectiveWorkSessionCoordinator.admits_plan_step).
        logger.info(
            "An Objective work session reached its boundary in a call that paused; the pause is kept and the "
            "boundary applies after the resume. event=objective_work_boundary_after_pause session_id=%s "
            "objective_id=%s status=%s reason=%s",
            session.session_id,
            session.objective_id,
            getattr(session.status, "value", session.status),
            reason,
        )
        return None

    checkpoint = None
    if session.checkpoint_id:
        checkpoint = await _saved_work_checkpoint(
            coordinator=coordinator, runtime=runtime, session=session
        )
    elif not missing_skills:
        checkpoint_started = time.monotonic()
        checkpoint_handler = ToolCallLimitCallbackHandler(
            max_tool_calls=max(1, session.budget.checkpoint_reserve_tool_calls),
            raise_on_exceeded=True,
            resolve_name=resolve_tool_name,
        )

        checkpoint_unwrapper = StreamingToolUseUnwrapper(resolve_name=resolve_tool_name)

        def checkpoint_callback(**callback_kwargs: Any) -> None:
            current_tool_use = callback_kwargs.get("current_tool_use") or {}
            if current_tool_use and current_tool_use.get("name"):
                unwrapped = checkpoint_unwrapper.unwrap(current_tool_use)
                if unwrapped.name is None:
                    if unwrapped.complete:
                        outer_name = str(current_tool_use.get("name") or "")
                        raise RuntimeError(
                            "Checkpoint-only invocation attempted a non-checkpoint tool: "
                            f"{outer_name}"
                        )
                elif unwrapped.name != "record_objective_work_checkpoint":
                    raise RuntimeError(
                        "Checkpoint-only invocation attempted a non-checkpoint tool: "
                        f"{unwrapped.name}"
                    )
            checkpoint_handler(**callback_kwargs)

        checkpoint_kwargs = {
            "limits": await runtime.run(
                coordinator.checkpoint_invocation_limits, session
            ),
            "invocation_state": dict(invoke_kwargs.get("invocation_state") or {}),
        }
        checkpoint_kwargs["invocation_state"].pop(
            RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY,
            None,
        )
        checkpoint_prompt = (
            "CHECKPOINT-ONLY BOUNDED OBJECTIVE PASS\n"
            f"Session {session.session_id} reached this boundary: {reason}\n"
            "Do not begin or continue material work. Use the durable Objective, plan, "
            "task history, evidence, artifacts, and in-flight effects already available. "
            "Call record_objective_work_checkpoint exactly once with the most accurate "
            "OODA continuation state you can establish. Do not call any other tool."
        )
        try:
            checkpoint_result = await invoke_with_tool_stop(
                model,
                checkpoint_prompt,
                tool_stop=tool_stop,
                invoke_kwargs=checkpoint_kwargs,
                callback_handler=checkpoint_callback,
                logger=logger,
            )
            checkpoint_usage, checkpoint_cycles = _objective_work_invocation_usage(
                checkpoint_result
            )
            session = await runtime.run(
                coordinator.account_invocation,
                session,
                elapsed_seconds=time.monotonic() - checkpoint_started,
                turns=len(checkpoint_cycles),
                input_tokens=int(checkpoint_usage.get("inputTokens", 0) or 0),
                output_tokens=int(checkpoint_usage.get("outputTokens", 0) or 0),
                total_tokens=int(checkpoint_usage.get("totalTokens", 0) or 0),
                cache_read_input_tokens=int(
                    checkpoint_usage.get("cacheReadInputTokens", 0) or 0
                ),
                cache_write_input_tokens=int(
                    checkpoint_usage.get("cacheWriteInputTokens", 0) or 0
                ),
                tool_calls=len(checkpoint_handler.tool_sequence),
                stop_reason=getattr(checkpoint_result, "stop_reason", None),
            )
            checkpoint = await _saved_work_checkpoint(
                coordinator=coordinator, runtime=runtime, session=session
            )
        except Exception as exc:
            logger.warning(
                "Checkpoint-only Objective invocation failed; using deterministic degraded checkpoint. "
                "event=objective_work_checkpoint_invocation_failed session_id=%s "
                "objective_id=%s error_type=%s error=%s",
                session.session_id,
                session.objective_id,
                type(exc).__name__,
                exc,
            )
    if checkpoint is None:
        checkpoint = await runtime.run(
            coordinator.degraded_checkpoint, session, reason=reason
        )
    return _objective_work_yield_response(
        msg_content=msg_content, active_task_id=active_task_id, checkpoint=checkpoint, reason=reason
    )



def _remember_context_assembly(assembly: AssembledContext) -> None:
    """Keep the turn's latest prompt assembly in its work record, for ``get_context_status``.

    Per turn, not per executor: several turns may run at once.
    """

    work = TURN_CONTEXT_PORT.require().current_task_work()
    if work is not None:
        work.context_assembly = assembly


def late_guidance_instruction(guidance: str) -> str:
    """What the model reads for guidance that arrived after a call to the agent, before its decision was carried out.

    A fresh turn appends it to its prompt and calls the model again
    (``LLMTurnExecutor._reinvoke_for_late_guidance``); a resumed turn sends it
    as the next prompt of the same conversation
    (``task_steering_runtime._call_until_guidance_read``). Neither reads
    guidance after a call that paused.
    """

    return (
        "Runtime mid-turn requester steering:\n"
        + guidance
        + "\n\nThis steering arrived before the task result was committed. Treat it as authoritative and regenerate the task result accordingly."
    )


def _turn_decision_initial_guidance(tool_name: str) -> str:
    return (
        "Terminal structured-output instruction: use regular tools as needed, but when this task turn is complete, "
        f"call exactly `{tool_name}` with one or more populated actions. Do not emit or draft the terminal answer "
        "as top-level prose. For an ordinary answer, use a task_response action and put the user-visible answer "
        "in actions[].task.answer."
    )


logger = logging.getLogger(__name__)

DIRECT_MODEL_IMAGE_MAX_BYTES = 20 * 1024 * 1024
DIRECT_MODEL_IMAGE_FORMATS: dict[str, ImageFormat] = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/jpg": "jpeg",
    "image/gif": "gif",
    "image/webp": "webp",
}
DIRECT_MODEL_IMAGE_SUFFIX_FORMATS: dict[str, ImageFormat] = {
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".gif": "gif",
    ".webp": "webp",
}


def _attachment_content_type(attachment: Any) -> str:
    return (
        str(getattr(attachment, "content_type", "") or "")
        .split(";", 1)[0]
        .strip()
        .lower()
    )


def _is_image_attachment(attachment: Any) -> bool:
    kind = str(getattr(attachment, "kind", "") or "").lower()
    return kind == "image" or _attachment_content_type(attachment).startswith("image/")


def _attachment_image_format(attachment: Any, path: Path) -> ImageFormat | None:
    content_type = _attachment_content_type(attachment)
    if content_type in DIRECT_MODEL_IMAGE_FORMATS:
        return DIRECT_MODEL_IMAGE_FORMATS[content_type]
    guessed_type = mimetypes.guess_type(str(path))[0]
    guessed_type = str(guessed_type or "").split(";", 1)[0].strip().lower()
    if guessed_type in DIRECT_MODEL_IMAGE_FORMATS:
        return DIRECT_MODEL_IMAGE_FORMATS[guessed_type]
    return DIRECT_MODEL_IMAGE_SUFFIX_FORMATS.get(path.suffix.lower())


async def _direct_image_input(
    attachment: UserTaskAttachment,
    upload_folder: Optional[UploadFolderProtocol] = None,
    *,
    task_id: str,
    conversation_id: Optional[str],
    blob_store: Optional[Any] = None,
) -> tuple[list[ContentBlock], dict[str, Any]]:
    """One image upload as the turn's native input: a label and an image block, and its diagnostic.

    Reads the image exclusively from protocol 1 ``UA1_BLOBS`` with SHA-256 and
    size verification (``locate_upload`` + ``LocatedUpload.read_bytes_async``);
    any digest mismatch, missing blob, or oversized image is refused/skipped.
    """

    from custom_transport.protocol1.blobs import BlobError
    from ua_kernel.ports.conversation import UnavailableUpload

    attachment_id = attachment.attachment_id
    filename = attachment.filename or attachment_id or "image"
    content_type = _attachment_content_type(attachment)
    noted: dict[str, Any] = {"attachment_id": attachment_id, "filename": filename}
    attachments_port = CONVERSATION_ATTACHMENTS_PORT.require()
    located = attachments_port.locate_upload(
        attachment,
        upload_folder,
        task_id=task_id,
        conversation_id=conversation_id,
        blob_store=blob_store,
    )
    if isinstance(located, UnavailableUpload):
        return [], {**noted, "status": "skipped", "reason": located.reason}
    image_format = _attachment_image_format(attachment, located.path)
    if image_format is None:
        return [], {**noted, "status": "skipped", "reason": "unsupported_image_format", "content_type": content_type}
    if located.size_bytes > DIRECT_MODEL_IMAGE_MAX_BYTES:
        return [], {
            **noted,
            "status": "skipped",
            "reason": "image_too_large_for_direct_model_input",
            "size_bytes": located.size_bytes,
            "max_bytes": DIRECT_MODEL_IMAGE_MAX_BYTES,
        }
    try:
        image_bytes = await located.read_bytes_async(max_bytes=DIRECT_MODEL_IMAGE_MAX_BYTES)
    except (OSError, BlobError) as exc:
        reason = getattr(exc, "reason", type(exc).__name__)
        logger.warning(
            "An image upload could not be read safely, so the model does not see it. "
            "event=direct_image_read_refused attachment_id=%s task_id=%s conversation_id=%s reason=%s",
            attachment_id,
            task_id or "-",
            conversation_id or "-",
            reason,
        )
        return [], {**noted, "status": "skipped", "reason": "read_refused", "detail": reason}
    label = (
        f"Direct image attachment: filename={filename}; attachment_id={attachment_id}; "
        f"content_type={content_type or 'unknown'}; size_bytes={len(image_bytes)}."
    )
    caption = str(attachment.caption or "").strip()
    if caption:
        label += f" Caption: {caption}"
    blocks: list[ContentBlock] = [
        {"text": label},
        {"image": {"format": image_format, "source": {"bytes": image_bytes}}},
    ]
    return blocks, {
        **noted,
        "status": "included",
        "format": image_format,
        "size_bytes": len(image_bytes),
        "sha256": hashlib.sha256(image_bytes).hexdigest(),
    }


def _attachment_debug_summary(
    attachments: Any, *, max_items: int = 6
) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    values = list(attachments or [])
    for attachment in values[:max_items]:
        summary.append(
            {
                "attachment_id": str(getattr(attachment, "attachment_id", "") or ""),
                "filename": str(getattr(attachment, "filename", "") or ""),
                "origin": str(getattr(attachment, "origin", "") or ""),
                "kind": str(getattr(attachment, "kind", "") or ""),
                "content_type": str(getattr(attachment, "content_type", "") or ""),
                "size_bytes": getattr(attachment, "size_bytes", None),
                "sha256": str(getattr(attachment, "sha256", "") or ""),
                "caption_present": bool(getattr(attachment, "caption", None)),
                "storage_types": [
                    str(getattr(ref, "storage_type", "") or "")
                    for ref in list(getattr(attachment, "storage_refs", None) or [])
                ],
            }
        )
    if len(values) > max_items:
        summary.append({"omitted_attachment_count": len(values) - max_items})
    return summary


def _summarize_content_blocks(
    blocks_input: list[Any],
) -> tuple[int, int, list[dict[str, Any]]]:
    image_block_count = 0
    text_chars = 0
    blocks: list[dict[str, Any]] = []
    for index, block in enumerate(blocks_input):
        if not isinstance(block, dict):
            blocks.append({"index": index, "type": type(block).__name__})
            continue
        if "text" in block:
            text = str(block.get("text") or "")
            text_chars += len(text)
            blocks.append({"index": index, "type": "text", "text_chars": len(text)})
            continue
        if "image" in block:
            image_block_count += 1
            image = block.get("image")
            source = (
                image.get("source")
                if isinstance(image, dict) and isinstance(image.get("source"), dict)
                else {}
            )
            data = source.get("bytes") if isinstance(source, dict) else None
            blocks.append(
                {
                    "index": index,
                    "type": "image",
                    "format": image.get("format") if isinstance(image, dict) else None,
                    "bytes": len(data)
                    if isinstance(data, (bytes, bytearray))
                    else None,
                    "sha256": hashlib.sha256(bytes(data)).hexdigest()
                    if isinstance(data, (bytes, bytearray))
                    else None,
                }
            )
            continue
        blocks.append(
            {
                "index": index,
                "type": "unknown",
                "keys": sorted(str(key) for key in block),
            }
        )
    return text_chars, image_block_count, blocks


def _strands_prompt_input_summary(
    value: str | list[ContentBlock] | list[dict[str, Any]],
) -> dict[str, Any]:
    if isinstance(value, str):
        return {
            "input_type": "text",
            "text_chars": len(value),
            "block_count": 0,
            "image_block_count": 0,
        }
    if value and all(
        isinstance(item, dict) and "role" in item and "content" in item
        for item in value
    ):
        total_text_chars = 0
        total_image_blocks = 0
        total_blocks = 0
        messages_summary: list[dict[str, Any]] = []
        for index, message in enumerate(value):
            content = message.get("content")
            content_list = content if isinstance(content, list) else []
            msg_chars, msg_images, msg_blocks = _summarize_content_blocks(content_list)
            total_text_chars += msg_chars
            total_image_blocks += msg_images
            total_blocks += len(content_list)
            messages_summary.append(
                {
                    "index": index,
                    "role": str(message.get("role") or ""),
                    "block_count": len(content_list),
                    "text_chars": msg_chars,
                    "image_block_count": msg_images,
                    "blocks": msg_blocks,
                }
            )
        return {
            "input_type": "messages",
            "message_count": len(value),
            "text_chars": total_text_chars,
            "block_count": total_blocks,
            "image_block_count": total_image_blocks,
            "messages": messages_summary,
        }
    text_chars, image_block_count, blocks = _summarize_content_blocks(value)
    return {
        "input_type": "content_blocks",
        "text_chars": text_chars,
        "block_count": len(value),
        "image_block_count": image_block_count,
        "blocks": blocks,
    }


def _provider_overload_error_summary(
    error: BaseException, *, max_chars: int = 900
) -> str:
    text = " ".join(str(error).split())
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text or "the provider reported an overload/rate-limit error"


def _provider_timeout_failure(error: BaseException) -> Optional[ProviderTimeoutError]:
    if not classify_provider_error(error).timeout:
        return None
    return ProviderTimeoutError()


def _raise_provider_timeout_failure(error: BaseException) -> None:
    timeout_failure = _provider_timeout_failure(error)
    if timeout_failure is not None:
        raise timeout_failure from error


def _parsed_comms_routing_snapshot(
    comms_message: CommsMessage, header: MessageHeader
) -> Dict[str, Any]:
    content = comms_message.msg_content
    meta = comms_message.msg_meta
    snapshot: Dict[str, Any] = {
        "content_type": type(content).__name__,
        "resolved_to_routing_path": header.to_routing_path,
        "has_msg_meta": meta is not None,
    }
    if isinstance(content, Task):
        snapshot.update(
            {
                "task_id": content.task_id,
                "parent_task_id": content.parent_task_id,
                "task_type": str(content.task_type),
            }
        )
    if meta is not None:
        snapshot["msg_meta"] = {
            "to_named_agent_type": meta.to_named_agent_type,
            "to_agent_name": meta.to_agent_name,
            "is_response_requested": meta.is_response_requested,
            "requester_type": str(meta.requester_type) if meta.requester_type else None,
        }
    return snapshot


def _reasoning_summary_repair_notice(repair: ReasoningSummaryRepair) -> str:
    return (
        f"The model {repair.provider}/{repair.model_id} rejected the configured "
        f"reasoning_summary value {repair.requested_summary!r}. I updated "
        f"{repair.override_path} to ensure {repair.yaml_path} is null and retried the request. "
        "Reasoning summaries will remain disabled for this model until that model-specific override is changed."
    )


def _model_failover_notification_text(
    outcome: model_failover_runtime.ModelFailoverOutcome,
) -> str:
    if outcome.retry_inline:
        continuation = "is retrying the request"
    else:
        continuation = "will continue from the task's saved progress"
    return (
        f"Model failover: {outcome.from_candidate.key} could not complete this request, "
        f"so the system switched to {outcome.to_candidate.key} and {continuation}."
    )


def _model_failover_notification_id(
    *,
    task_id: Optional[str],
    outcome: model_failover_runtime.ModelFailoverOutcome,
) -> str:
    identity = "|".join(
        [
            str(task_id or ""),
            outcome.from_candidate.key,
            outcome.to_candidate.key,
        ]
    )
    return (
        f"model_provider_failover_{hashlib.sha256(identity.encode()).hexdigest()[:16]}"
    )


def _is_peer_question_answer_turn(
    msg_content: ContentType,
    msg_meta: MessageMeta,
) -> bool:
    """Whether this turn is answering a verified colleague peer question rather than running local task work."""

    raw_peer_edge = getattr(msg_meta, "peer_edge", None)
    return bool(
        isinstance(msg_content, TaskQuery)
        and msg_content.query_type == MessageMetaType.REQUEST
        and isinstance(raw_peer_edge, dict)
        and bool(raw_peer_edge.get("answering_peer_question"))
    )


@dataclass
class _TurnState:
    """Invocation-local state; retained across provider recovery and SDK replacement."""

    msg_content: ContentType
    msg_header: MessageHeader
    msg_meta: MessageMeta

    @property
    def is_peer_answer_turn(self) -> bool:
        return _is_peer_question_answer_turn(self.msg_content, self.msg_meta)
    prompt_content: ContentType = field(init=False)
    prompt_meta: MessageMeta = field(init=False)
    active_task_id: str | None = field(init=False)
    work_coordinator: Any = field(init=False)
    work_session: Any = field(init=False)
    turn_decision_model: type[BaseModel] = field(init=False)
    turn_decision_tool_name: str = field(init=False)
    context_request: ContextAssemblyRequest = field(init=False)
    assembly: AssembledContext = field(init=False)
    full_prompt: str = field(init=False)
    context_debug_dump_dir: Path | None = None
    result: Any = None
    content: ContentType | None = None
    after_action_report: Any = None
    # Keywords for Strands' invoke_async; only ones it declares
    # (sdk.strands.turn_tool_stop). Every call of the turn reuses them.
    invoke_kwargs: dict[str, Any] = field(init=False)
    # The latest Strands call's own invocation_state copy (holding its fresh
    # request_state), captured without leaking Strands bookkeeping into invoke_kwargs.
    last_call_invocation_state: dict[str, Any] | None = None
    # Cumulative read-only sub-agent inspection usage summed across all model
    # calls in this turn so retries or checkpoint passes do not drop earlier calls.
    accumulated_readonly_subagent_usage: dict[str, int] = field(default_factory=dict)
    # The turn's callback handler; the Strands agent's own during each call.
    callback_handler: Callable[..., None] = field(init=False)
    # The turn's count of fresh reinvocations after the provider rejected its
    # input as too large (context_recovery.decide_provider_context_retry). It
    # outlives each call; reductions inside one call count in that call's
    # Strands request_state instead (filtered_tool_result_context).
    context_retry_budget: dict[str, Any] = field(default_factory=dict)
    tool_call_limit_handler: ToolCallLimitCallbackHandler | None = None
    partial_finalization_requested: bool = False
    runtime_instruction_parts: list[str] = field(init=False)
    invocation_started: float = field(init=False)
    span_attributes: dict[str, Any] = field(init=False)
    provider_retry_attempt: int = field(init=False)
    telemetry_turn_id: str = field(default_factory=lambda: f"turn_{uuid4().hex}")
    telemetry_context: Any = None
    first_token_tracker: Any = None
    failover_occurred: bool = False
    failover_from_model: str | None = None
    failover_to_model: str | None = None
    failover_reason: str | None = None
    # C125: Hold a failed model call's telemetry payload until _recover_invocation decides
    # whether to requeue, retry inline, or re-raise, so every model invocation emits exactly one row.
    pending_failed_call_telemetry: dict[str, Any] | None = None
    strands_invocation_attempt: int = field(init=False)
    reasoning_summary_repair_attempted: bool = field(init=False)
    stall_retry_attempted: bool = False
    # The turn's stop for its tool commands, from set_active_execution_context.
    tool_stop: ToolStopHandle | None = None
    # What the turn read for itself at its start (TurnStartNotes). The outbox
    # releases it with the decision's batch, an approval pause hands it to the
    # interrupted session, and any other returned result releases it at return.
    start_notes: TurnStartNotes | None = None
    start_notes_handed_over: bool = False
    # The image uploads on the turn's message as native input blocks, and one
    # diagnostic per image, read at most once per turn, the first time an
    # attempt's model takes images (LLMTurnExecutor._direct_images_for_attempt);
    # None until then. The message does not change between attempts, so later
    # attempts reuse them, but each attempt includes them only when its own
    # model takes images: an inline failover can change the model.
    direct_images: tuple[list[ContentBlock], list[dict[str, Any]]] | None = None
    # Provider/model keys already tried and failed during this turn so inline
    # model failover tries each configured candidate at most once.
    failover_tried_candidates: set[str] = field(default_factory=set)
    # Provider/model key used for the most recent model invocation in this turn.
    last_call_model_key: str | None = None


class LLMTurnExecutor:
    """Owns turn preparation, invocation recovery, and result interpretation.

    SDK lifecycle and application effects remain explicit composition adapters.
    Neither this owner nor its operation bundles retain the UniversalAgent host.
    """

    def __init__(
        self,
        *,
        settings: Callable[[], TurnRuntimeSettings],
        model: Callable[[], Agent | None],
        context: Callable[[], ContextEngine | None],
        debug_dump: Callable[[], ContextDebugDumpPluginProtocol | None],
        logger: logging.Logger,
        tasks: TurnTaskOperations,
        effects: TurnRuntimeEffects,
        resolve_tool_name: Optional[NameResolver] = None,
    ) -> None:
        self.read_settings = settings
        self.model = model
        self.context = context
        self.debug_dump = debug_dump
        self.logger = logger
        self.tasks = tasks
        self.effects = effects
        self.resolve_tool_name = resolve_tool_name

    @property
    def settings(self) -> TurnRuntimeSettings:
        # Runtime profile recovery can replace the SDK/configuration during a turn.
        return self.read_settings()

    def _require_model(self) -> Agent:
        model = self.model()
        if model is None:
            raise RuntimeError("LLM turn requires an initialized Strands agent.")
        return model

    async def _end_tool_work_of_cancelled_turn(self, turn: _TurnState) -> None:
        """End the turn's tool work, wherever the stop landed.

        A stop can land after the model call returned (the late-guidance
        check, applying the result, a retry wait), where the invocation no
        longer ends the turn's tool work. Doing it twice is harmless.
        """

        if turn.tool_stop is not None:
            await stop_tool_calls(turn.tool_stop, self.logger, reason=TURN_CANCELLED_REASON)

    @staticmethod
    def _require_tool_stop(turn: _TurnState) -> ToolStopHandle:
        if turn.tool_stop is None:
            raise RuntimeError("LLM turn requires the ToolStop set with its execution context.")
        return turn.tool_stop

    def _require_context(self) -> ContextEngine:
        context = self.context()
        if context is None:
            raise RuntimeError("LLM turn requires an initialized context engine.")
        return context

    async def _resolve_objective_work_context(
        self,
        msg_meta: MessageMeta,
        active_task_id: Optional[str],
    ) -> tuple[Any, Any]:
        coordinator = self.tasks.objective_work_coordinator
        if coordinator is None:
            return None, None
        session = await self.tasks.runtime.run(
            coordinator.session_for_meta,
            getattr(msg_meta, "objective_work_session_id", None),
        )
        if session is None:
            session = await self.tasks.runtime.run(
                coordinator.session_for_task, active_task_id
            )
        return coordinator, session

    def _uses_compatible_turn_decision_schema(self) -> bool:
        return uses_litellm_compatible_schema(
            provider=self.settings.model_provider,
            model_id=self.settings.model_id,
            api_base=self.settings.litellm_api_base,
        )

    def _turn_decision_structured_output_model(self) -> type[BaseModel]:
        # Only TeamArchitect may ask the person for anything, so specialists
        # get no credential-form or signup actions and escalate instead.
        worker = not self.settings.is_team_lead
        if self._uses_compatible_turn_decision_schema():
            return CompatibleWorkerTurnDecision if worker else CompatibleModelAgentTurnDecision
        return ModelWorkerTurnDecision if worker else ModelAgentTurnDecision

    def _turn_decision_structured_output_prompt(self) -> str:
        # Recovery must name the same tool and actions as the provider schema.
        return {
            ModelAgentTurnDecision: MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
            ModelWorkerTurnDecision: MODEL_WORKER_TURN_DECISION_FORCE_PROMPT,
            CompatibleModelAgentTurnDecision: COMPATIBLE_MODEL_AGENT_TURN_DECISION_FORCE_PROMPT,
            CompatibleWorkerTurnDecision: COMPATIBLE_WORKER_TURN_DECISION_FORCE_PROMPT,
        }[self._turn_decision_structured_output_model()]

    def _append_provider_prompt_suffix(
        self,
        assembly: AssembledContext,
        *,
        text: str,
        name: str,
        source: str,
    ) -> AssembledContext:
        """Extend an assembly while keeping provider-facing accounting exact."""

        suffix = str(text or "")
        if not suffix:
            _remember_context_assembly(assembly)
            return assembly

        prompt = f"{assembly.prompt}\n\n{suffix}" if assembly.prompt else suffix
        stable_prompt = str(getattr(assembly, "stable_prompt", "") or "")
        existing_dynamic = str(getattr(assembly, "dynamic_prompt", "") or "")
        has_native_layers = bool(
            getattr(assembly, "history_messages", None)
            or getattr(assembly, "current_user_block", "")
        )
        if stable_prompt or existing_dynamic or has_native_layers:
            dynamic_prompt = f"{existing_dynamic}\n\n{suffix}" if existing_dynamic else suffix
        else:
            dynamic_prompt = prompt
        estimator = getattr(self.context(), "estimate_tokens", None)
        if callable(estimator):
            previous_prompt_tokens = int(estimator(assembly.prompt))
            prompt_tokens = int(estimator(prompt))
            suffix_tokens = int(estimator(suffix))
        else:  # pragma: no cover - context engines expose token estimation
            previous_prompt_tokens = max(1, len(assembly.prompt) // 4)
            prompt_tokens = max(1, len(prompt) // 4)
            suffix_tokens = max(1, len(suffix) // 4)

        estimated_tokens = max(
            0,
            int(assembly.estimated_tokens) - previous_prompt_tokens + prompt_tokens,
        )
        section = ContextSection(
            name=name,
            text=suffix,
            priority=120,
            pinned=True,
            source=source,
            char_count=len(suffix),
            estimated_tokens=suffix_tokens,
        )
        source_length = {
            "name": section.name,
            "source": section.source,
            "chars": section.char_count,
            "estimated_tokens": section.estimated_tokens,
            "pinned": section.pinned,
            "plugin_id": section.plugin_id,
            "scope_kind": section.scope_kind,
            "degradable": section.degradable,
        }
        hard_limit = assembly.hard_limit_tokens
        fill_ratio = round(estimated_tokens / hard_limit, 4) if hard_limit else None
        warnings = list(assembly.warnings)
        if hard_limit is not None and estimated_tokens > hard_limit:
            warnings.append(
                {
                    "warning": "context_hard_limit_exceeded_by_runtime_suffix",
                    "section": name,
                    "estimated_tokens": estimated_tokens,
                    "hard_limit_tokens": hard_limit,
                }
            )
            self.logger.warning(
                "[%s] Runtime prompt suffix crossed the context hard limit: section=%s estimated_tokens=%s hard_limit_tokens=%s.",
                self.settings.id,
                name,
                estimated_tokens,
                hard_limit,
            )

        updated = replace(
            assembly,
            sections=[*assembly.sections, section],
            prompt=prompt,
            char_count=max(
                0, int(assembly.char_count) - len(assembly.prompt) + len(prompt)
            ),
            estimated_tokens=estimated_tokens,
            source_lengths=[*assembly.source_lengths, source_length],
            warnings=warnings,
            context_fill_ratio=fill_ratio,
            stable_prompt=stable_prompt,
            dynamic_prompt=dynamic_prompt,
        )
        _remember_context_assembly(updated)
        return updated

    def _terminal_reasoning_enabled(self) -> bool:
        debug_config = self.settings.debug or {}
        if not isinstance(debug_config, dict):
            return False
        terminal_reasoning = debug_config.get("terminal_reasoning") or {}
        if not isinstance(terminal_reasoning, dict):
            return False
        return bool(terminal_reasoning.get("enabled", False))

    def _terminal_reasoning_model_diagnostics(self) -> dict[str, Any]:
        model = getattr(self.model(), "model", None)
        diagnostics: dict[str, Any] = {
            "model_adapter": type(model).__name__ if model is not None else None,
            "model_config_model_id": None,
            "model_config_stream": None,
            "model_config_reasoning_effort": None,
            "model_config_reasoning_summary": None,
            "model_config_params": {},
        }
        get_config = getattr(model, "get_config", None)
        if not callable(get_config):
            return diagnostics
        try:
            model_config = get_config() or {}
        except Exception as exc:
            diagnostics["model_config_error"] = f"{type(exc).__name__}: {exc}"
            return diagnostics
        if not isinstance(model_config, dict):
            diagnostics["model_config_type"] = type(model_config).__name__
            return diagnostics

        params = model_config.get("params") or {}
        safe_params: dict[str, Any] = {}
        if isinstance(params, dict):
            for key, value in params.items():
                normalized_key = str(key).lower()
                if any(
                    secret_token in normalized_key
                    for secret_token in ("key", "token", "secret", "password")
                ):
                    safe_params[str(key)] = "[redacted]"
                else:
                    safe_params[str(key)] = value

        reasoning_effort = safe_params.get("reasoning_effort")
        reasoning_config = safe_params.get("reasoning")
        if reasoning_effort is None and isinstance(reasoning_config, dict):
            reasoning_effort = reasoning_config.get("effort")
        reasoning_summary = (
            reasoning_config.get("summary")
            if isinstance(reasoning_config, dict)
            else None
        )

        diagnostics.update(
            {
                "model_config_model_id": model_config.get("model_id"),
                "model_config_stream": safe_params.get("stream"),
                "model_config_reasoning_effort": reasoning_effort,
                "model_config_reasoning_summary": reasoning_summary,
                "model_config_params": safe_params,
            }
        )
        return diagnostics

    def _direct_images(self, msg_content: ContentType) -> list[UserTaskAttachment]:
        """The image uploads on the turn's message, when the model takes image input; none otherwise."""

        if self.settings.supports_image_input is not True:
            return []
        return [
            attachment
            for attachment in list(getattr(msg_content, "attachments", None) or [])
            if _is_image_attachment(attachment)
        ]

    async def _direct_images_for_attempt(self, turn: _TurnState) -> tuple[list[ContentBlock], list[dict[str, Any]]]:
        """The direct image input for one model call: the turn's images when the current model takes images.

        Whether to include them is decided for each attempt from the current
        settings, never from the model the turn started with: an inline
        failover (``_recover_after_provider_failure``) can switch to a model
        that takes no images, or to one that does. Reading them resolves each
        record's path on the file system and reads up to
        ``DIRECT_MODEL_IMAGE_MAX_BYTES`` per image, so it runs in a thread,
        at most once per turn (``_TurnState.direct_images``), the first time
        an attempt's model takes them.
        """

        if not self._direct_images(turn.prompt_content):
            return [], []
        if turn.direct_images is None:
            turn.direct_images = await self._collect_direct_model_image_blocks(
                turn.prompt_content,
                conversation_id=getattr(turn.msg_meta, "conversation_id", None),
            )
        return turn.direct_images

    async def _collect_direct_model_image_blocks(
        self, msg_content: ContentType, *, conversation_id: Optional[str] = None
    ) -> tuple[list[ContentBlock], list[dict[str, Any]]]:
        """The image uploads on the turn's message as native image blocks, and one diagnostic per image.

        Only when the model takes image input. Each image is read from ``UA1_BLOBS``
        with SHA-256 and size verification (``_direct_image_input``).
        """

        images = self._direct_images(msg_content)
        if not images:
            return [], []
        blob_store, _loop = CONVERSATION_ATTACHMENTS_PORT.require().resolve_agent_blob_store(self.settings)
        task_id = str(getattr(msg_content, "task_id", "") or "")
        blocks: list[ContentBlock] = []
        diagnostics: list[dict[str, Any]] = []
        for attachment in images:
            image_blocks, diagnostic = await _direct_image_input(
                attachment,
                task_id=task_id,
                conversation_id=conversation_id,
                blob_store=blob_store,
            )
            blocks.extend(image_blocks)
            diagnostics.append(diagnostic)
        return blocks, diagnostics

    def _build_strands_prompt_input(
        self,
        full_prompt: str,
        msg_content: ContentType,
        *,
        direct_images: tuple[list[ContentBlock], list[dict[str, Any]]],
        assembly: AssembledContext | None = None,
        layer2_in_system: bool = False,
    ) -> str | list[ContentBlock] | list[dict[str, Any]]:
        """Build the Strands model input for one attempt.

        When native conversation history or a canonical current-turn user block
        is assembled, emits native alternating ``(user, assistant)`` messages
        with the canonical user turn text as Block 0 of the final user message
        and per-turn dynamic context and images as trailing blocks. When the
        InvokeModelStage middleware is active (``layer2_in_system=True``), the
        frozen Layer-2 stable prefix is delivered in ``system_prompt`` rather
        than repeated inside the user message.

        ``direct_images`` are this attempt's (``_direct_images_for_attempt``):
        none when the current model takes no images, so building the input
        reads no file and no settings.
        """

        attachments = list(getattr(msg_content, "attachments", None) or [])
        if attachments:
            has_image_attachment = any(
                _is_image_attachment(attachment) for attachment in attachments
            )
            self.logger.info(
                "[%s] Model input attachment bridge: supports_image_input=%s attachment_count=%d attachment_summary=%s",
                self.settings.id,
                self.settings.supports_image_input,
                len(attachments),
                _compact_debug_preview(
                    _attachment_debug_summary(attachments), max_chars=1600
                ),
            )
            if has_image_attachment and self.settings.supports_image_input is not True:
                self.logger.warning(
                    "[%s] Image attachment(s) are metadata-only because supports_image_input=%s for model_provider=%s model_id=%s.",
                    self.settings.id,
                    self.settings.supports_image_input,
                    self.settings.model_provider,
                    self.settings.model_id,
                )
        image_blocks, diagnostics = direct_images
        included_count = sum(
            1 for item in diagnostics if item.get("status") == "included"
        )
        skipped = [item for item in diagnostics if item.get("status") == "skipped"]
        if diagnostics:
            self.logger.info(
                "[%s] Direct model image input attachments: included=%s skipped=%s diagnostics=%s",
                self.settings.id,
                included_count,
                len(skipped),
                _compact_debug_preview(diagnostics, max_chars=1200),
            )
        stable_prompt = str(getattr(assembly, "stable_prompt", "") or "")
        dynamic_prompt = str(getattr(assembly, "dynamic_prompt", "") or "")
        history_messages = list(getattr(assembly, "history_messages", None) or [])
        current_user_block = str(getattr(assembly, "current_user_block", "") or "")
        deliver_layer2_in_system = bool(
            layer2_in_system
            and stable_prompt
            and (dynamic_prompt or current_user_block or image_blocks)
        )
        multimodal_note = (
            (
                "\n\nRuntime multimodal input: "
                + f"{included_count} image attachment(s) are included as native image content blocks after this text. "
                + "Use those image blocks directly when answering questions about the attached image(s). "
                + "Use inspect_user_attachment only when you need attachment metadata, text extraction, or fallback inspection."
            )
            if image_blocks
            else ""
        )

        # Native alternating (user, assistant) message history path.
        if history_messages or (current_user_block and layer2_in_system):
            user_blocks: list[ContentBlock] = []
            if stable_prompt and not deliver_layer2_in_system:
                user_blocks.append({"text": stable_prompt})
            if current_user_block:
                user_blocks.append({"text": current_user_block})
            trailing_text = (
                f"{dynamic_prompt}{multimodal_note}"
                if (dynamic_prompt or multimodal_note)
                else ""
            )
            if trailing_text:
                user_blocks.append({"text": trailing_text})
            user_blocks.extend(image_blocks)
            if not user_blocks:
                user_blocks.append({"text": full_prompt})
            return [*history_messages, {"role": "user", "content": user_blocks}]

        # Non-conversation / subtask turn with Layer 2 delivered in system_prompt.
        if deliver_layer2_in_system:
            trailing_text = (
                f"{dynamic_prompt}{multimodal_note}"
                if (dynamic_prompt or multimodal_note)
                else ""
            )
            if not image_blocks:
                return trailing_text or full_prompt
            blocks: list[ContentBlock] = []
            if trailing_text:
                blocks.append({"text": trailing_text})
            blocks.extend(image_blocks)
            return blocks

        # Fallback when InvokeModelStage middleware is not registered (e.g. stub model tests).
        tail_prompt = (
            f"{current_user_block}\n\n{dynamic_prompt}"
            if (current_user_block and dynamic_prompt)
            else (current_user_block or dynamic_prompt)
        )
        split_prompt = bool(
            stable_prompt
            and tail_prompt
            and f"{stable_prompt}\n\n{tail_prompt}" == full_prompt
        )
        if not image_blocks:
            if split_prompt:
                return [{"text": stable_prompt}, {"text": tail_prompt}]
            return full_prompt
        if split_prompt:
            split_blocks: list[ContentBlock] = [
                {"text": stable_prompt},
                {"text": tail_prompt + multimodal_note},
                *image_blocks,
            ]
            return split_blocks
        fallback_blocks: list[ContentBlock] = [
            {"text": full_prompt + multimodal_note},
            *image_blocks,
        ]
        return fallback_blocks

    @staticmethod
    def _dynamic_trailing_blocks_for_prompt_input(
        strands_prompt_input: str | list[ContentBlock] | list[dict[str, Any]],
        assembly: AssembledContext | None,
        *,
        layer2_in_system: bool = False,
    ) -> int:
        if not isinstance(strands_prompt_input, list) or not strands_prompt_input:
            return 0
        last_item = strands_prompt_input[-1]
        if (
            isinstance(last_item, dict)
            and "role" in last_item
            and "content" in last_item
        ):
            if last_item.get("role") != "user":
                return 0
            content = last_item.get("content")
            if not isinstance(content, list) or len(content) < 2:
                return 0
            current_user_block = str(getattr(assembly, "current_user_block", "") or "")
            stable_prompt = str(getattr(assembly, "stable_prompt", "") or "")
            expected_first = (
                current_user_block
                if (layer2_in_system and current_user_block)
                else (stable_prompt or current_user_block)
            )
            if expected_first and content[0] == {"text": expected_first}:
                return len(content) - 1
            return 0

        stable_prompt = str(getattr(assembly, "stable_prompt", "") or "")
        if (
            stable_prompt
            and len(strands_prompt_input) >= 2
            and strands_prompt_input[0] == {"text": stable_prompt}
        ):
            return len(strands_prompt_input) - 1
        return 0

    def _write_strands_prompt_input_debug_dump(
        self,
        *,
        request: ContextAssemblyRequest,
        assembly: AssembledContext,
        strands_prompt_input: str | list[ContentBlock] | list[dict[str, Any]],
        attempt: int,
    ) -> None:
        plugin = self.debug_dump()
        if plugin is None or not getattr(plugin, "enabled", False):
            return
        dump = getattr(plugin, "dump_strands_prompt_input", None)
        if not callable(dump):
            return
        dump(
            request,
            assembly,
            strands_prompt_input=strands_prompt_input,
            attempt=attempt,
        )

    def _context_debug_agent_metadata(self) -> Dict[str, Any]:
        debug_plugin = self.debug_dump()
        return {
            "agent_id": self.settings.id,
            "agent_name": self.settings.name,
            "team_id": self.settings.team_id,
            "named_agent_type": self.settings.named_agent_type,
            "workspace_dir": str(self.settings.workspace_dir or ""),
            "instance_config_path": self.settings.instance_config_path,
            "system_prompt": self.settings.system_prompt or "",
            "model_provider": self.settings.model_provider,
            "model_id": self.settings.model_id,
            "context_dump_mode": (
                (self.settings.debug or {}).get("context_dump") or {}
            ).get("mode"),
            "model_call_observer": dict(
                getattr(debug_plugin, "model_call_observer_status", {}) or {}
            ),
        }

    def _context_debug_task_history_summary(
        self, msg_content: ContentType
    ) -> Optional[str]:
        if not isinstance(msg_content, Task):
            return None
        try:
            return self.tasks.summarize_task_history_markdown(
                task_id=msg_content.task_id, include_execution_digest=True
            )
        except Exception as exc:
            self.logger.debug(
                "[%s] Failed to build context-debug task history summary for task %s: %s",
                self.settings.id,
                msg_content.task_id,
                exc,
            )
            return None

    def _context_debug_strands_messages(self) -> list[dict[str, Any]]:
        raw_messages = list(getattr(self.model(), "messages", []) or [])
        normalized: list[dict[str, Any]] = []
        for message in raw_messages:
            if hasattr(message, "model_dump"):
                try:
                    normalized.append(message.model_dump(mode="json"))
                    continue
                except (TypeError, ValueError, AttributeError):
                    pass
            if isinstance(message, dict):
                normalized.append(message)
            else:
                normalized.append({"message": repr(message)})
        return normalized

    def _context_debug_reasoning_artifacts(
        self,
        *,
        request: ContextAssemblyRequest,
        assembly: AssembledContext,
        strands_messages: list[dict[str, Any]],
        after_action_report: Any = None,
    ) -> Dict[str, Any]:
        execution_digest = getattr(request.incoming_content, "execution_digest", None)
        if execution_digest is not None and hasattr(execution_digest, "model_dump"):
            execution_digest_payload = execution_digest.model_dump(mode="json")
        else:
            execution_digest_payload = execution_digest
        return {
            "note": (
                "This file contains observable runtime reasoning artifacts only. "
                "It does not contain hidden model chain-of-thought."
            ),
            "context_warnings": assembly.warnings,
            "execution_digest": execution_digest_payload,
            "after_action_report": after_action_report,
            "tool_trace": self._context_debug_tool_trace(strands_messages),
        }

    def _context_debug_tool_trace(
        self, strands_messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        trace: list[dict[str, Any]] = []
        for message_index, message in enumerate(strands_messages):
            self._collect_context_debug_tool_trace(
                message,
                trace=trace,
                message_index=message_index,
            )
        return trace

    def _collect_context_debug_tool_trace(
        self,
        value: Any,
        *,
        trace: list[dict[str, Any]],
        message_index: int,
    ) -> None:
        if isinstance(value, dict):
            tool_use = value.get("toolUse")
            if isinstance(tool_use, dict):
                trace.append(
                    {
                        "event": "tool_use",
                        "message_index": message_index,
                        "tool_use_id": tool_use.get("toolUseId"),
                        "tool_name": tool_use.get("name"),
                        "input_preview": _compact_debug_preview(
                            tool_use.get("input"), max_chars=2000
                        ),
                    }
                )
            tool_result = value.get("toolResult")
            if isinstance(tool_result, dict):
                trace.append(
                    {
                        "event": "tool_result",
                        "message_index": message_index,
                        "tool_use_id": tool_result.get("toolUseId"),
                        "status": tool_result.get("status"),
                        "content_item_count": len(tool_result.get("content") or []),
                    }
                )
            for child in value.values():
                self._collect_context_debug_tool_trace(
                    child, trace=trace, message_index=message_index
                )
        elif isinstance(value, list):
            for child in value:
                self._collect_context_debug_tool_trace(
                    child, trace=trace, message_index=message_index
                )

    async def _write_context_debug_post_turn(
        self,
        *,
        request: ContextAssemblyRequest,
        assembly: AssembledContext,
        dump_dir: Optional[Path],
        result: Any = None,
        parsed_content: Any = None,
        after_action_report: Any = None,
        error: BaseException | None = None,
        invocation_state: Optional[dict[str, Any]] = None,
    ) -> Optional[Path]:
        del dump_dir
        context = self.context()
        if context is None:
            return None
        try:
            # SDK results and provider exceptions are not task records and may
            # contain non-copyable handles. The adapter retains their read-only
            # custody until this awaited callback finishes (including cancellation).
            post_invocation = partial(
                context.post_invocation,
                result=result,
                error=error,
                invocation_state=invocation_state,
            )
            await self.tasks.runtime.run(
                post_invocation,
                request=request,
                assembly=assembly,
                parsed_content=parsed_content,
                after_action_report=after_action_report,
            )
        except Exception as exc:
            self.logger.warning(
                "[%s] Failed to write post-turn context debug dump: %s",
                self.settings.id,
                exc,
            )
        return None

    def _should_recover_context_overflow(self) -> bool:
        config = merge_context_engine_config(self.settings.context_engine)
        if (
            str(config.get("hard_limit_behavior") or "").strip().lower()
            != "recover_then_error"
        ):
            return False
        recovery = config.get("overflow_recovery") or {}
        if not isinstance(recovery, dict):
            recovery = {}
        return bool(recovery.get("enabled", True))

    def _context_overflow_degrade_sections(self) -> tuple[str, ...]:
        config = merge_context_engine_config(self.settings.context_engine)
        recovery = config.get("overflow_recovery") or {}
        if not isinstance(recovery, dict):
            recovery = {}
        sections = recovery.get("degrade_sections")
        if not isinstance(sections, list):
            sections = [
                "ambient_live_efforts",
                "task_runtime_timing",
                "domain_topic_recall",
                "knowledge_recall",
                "task_history",
                "workspace_user_context",
                "instance_delivery_context",
            ]
        return tuple(str(section) for section in sections if str(section).strip())

    def _max_context_recovery_attempts(self) -> int:
        config = merge_context_engine_config(self.settings.context_engine)
        recovery = config.get("overflow_recovery") or {}
        if not isinstance(recovery, dict):
            recovery = {}
        try:
            return max(1, min(int(recovery.get("max_preflight_attempts", 2)), 4))
        except (TypeError, ValueError):
            return 2

    def _max_provider_context_retry_attempts(self) -> int:
        config = merge_context_engine_config(self.settings.context_engine)
        recovery = config.get("overflow_recovery") or {}
        if not isinstance(recovery, dict):
            recovery = {}
        try:
            return max(0, min(int(recovery.get("max_provider_retry_attempts", 1)), 2))
        except (TypeError, ValueError):
            return 1

    def _is_provider_context_overflow_error(self, error: BaseException) -> bool:
        text = str(error).lower()
        markers = [
            "input length",
            "context length",
            "maximum context",
            "maximum allowed length",
            "prompt is too long",
            "too many tokens",
            "context_length_exceeded",
            "request too large",
            "413",
        ]
        return any(marker in text for marker in markers)

    def _configured_provider_endpoint_host(self) -> Optional[str]:
        if str(self.settings.model_provider or "").strip().lower() != "litellm":
            return None
        return api_base_hostname(self.settings.litellm_api_base)

    def _provider_connectivity_failure(
        self, _error: BaseException
    ) -> ProviderConnectivityError:
        provider = str(self.settings.model_provider or "unknown")
        model_id = str(self.settings.model_id or "unknown")
        message = (
            f"Model provider connectivity/configuration failure for {provider}/{model_id}: "
            "the model request failed while establishing the provider connection."
        )
        if provider.strip().lower() == "litellm":
            message += " Check llm.litellm_api_base and any LITELLM_API_BASE override from inside the UA runtime."
            endpoint_host = self._configured_provider_endpoint_host()
            if endpoint_host in {"localhost", "127.0.0.1", "::1"}:
                message += " The endpoint uses localhost; in Docker, localhost is the UA container itself."
        return ProviderConnectivityError(message)

    async def _record_context_overflow_recovery_event(
        self,
        *,
        task_id: Optional[str],
        attempt: int,
        error: ContextBudgetExceededError,
        compaction_result: Any = None,
        degraded_sections: tuple[str, ...] = (),
    ) -> None:
        if not task_id:
            return
        largest_sources = sorted(
            list(getattr(error, "source_lengths", []) or []),
            key=lambda item: int(
                item.get("estimated_tokens") or item.get("tokens") or 0
            ),
            reverse=True,
        )[:8]
        details = {
            "reason": "context_overflow_recovery",
            "attempt": attempt,
            "estimated_tokens": getattr(error, "estimated_tokens", None),
            "hard_limit_tokens": getattr(error, "hard_limit_tokens", None),
            "max_context_tokens": getattr(error, "max_context_tokens", None),
            "reserved_output_tokens": getattr(error, "reserved_output_tokens", None),
            "largest_sources": largest_sources,
            "degraded_sections": list(degraded_sections),
            "context_epoch_id": getattr(compaction_result, "context_epoch_id", None),
            "through_turn_index": getattr(
                compaction_result, "through_turn_index", None
            ),
        }
        await self.tasks.runtime.run(
            self.tasks.append_history_entry,
            task_id,
            "Context overflow recovery attempted bounded compaction"
            + (
                f" and degraded sections {list(degraded_sections)}"
                if degraded_sections
                else ""
            )
            + ".",
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details=details,
            agent_name=self.settings.name,
            agent_id=self.settings.id,
        )

    async def _record_provider_context_retry_event(
        self,
        *,
        task_id: Optional[str],
        attempt: int,
        error: BaseException,
        assembly: AssembledContext,
        compaction_result: Any = None,
        degraded_sections: tuple[str, ...] = (),
        total_recovery_attempt: Optional[int] = None,
        max_total_recovery_attempts: Optional[int] = None,
    ) -> None:
        if not task_id:
            return
        largest_sources = sorted(
            list(getattr(assembly, "source_lengths", []) or []),
            key=lambda item: int(
                item.get("estimated_tokens") or item.get("tokens") or 0
            ),
            reverse=True,
        )[:8]
        await self.tasks.runtime.run(
            self.tasks.append_history_entry,
            task_id,
            "Provider rejected model input as too large; retrying after context epoch recovery.",
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "reason": "provider_context_overflow_retry",
                "attempt": attempt,
                "total_recovery_attempt": total_recovery_attempt,
                "max_total_recovery_attempts": max_total_recovery_attempts,
                "error_preview": _compact_debug_preview(str(error), max_chars=1600),
                "estimated_tokens": getattr(assembly, "estimated_tokens", None),
                "hard_limit_tokens": getattr(assembly, "hard_limit_tokens", None),
                "context_epoch_id": getattr(
                    compaction_result, "context_epoch_id", None
                ),
                "degraded_sections": list(degraded_sections),
                "largest_sources": largest_sources,
            },
            agent_name=self.settings.name,
            agent_id=self.settings.id,
        )

    async def _record_provider_context_retry_suppressed_event(
        self,
        *,
        task_id: Optional[str],
        error: BaseException,
        decision: ProviderContextRetryDecision,
    ) -> None:
        """Record why UA refused to restart a rejected provider call."""

        recovery_attempt = decision.recovery_attempt
        details = {
            "reason": "provider_context_overflow_retry_suppressed",
            "suppression_reason": decision.reason,
            "error_preview": _compact_debug_preview(str(error), max_chars=1600),
            "total_recovery_attempt": getattr(recovery_attempt, "attempt", None),
            "max_total_recovery_attempts": getattr(
                recovery_attempt, "max_attempts", None
            ),
        }
        self.logger.warning(
            "[%s] event=provider_context_overflow_retry_suppressed task_id=%s reason=%s total_recovery_attempt=%s max_total_recovery_attempts=%s",
            self.settings.id,
            task_id or "unknown",
            decision.reason,
            details["total_recovery_attempt"],
            details["max_total_recovery_attempts"],
        )
        if not task_id:
            return
        await self.tasks.runtime.run(
            self.tasks.append_history_entry,
            task_id,
            "Provider context-overflow retry was suppressed to avoid an unsafe or unbounded reinvocation.",
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details=details,
            agent_name=self.settings.name,
            agent_id=self.settings.id,
        )

    async def _resolve_provider_context_retry(
        self,
        *,
        task_id: Optional[str],
        error: BaseException,
        budget_state: Dict[str, Any],
        provider_retry_attempt: int,
        tool_call_limit_handler: Any,
    ) -> tuple[bool, bool, ProviderContextRetryDecision]:
        """Resolve context retry policy and fail immediately for a handled denial.

        ``budget_state`` is the turn's own count of reinvocations
        (``_TurnState.context_retry_budget``).
        """

        tool_calls_started = self._model_failover_tool_activity_started(
            tool_call_limit_handler
        )
        decision = decide_provider_context_retry(
            budget_state,
            recovery_enabled=self._should_recover_context_overflow(),
            is_context_overflow=self._is_provider_context_overflow_error(error),
            tool_calls_started=tool_calls_started,
            provider_retry_attempt=provider_retry_attempt,
            max_provider_retry_attempts=self._max_provider_context_retry_attempts(),
            max_total_attempts=max_total_recovery_attempts(
                self.settings.inner_loop_context
            ),
        )
        if decision.handled and not decision.allowed:
            await self._record_provider_context_retry_suppressed_event(
                task_id=task_id, error=error, decision=decision
            )
            raise error
        return decision.allowed, tool_calls_started, decision

    async def _notify_if_conversation_summary_trimmed(
        self,
        *,
        compaction_result: Any,
        request: Optional[ContextAssemblyRequest],
    ) -> bool:
        if compaction_result is None or not getattr(compaction_result, "summary_trimmed", False):
            return False
        if request is None:
            return False
        context_engine = self._require_context()
        conversation_store = getattr(context_engine, "conversation_store", None)
        incoming_content = getattr(request, "incoming_content", None)
        incoming_meta = getattr(request, "incoming_meta", None)
        incoming_header = getattr(request, "incoming_header", None)
        return await CONVERSATION_FINALIZE_PORT.require().maybe_notify_conversation_summary_trimmed(
            conversation_store=conversation_store,
            conversation_id=getattr(incoming_meta, "conversation_id", None),
            compaction_result=compaction_result,
            task_id=getattr(incoming_content, "task_id", None),
            parent_task_id=getattr(incoming_content, "parent_task_id", None),
            msg_meta=incoming_meta,
            msg_header=incoming_header,
            agent_id=self.settings.id,
            agent_name=self.settings.name,
            publish=self.effects.publish,
            operations_runtime=self.tasks.runtime,
            logger=self.logger,
        )

    async def _run_off_lane_context_compaction(
        self,
        reason: ContextCompactionReason,
        request: ContextAssemblyRequest,
    ) -> Any:
        """Run overflow/recovery compaction off the task operations lane."""
        ctx = contextvars.copy_context()
        return await asyncio.to_thread(
            ctx.run,
            self._require_context().compact,
            reason,
            request,
        )

    async def _assemble_context_with_recovery(
        self,
        *,
        request: ContextAssemblyRequest,
        original_content: ContentType,
    ) -> AssembledContext:
        if self.context() is None:
            self.effects.create_context_engine()
        try:
            return await self.tasks.runtime.run(
                self._require_context().assemble, request
            )
        except ContextBudgetExceededError as initial_error:
            if not self._should_recover_context_overflow():
                raise
            last_error: ContextBudgetExceededError = initial_error
            history_task_id = self.effects.history_task_id_for_content(original_content)
            max_attempts = self._max_context_recovery_attempts()
            configured_degraded_sections = self._context_overflow_degrade_sections()
            for attempt in range(1, max_attempts + 1):
                compaction_result = None
                try:
                    compaction_result = await self._run_off_lane_context_compaction(
                        ContextCompactionReason.OVERFLOW_RECOVERY,
                        request,
                    )
                    await self._notify_if_conversation_summary_trimmed(
                        compaction_result=compaction_result,
                        request=request,
                    )
                except Exception as exc:
                    self.logger.warning(
                        "[%s] Context overflow compaction attempt failed: %s",
                        self.settings.id,
                        exc,
                    )

                degraded_sections: tuple[str, ...] = ()
                if attempt > 1 or not getattr(compaction_result, "compacted", False):
                    degraded_sections = configured_degraded_sections

                await self._record_context_overflow_recovery_event(
                    task_id=history_task_id,
                    attempt=attempt,
                    error=last_error,
                    compaction_result=compaction_result,
                    degraded_sections=degraded_sections,
                )
                retry_request = replace(
                    request,
                    recovery_attempt=attempt,
                    degraded_sections=degraded_sections,
                )
                try:
                    assembly = await self.tasks.runtime.run(
                        self._require_context().assemble, retry_request
                    )
                    assembly.warnings.append(
                        {
                            "warning": "context_overflow_recovered",
                            "attempt": attempt,
                            "context_epoch_id": getattr(
                                compaction_result, "context_epoch_id", None
                            ),
                            "degraded_sections": list(degraded_sections),
                        }
                    )
                    return assembly
                except ContextBudgetExceededError as retry_error:
                    last_error = retry_error
                    continue
            raise last_error

    def _take_optional_strands_snapshot(self) -> Any:
        config = merge_context_engine_config(self.settings.context_engine)
        snapshot_config = config.get("strands_state_snapshots") or {}
        if not isinstance(snapshot_config, dict):
            snapshot_config = {}
        enabled = snapshot_config.get("enabled", "auto")
        if enabled is False or str(enabled).strip().lower() in {
            "false",
            "off",
            "disabled",
        }:
            return None
        agent = self.model()
        take_snapshot = getattr(agent, "take_snapshot", None)
        if not callable(take_snapshot):
            return None
        try:
            return take_snapshot()
        except Exception as exc:
            self.logger.debug(
                "[%s] Optional Strands snapshot failed: %s", self.settings.id, exc
            )
            return None

    def _extract_comms_message(self, result: AgentResult) -> CommsMessage:
        """
        Extract a validated CommsMessage from a Strands AgentResult.

        Structured output is required; raw text is not a transport contract.
        """
        structured_output = getattr(result, "structured_output", None)
        if structured_output is not None:
            if isinstance(structured_output, CommsMessage):
                return structured_output
            if isinstance(structured_output, BaseModel):
                return CommsMessage.model_validate(structured_output.model_dump())
            return CommsMessage.model_validate(structured_output)

        raise RuntimeError("Strands result did not include structured_output.")

    def _structured_output_fallback_details(
        self, result: AgentResult
    ) -> Optional[Dict[str, Any]]:
        state = getattr(result, "state", None)
        if not isinstance(state, dict):
            return None
        details = state.get(RuntimeGuardrailsPlugin._STRUCTURED_FALLBACK_KEY)
        return details if isinstance(details, dict) else None

    def _structured_output_input_details(
        self, result: AgentResult
    ) -> Optional[Dict[str, Any]]:
        state = getattr(result, "state", None)
        if not isinstance(state, dict):
            return None
        details = state.get(RuntimeGuardrailsPlugin._STRUCTURED_LAST_INPUT_KEY)
        return details if isinstance(details, dict) else None

    def _apply_agent_result_transformer(
        self,
        incoming_content: ContentType,
        result: AgentResult,
    ) -> AgentResult:
        return self.effects.transform_result(incoming_content, result)

    def _model_failover_tool_activity_started(
        self,
        tool_call_limit_handler: Optional[ToolCallLimitCallbackHandler],
    ) -> bool:
        if (
            tool_call_limit_handler is not None
            and tool_call_limit_handler.tool_sequence
        ):
            return True
        messages = list(getattr(self.model(), "messages", []) or [])
        for message in messages[-12:]:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if isinstance(block, dict) and (
                    "toolUse" in block or "toolResult" in block
                ):
                    return True
        return False

    async def _record_reasoning_summary_repair_event(
        self,
        *,
        task_id: Optional[str],
        repair: ReasoningSummaryRepair,
        error: BaseException,
    ) -> None:
        self.logger.warning(
            "[%s] event=reasoning_summary_unsupported_repaired task_id=%s provider=%s model_id=%s requested_summary=%s override_path=%s yaml_path=%s backup_path=%s changed=%s action=retry_with_null",
            self.settings.id,
            task_id or "unknown",
            repair.provider,
            repair.model_id,
            repair.requested_summary,
            repair.override_path,
            repair.yaml_path,
            repair.backup_path,
            repair.changed,
        )
        if not task_id:
            return
        await self.tasks.runtime.run(
            self.tasks.append_history_entry,
            task_id,
            f"The provider rejected reasoning_summary={repair.requested_summary!r} for {repair.provider}/{repair.model_id}; the runtime ensured {repair.yaml_path}=null and is retrying the model call.",
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "event": "reasoning_summary_unsupported_repaired",
                "provider": repair.provider,
                "model_id": repair.model_id,
                "requested_summary": repair.requested_summary,
                "override_path": str(repair.override_path),
                "yaml_path": repair.yaml_path,
                "backup_path": str(repair.backup_path) if repair.backup_path else None,
                "changed": repair.changed,
                "error_preview": _compact_debug_preview(str(error), max_chars=1600),
            },
            agent_name=self.settings.name,
            agent_id=self.settings.id,
        )

    async def _notify_user_of_reasoning_summary_repair(
        self,
        *,
        repair: ReasoningSummaryRepair,
        task_id: Optional[str],
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
    ) -> bool:
        routing_key = str(getattr(msg_header, "response_routing_key", "") or "").strip()
        gateway_context = getattr(msg_meta, "gateway_context", None)
        send_message = self.effects.publish
        if not routing_key or gateway_context is None or not callable(send_message):
            self.logger.warning(
                "[%s] event=reasoning_summary_repair_notification_deferred task_id=%s reason=missing_gateway_route_or_context",
                self.settings.id,
                task_id or "unknown",
            )
            return False

        identity = "|".join(
            [
                str(task_id or ""),
                repair.provider,
                repair.model_id,
                repair.requested_summary,
                str(repair.override_path),
            ]
        )
        notification_id = f"reasoning_summary_repair_{hashlib.sha256(identity.encode()).hexdigest()[:16]}"
        gateway_context_copy = (
            gateway_context.model_copy(deep=True)
            if hasattr(gateway_context, "model_copy")
            else gateway_context
        )
        envelope = MessageEnvelope(
            msg_content=UserNotification(
                notification_id=notification_id,
                text=_reasoning_summary_repair_notice(repair),
                urgency="normal",
                reason="reasoning_summary_unsupported_repaired",
                source_task_id=task_id,
                source_agent_id=self.settings.id,
                source_agent_name=self.settings.name,
            ),
            msg_meta=MessageMeta(
                from_agent_name=self.settings.name,
                msg_correlation_id=getattr(msg_meta, "msg_correlation_id", None),
                conversation_id=getattr(msg_meta, "conversation_id", None),
                followup_to_task_id=task_id,
                objective_id=getattr(msg_meta, "objective_id", None),
                request_timezone=getattr(msg_meta, "request_timezone", None),
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=False,
                gateway_context=gateway_context_copy,
            ),
            msg_header=MessageHeader(
                from_agent_id=self.settings.id,
                to_routing_path=routing_key,
                response_routing_key=self.settings.id,
                idempotency_key=notification_id,
                agent_signature="",
            ),
        )
        try:
            await send_message(message=envelope, routing_key=routing_key)
            return True
        except Exception as exc:
            self.logger.warning(
                "[%s] event=reasoning_summary_repair_notification_failed task_id=%s error_type=%s error=%s",
                self.settings.id,
                task_id or "unknown",
                type(exc).__name__,
                exc,
            )
            return False

    def _configured_gateway_response_route(self: Any) -> Optional[str]:
        instance_config_path = str(self.settings.instance_config_path or "").strip()
        if not instance_config_path:
            return None
        try:
            from runtime_settings.instance_config import GatewayInstanceConfig

            config = GatewayInstanceConfig.load_for_process(instance_config_path)
        except Exception as exc:
            self.logger.warning(
                "[%s] event=model_provider_failover_notification_route_failed instance_config_path=%s error_type=%s error=%s",
                self.settings.id,
                instance_config_path,
                type(exc).__name__,
                exc,
            )
            return None
        return str(config.manager.response_queue_name or "").strip() or None

    def _model_failover_notification_route(
        self,
        *,
        msg_content: ContentType,
        msg_header: MessageHeader,
    ) -> Optional[str]:
        if isinstance(msg_content, Task) and msg_content.parent_task_id is None:
            direct_route = str(
                getattr(msg_header, "response_routing_key", "") or ""
            ).strip()
            if direct_route:
                return direct_route
        return self._configured_gateway_response_route()

    async def _notify_user_of_model_failover(
        self,
        *,
        outcome: model_failover_runtime.ModelFailoverOutcome,
        task_id: Optional[str],
        msg_content: ContentType,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
    ) -> bool:
        if not model_failover_runtime.is_provider_failover_outcome(outcome):
            return False
        if not self.effects.should_notify_user():
            return False

        gateway_context = getattr(msg_meta, "gateway_context", None)
        routing_key = self._model_failover_notification_route(
            msg_content=msg_content, msg_header=msg_header
        )
        send_message = self.effects.publish
        if gateway_context is None or not routing_key or not callable(send_message):
            self.logger.warning(
                "[%s] event=model_provider_failover_notification_deferred task_id=%s from_model=%s to_model=%s reason=missing_gateway_context_route_or_transport",
                self.settings.id,
                task_id or "unknown",
                outcome.from_candidate.key,
                outcome.to_candidate.key,
            )
            return False

        notification_id = _model_failover_notification_id(
            task_id=task_id,
            outcome=outcome,
        )
        gateway_context_copy = (
            gateway_context.model_copy(deep=True)
            if hasattr(gateway_context, "model_copy")
            else gateway_context
        )
        envelope = MessageEnvelope(
            msg_content=UserNotification(
                notification_id=notification_id,
                text=_model_failover_notification_text(outcome),
                urgency="normal",
                reason=MODEL_PROVIDER_FAILOVER_NOTIFICATION_REASON,
                source_task_id=task_id,
                source_agent_id=self.settings.id,
                source_agent_name=self.settings.name,
            ),
            msg_meta=MessageMeta(
                from_agent_name=self.settings.name,
                msg_correlation_id=notification_id,
                conversation_id=getattr(msg_meta, "conversation_id", None),
                followup_to_task_id=task_id,
                objective_id=getattr(msg_meta, "objective_id", None),
                request_timezone=getattr(msg_meta, "request_timezone", None),
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=False,
                gateway_context=gateway_context_copy,
            ),
            msg_header=MessageHeader(
                from_agent_id=self.settings.id,
                to_routing_path=routing_key,
                response_routing_key=self.settings.id,
                idempotency_key=notification_id,
                agent_signature="",
            ),
        )
        try:
            await send_message(message=envelope, routing_key=routing_key)
        except Exception as exc:
            self.logger.warning(
                "[%s] event=model_provider_failover_notification_failed task_id=%s notification_id=%s from_model=%s to_model=%s error_type=%s error=%s",
                self.settings.id,
                task_id or "unknown",
                notification_id,
                outcome.from_candidate.key,
                outcome.to_candidate.key,
                type(exc).__name__,
                exc,
            )
            return False

        self.logger.info(
            "[%s] event=model_provider_failover_notification_sent task_id=%s notification_id=%s from_model=%s to_model=%s",
            self.settings.id,
            task_id or "unknown",
            notification_id,
            outcome.from_candidate.key,
            outcome.to_candidate.key,
        )
        return True

    async def _recover_after_provider_failure(
        self,
        *,
        error: BaseException,
        task_id: Optional[str],
        tool_calls_started: bool,
        msg_content: ContentType,
        msg_header: MessageHeader,
        msg_meta: MessageMeta,
        tool_call_limit_handler: Any,
        turn_state: Optional[_TurnState] = None,
    ) -> bool:
        """Apply a configured fallback and report whether the turn should retry inline."""

        tried_candidates: Optional[frozenset[str]] = None
        if turn_state is not None:
            tried_set = getattr(turn_state, "failover_tried_candidates", None)
            if tried_set is None:
                tried_set = set()
                turn_state.failover_tried_candidates = tried_set
            failed_key = getattr(turn_state, "last_call_model_key", None)
            if not failed_key:
                provider = getattr(self.settings, "model_provider", None)
                model_id = getattr(self.settings, "model_id", None)
                if provider and model_id:
                    failed_key = f"{provider}/{model_id}"
            if failed_key:
                tried_set.add(failed_key)
            tried_candidates = frozenset(tried_set)

        outcome = await self.effects.handle_provider_failure(
            error=error,
            task_id=task_id,
            tool_calls_started=tool_calls_started,
            tried_candidates=tried_candidates,
        )
        if outcome is None:
            return False

        if turn_state is not None:
            # C125: For inline retries, flush the failed pre-failover call FIRST without
            # failover_* so the subsequent retried call records the single failover event.
            # For requeue failovers, attach failover_* onto the failed call itself and emit ONCE.
            failover_from = getattr(outcome.from_candidate, "key", None)
            failover_to = getattr(outcome.to_candidate, "key", None)
            failover_reason = (
                getattr(outcome, "selection_reason", None)
                or getattr(outcome, "reason", None)
                or getattr(outcome, "notice", None)
            )
            if outcome.retry_inline:
                self._flush_pending_failed_call_telemetry(turn_state)
            turn_state.failover_occurred = True
            turn_state.failover_from_model = failover_from
            turn_state.failover_to_model = failover_to
            turn_state.failover_reason = failover_reason

        is_peer_answer = (
            bool(turn_state.is_peer_answer_turn)
            if turn_state is not None
            else _is_peer_question_answer_turn(msg_content, msg_meta)
        )
        if not is_peer_answer:
            await self._notify_user_of_model_failover(
                outcome=outcome,
                task_id=task_id,
                msg_content=msg_content,
                msg_header=msg_header,
                msg_meta=msg_meta,
            )
        if outcome.retry_inline:
            self.effects.reset_llm_conversation()
            self.effects.refresh_skills_plugins()
            self._take_optional_strands_snapshot()
            if tool_call_limit_handler is not None:
                tool_call_limit_handler.cancel_callback = getattr(
                    self.model(), "cancel", None
                )
            return True

        if is_peer_answer:
            # Never requeue or alter the worker's own local task for a colleague's peer question.
            return False

        # Save executed tool calls BEFORE requeuing at the front of the queue so
        # the resumed turn knows what already ran and does not repeat side effects.
        work_turn = turn_state
        if work_turn is None:
            work_turn = _TurnState(
                msg_content=msg_content,
                msg_header=msg_header,
                msg_meta=msg_meta,
            )
            work_turn.active_task_id = task_id
            work_turn.turn_decision_tool_name = ""
        elif getattr(work_turn, "active_task_id", None) is None and task_id:
            work_turn.active_task_id = task_id
        await self._record_turn_work(
            work_turn,
            decision=None,
            ended_by=ENDED_BY_FAILOVER_REQUEUE,
        )

        if await self.effects.requeue_task_after_failover(
            task_id=task_id, outcome=outcome, error=error
        ):
            # F7/C125: Flush the failed model call's pending telemetry row ONCE with failover_*
            # attached (never emitting a second phantom row); fall back only if called directly
            # without _invoke_model populating pending_failed_call_telemetry.
            if turn_state is not None:
                if not self._flush_pending_failed_call_telemetry(turn_state):
                    elapsed_ms = (
                        (time.monotonic() - turn_state.invocation_started) * 1000.0
                        if hasattr(turn_state, "invocation_started")
                        else 0.0
                    )
                    self._emit_turn_telemetry(
                        turn_state,
                        turn_id=f"{turn_state.telemetry_turn_id}_requeue_{uuid4().hex[:8]}",
                        metrics_source=None,
                        metrics_before=None,
                        elapsed_ms=elapsed_ms,
                        first_token_ms=None,
                        tool_seq_delta=None,
                        outcome="failed",
                        error_kind=type(error).__name__,
                        provider=getattr(outcome.from_candidate, "provider", None),
                        model_id=getattr(outcome.from_candidate, "model_id", None),
                    )
            raise model_failover_runtime.ProviderFailoverRequeued(
                outcome.notice
            ) from error
        return False

    async def process_llm_interaction(
        self, msg_content: ContentType, msg_header: MessageHeader, msg_meta: MessageMeta
    ) -> ContentType:
        """Execute one turn through explicit preparation, model, and result phases."""
        completed_session = await self._finish_checkpointed_work_session(
            msg_content, msg_header, msg_meta
        )
        if completed_session is not None:
            return completed_session
        turn = _TurnState(msg_content, msg_header, msg_meta)
        current_work = TURN_CONTEXT_PORT.require().current_task_work() if TURN_CONTEXT_PORT.is_bound() else None
        prior_peer_answer_flag = bool(current_work.peer_answer_turn) if current_work is not None else False
        if current_work is not None and turn.is_peer_answer_turn:
            current_work.peer_answer_turn = True
        # C30: Keep the steering turn-active window open across context assembly,
        # model invocation, AND _complete_turn decision commit so a hold arriving
        # mid-preparation or mid-commit never reports 'idle between turns'.
        steering_task_id = self.effects.history_task_id_for_content(msg_content)
        self.effects.mark_steering_turn_active(steering_task_id)
        try:
            try:
                early_response = await self._prepare_turn(turn)
            except BaseException:
                self.effects.clear_active_execution_context()
                raise
            if early_response is not None:
                # A turn that pauses before the model runs gives back a person's model too.
                self.effects.clear_active_execution_context()
                return early_response
            try:
                content = await self._run_prepared_turn(turn)
                if not turn.start_notes_handed_over:
                    await self._release_turn_start_state(turn)
                return content
            except asyncio.CancelledError:
                await self._end_tool_work_of_cancelled_turn(turn)
                raise
            finally:
                self.effects.clear_active_execution_context()
        finally:
            if current_work is not None:
                current_work.peer_answer_turn = prior_peer_answer_flag
            self.effects.mark_steering_turn_ended(turn.active_task_id or steering_task_id)

    async def _release_turn_start_state(self, turn: _TurnState) -> None:
        """Release what this turn read, for a result saved outside the outbox.

        A turn's decision normally reaches the outbox, which releases the notes
        with its batch in one save (``TurnStartNotes``). This covers results
        saved elsewhere (a budget pause, a work-session yield), once saved.
        Before 2026-10-17 the notes were removed at turn start, so a turn
        cancelled at shutdown lost them; a delegation repeated by a later turn
        is not deduplicated, so they must not outlive the decision either.
        """
        await self._release_start_notes(turn.start_notes, turn.active_task_id)

    async def _release_start_notes(self, notes: TurnStartNotes | None, task_id: Optional[str]) -> None:
        if notes is None:
            return
        try:
            await self.tasks.runtime.run(self.tasks.release_turn_start_notes, notes)
        except Exception:
            self.logger.exception(
                "Could not remove the note a finished turn read; the next turn reads it again. "
                "event=turn_start_state_release_failed agent_id=%s task_id=%s",
                self.settings.id,
                task_id,
            )

    @staticmethod
    def _accumulate_readonly_subagent_usage(
        turn: _TurnState,
        invocation_state: Optional[dict[str, Any]],
    ) -> None:
        """Sum one call's read-only sub-agent usage into ``turn.accumulated_readonly_subagent_usage``."""

        if not isinstance(invocation_state, dict):
            return
        req_state = invocation_state.get("request_state")
        if not isinstance(req_state, dict):
            return
        usage = req_state.get("readonly_subagent_usage")
        if not isinstance(usage, dict) or int(usage.get("runs") or 0) <= 0:
            return
        acc = getattr(turn, "accumulated_readonly_subagent_usage", None)
        if not isinstance(acc, dict):
            acc = {}
            turn.accumulated_readonly_subagent_usage = acc
        for key in ("runs", "steps", "tool_calls", "input_tokens", "output_tokens", "total_tokens"):
            acc[key] = int(acc.get(key) or 0) + int(usage.get(key) or 0)

    @staticmethod
    def _post_invocation_state(turn: _TurnState) -> Optional[dict[str, Any]]:
        """Return the latest call's invocation_state copy with turn-wide sub-agent usage merged."""

        base: Optional[dict[str, Any]] = None
        last_state = getattr(turn, "last_call_invocation_state", None)
        if isinstance(last_state, dict):
            base = last_state
        else:
            invoke_kwargs = getattr(turn, "invoke_kwargs", None)
            if isinstance(invoke_kwargs, dict):
                base_state = invoke_kwargs.get("invocation_state")
                if isinstance(base_state, dict):
                    base = base_state
        acc = getattr(turn, "accumulated_readonly_subagent_usage", None)
        if not isinstance(acc, dict) or int(acc.get("runs") or 0) <= 0:
            return base
        merged = dict(base) if isinstance(base, dict) else {}
        req_state = merged.get("request_state")
        merged_req = dict(req_state) if isinstance(req_state, dict) else {}
        merged_req["readonly_subagent_usage"] = {
            "runs": int(acc.get("runs") or 0),
            "steps": int(acc.get("steps") or 0),
            "tool_calls": int(acc.get("tool_calls") or 0),
            "input_tokens": int(acc.get("input_tokens") or 0),
            "output_tokens": int(acc.get("output_tokens") or 0),
            "total_tokens": int(acc.get("total_tokens") or 0),
        }
        merged["request_state"] = merged_req
        return merged

    async def _run_prepared_turn(self, turn: _TurnState) -> ContentType:
        """Run and recover inside the cancellation owner, including error-handler awaits."""

        try:
            await self._prepare_invocation(turn)
            await self._invoke_model(turn)
            return await self._complete_turn(turn)
        except ToolCallLimitExceeded as e:
            await self._write_context_debug_post_turn(
                request=turn.context_request,
                assembly=turn.assembly,
                dump_dir=turn.context_debug_dump_dir,
                result=turn.result,
                parsed_content=turn.content,
                after_action_report=turn.after_action_report,
                error=e,
                invocation_state=self._post_invocation_state(turn),
            )
            if turn.is_peer_answer_turn:
                raise
            await self.effects.record_tool_call_limit_exceeded(
                msg_content=turn.msg_content, limit_error=e
            )
            trigger = RecoverablePauseTrigger.TOOL_CALL_BUDGET_EXCEEDED
            task_info = (
                await self.tasks.runtime.run(
                    self.tasks.get_task_info, turn.active_task_id
                )
                if turn.active_task_id
                else None
            )
            if (
                task_info is not None
                and (not turn.partial_finalization_requested)
                and (
                    self.effects.runtime_budget_policy_mode()
                    == RuntimeBudgetPolicyMode.USER_GUIDED.value
                )
                and self.effects.runtime_budget_trigger_enabled(trigger)
                and (
                    await self.tasks.runtime.run(
                        self.tasks.count_recoverable_pauses, task_info.task.task_id
                    )
                    < self.effects.max_user_guided_pauses_per_task()
                )
            ):
                friendly_reason = self.effects.friendly_budget_reason(
                    trigger=trigger, msg_content=turn.msg_content, limit_error=e
                )
                if (
                    isinstance(turn.msg_content, Task)
                    and turn.msg_content.parent_task_id
                ):
                    return await self.effects.send_paused_subtask_response(
                        task_request=turn.msg_content,
                        msg_header=turn.msg_header,
                        msg_meta=turn.msg_meta,
                        error_message=f"Recoverable runtime pause: {friendly_reason}.",
                        trigger=trigger,
                    )
                return await self.effects.send_runtime_pause_query(
                    task_info=task_info,
                    trigger=trigger,
                    friendly_reason=friendly_reason,
                    base_tool_call_limit=e.max_tool_calls,
                )
            raise
        except ValidationError as e:
            await self._write_context_debug_post_turn(
                request=turn.context_request,
                assembly=turn.assembly,
                dump_dir=turn.context_debug_dump_dir,
                result=turn.result,
                parsed_content=turn.content,
                after_action_report=turn.after_action_report,
                error=e,
                invocation_state=self._post_invocation_state(turn),
            )
            self.logger.error(
                f"[{self.settings.id}] Failed to parse LLM response as CommsMessage: {e}"
            )
            raise
        except model_failover_runtime.ProviderFailoverRequeued as e:
            await self._write_context_debug_post_turn(
                request=turn.context_request,
                assembly=turn.assembly,
                dump_dir=turn.context_debug_dump_dir,
                result=turn.result,
                parsed_content=turn.content,
                after_action_report=turn.after_action_report,
                error=e,
                invocation_state=self._post_invocation_state(turn),
            )
            raise
        except Exception as e:
            await self._write_context_debug_post_turn(
                request=turn.context_request,
                assembly=turn.assembly,
                dump_dir=turn.context_debug_dump_dir,
                result=turn.result,
                parsed_content=turn.content,
                after_action_report=turn.after_action_report,
                error=e,
                invocation_state=self._post_invocation_state(turn),
            )
            if isinstance(
                e,
                (
                    ModelReplyUnfinished,
                    ProviderTimeoutError,
                    UnroutableTaskInterruptError,
                    TaskWaitLimitReached,
                    TurnActionRefused,
                ),
            ):
                # The task owner records and reports this classified failure once.
                raise
            classified = classify_provider_error(e)
            if classified.connectivity:
                connectivity_error = self._provider_connectivity_failure(e)
                self.logger.error(
                    "[%s] event=model_provider_connectivity_failure task_id=%s provider=%s model_id=%s endpoint_host=%s error_type=%s",
                    self.settings.id,
                    turn.active_task_id,
                    self.settings.model_provider,
                    self.settings.model_id,
                    self._configured_provider_endpoint_host(),
                    type(e).__name__,
                )
                raise connectivity_error from e
            if turn.is_peer_answer_turn:
                raise
            trigger = RecoverablePauseTrigger.PROVIDER_OVERLOADED
            task_info = (
                await self.tasks.runtime.run(
                    self.tasks.get_task_info, turn.active_task_id
                )
                if turn.active_task_id
                else None
            )
            if (
                classified.overload
                and task_info is not None
                and isinstance(turn.msg_content, Task)
                and turn.msg_content.parent_task_id
            ):
                # Delegated work waits out the limit and retries without asking
                # anyone; it raises a hand-off or a typed failure
                # (custom_agents.provider_limits).
                await self.effects.handle_delegated_provider_limit(task_info=task_info, error=e)
            if (
                classified.overload
                and task_info is not None
                and self.effects.runtime_budget_trigger_enabled(trigger)
                and (
                    await self.tasks.runtime.run(
                        self.tasks.count_recoverable_pauses, task_info.task.task_id
                    )
                    < self.effects.max_user_guided_pauses_per_task()
                )
            ):
                friendly_reason = self.effects.friendly_budget_reason(
                    trigger=trigger,
                    msg_content=turn.msg_content,
                    detail=_provider_overload_error_summary(e),
                )
                self.logger.warning(
                    "[%s] Provider overload while processing task %s; asking requester how to proceed.",
                    self.settings.id,
                    task_info.task.task_id,
                )
                if (
                    isinstance(turn.msg_content, Task)
                    and turn.msg_content.parent_task_id
                ):
                    return await self.effects.send_paused_subtask_response(
                        task_request=turn.msg_content,
                        msg_header=turn.msg_header,
                        msg_meta=turn.msg_meta,
                        error_message=f"Recoverable provider overload: {friendly_reason}.",
                        trigger=trigger,
                    )
                return await self.effects.send_runtime_pause_query(
                    task_info=task_info,
                    trigger=trigger,
                    friendly_reason=friendly_reason,
                    base_tool_call_limit=self.effects.resolved_max_tool_calls_per_task(),
                )
            self.logger.exception(f"[{self.settings.id}] Error in LLM interaction: {e}")
            raise
    async def _finish_checkpointed_work_session(
        self, content: ContentType, header: MessageHeader, meta: MessageMeta,
    ) -> ContentType | None:
        """A resumed session root closes from its checkpoint without more model work."""
        if not isinstance(content, Task) or content.task_type != MessageMetaType.REQUEST or not meta.objective_work_session_id:
            return None
        coordinator = self.tasks.objective_work_coordinator
        if coordinator is None:
            return None
        session = await self.tasks.runtime.run(
            coordinator.session_for_meta, meta.objective_work_session_id,
        )
        if (
            session is None or session.task_id != content.task_id
            or session.status != ObjectiveWorkSessionStatus.CHECKPOINTED
            or not session.checkpoint_id
        ):
            return None
        decision = await self.tasks.runtime.run(
            self.effects.prepare_objective_work_completion, content, meta, session,
        )
        return await self.effects.execute_turn_decision_outbox(
            decision=decision, incoming_content=content,
            incoming_header=header, incoming_meta=meta,
            structured_output_details=None,
        )

    async def _prepare_turn(self, turn: _TurnState) -> ContentType | None:
        self.effects.refresh_runtime_llm_selection()
        isolated_recovery_task = (
            isinstance(turn.msg_content, Task)
            and turn.msg_content.task_type == MessageMetaType.REQUEST
            and await self.tasks.runtime.run(
                self.tasks.is_isolated_recovery_task, turn.msg_content.task_id
            )
        )
        plan_step_task = (
            isinstance(turn.msg_content, Task)
            and turn.msg_content.task_type == MessageMetaType.REQUEST
            and await self.tasks.runtime.run(
                self.tasks.is_plan_step_task, turn.msg_content.task_id
            )
        )
        turn.prompt_content = turn.msg_content
        turn.prompt_meta = turn.msg_meta
        if (isolated_recovery_task or plan_step_task) and isinstance(
            turn.msg_content, Task
        ):
            prompt_task = turn.msg_content.model_copy(deep=True)
            prompt_task.task_id = (
                "current_recovery_task"
                if isolated_recovery_task
                else "current_plan_step_task"
            )
            prompt_task.parent_task_id = None
            prompt_task.task_state = []
            prompt_task.execution_history = []
            prompt_task.execution_digest = None
            prompt_task.task_plan = None
            turn.prompt_content = prompt_task
            turn.prompt_meta = turn.msg_meta.model_copy(deep=True)
            turn.prompt_meta.msg_correlation_id = (
                "current_recovery_correlation"
                if isolated_recovery_task
                else "current_plan_step_correlation"
            )
            turn.prompt_meta.conversation_id = (
                "current_recovery_conversation"
                if isolated_recovery_task
                else "current_plan_step_conversation"
            )
            turn.prompt_meta.followup_to_task_id = None
            turn.prompt_meta.gateway_context = None
        llm_msg = CommsMessage(
            msg_content=turn.prompt_content, msg_meta=turn.prompt_meta
        )
        user_message = llm_msg.model_dump_json()
        if self.context() is None:
            self.effects.create_context_engine()
        turn.active_task_id = self.effects.history_task_id_for_content(turn.msg_content)
        # Before assembly, so the prompt budget uses the window of the model this turn runs on.
        self.effects.select_turn_model(turn.active_task_id)
        (
            turn.work_coordinator,
            turn.work_session,
        ) = await self._resolve_objective_work_context(
            turn.msg_meta, turn.active_task_id
        )
        turn.turn_decision_model = self._turn_decision_structured_output_model()
        turn.turn_decision_tool_name = turn.turn_decision_model.__name__
        await self.effects.refresh_shared_work_count(turn.msg_meta, turn.active_task_id)
        turn.context_request = ContextAssemblyRequest(
            incoming_content=turn.prompt_content,
            incoming_header=turn.msg_header,
            incoming_meta=turn.prompt_meta,
            identity_meta=turn.msg_meta,
            execution_task_id=turn.active_task_id,
            incoming_message_json=user_message,
            isolated_recovery_task=isolated_recovery_task,
            plan_step_task=plan_step_task,
            provider_prompt_suffix=_turn_decision_initial_guidance(
                turn.turn_decision_tool_name
            ),
        )
        # Conditional pre-turn System 1 ambiguity router runs ONCE off the storage lane
        # before context assembly so overflow recovery reuses the verified route without re-calling.
        ambiguity_route = await self.effects.resolve_ambiguity_route(
            turn.context_request
        )
        if ambiguity_route is not None:
            turn.context_request = replace(
                turn.context_request, ambiguity_route_result=ambiguity_route
            )
        try:
            turn.assembly = await self._assemble_context_with_recovery(
                request=turn.context_request, original_content=turn.msg_content
            )
        except ContextBudgetExceededError as e:
            if turn.is_peer_answer_turn:
                raise
            trigger = RecoverablePauseTrigger.CONTEXT_BUDGET_EXCEEDED
            task_info = (
                await self.tasks.runtime.run(
                    self.tasks.get_task_info, turn.active_task_id
                )
                if turn.active_task_id
                else None
            )
            if (
                task_info is not None
                and self.effects.runtime_budget_policy_mode()
                == RuntimeBudgetPolicyMode.USER_GUIDED.value
                and self.effects.runtime_budget_trigger_enabled(trigger)
                and (
                    await self.tasks.runtime.run(
                        self.tasks.count_recoverable_pauses, task_info.task.task_id
                    )
                    < self.effects.max_user_guided_pauses_per_task()
                )
            ):
                friendly_reason = self.effects.friendly_budget_reason(
                    trigger=trigger, msg_content=turn.msg_content, detail=str(e)
                )
                if (
                    isinstance(turn.msg_content, Task)
                    and turn.msg_content.parent_task_id
                ):
                    return await self.effects.send_paused_subtask_response(
                        task_request=turn.msg_content,
                        msg_header=turn.msg_header,
                        msg_meta=turn.msg_meta,
                        error_message=f"Recoverable runtime pause: {friendly_reason}.",
                        trigger=trigger,
                    )
                return await self.effects.send_runtime_pause_query(
                    task_info=task_info,
                    trigger=trigger,
                    friendly_reason=friendly_reason,
                    base_tool_call_limit=self.effects.resolved_max_tool_calls_per_task(),
                )
            raise
        _remember_context_assembly(turn.assembly)
        turn.full_prompt = turn.assembly.prompt
        turn.context_debug_dump_dir = None
        self.logger.info(
            f"[{self.settings.id}] Invoking Strands Agent with prompt length: {len(turn.full_prompt)} chars"
        )
        turn.tool_stop = self.effects.set_active_execution_context(turn.active_task_id)
        return None

    async def _prepare_invocation(self, turn: _TurnState) -> None:
        self.effects.ensure_fresh_strands_agent_for_new_turn(
            task_id=turn.active_task_id
        )
        self.effects.reset_llm_conversation()
        self.effects.refresh_skills_plugins()
        self._take_optional_strands_snapshot()
        self.logger.debug(
            f"[{self.settings.id}] self.strands_runtime.strands_agent ID = {id(self.model())}"
        )
        turn.invoke_kwargs = {
            "structured_output_model": turn.turn_decision_model,
            "structured_output_prompt": self._turn_decision_structured_output_prompt(),
            "invocation_state": {
                RuntimeGuardrailsPlugin._TURN_DECISION_CONTEXT_KEY: {
                    "agent_id": self.settings.id,
                    "named_agent_type": self.settings.named_agent_type,
                    "task_id": turn.active_task_id,
                    "correlation_id": getattr(
                        turn.msg_meta, "msg_correlation_id", None
                    ),
                    "conversation_id": getattr(turn.msg_meta, "conversation_id", None),
                    "provider": self.settings.model_provider,
                    "model_id": self.settings.model_id,
                    "expected_tool_name": turn.turn_decision_tool_name,
                },
                CONTEXT_DEBUG_DUMP_INVOCATION_KEY: {
                    "agent_id": self.settings.id,
                    "agent_name": self.settings.name,
                    "named_agent_type": self.settings.named_agent_type,
                    "task_id": getattr(
                        turn.context_request.incoming_content, "task_id", None
                    )
                    or turn.active_task_id,
                    "correlation_id": getattr(
                        turn.msg_meta, "msg_correlation_id", None
                    ),
                    "conversation_id": getattr(turn.msg_meta, "conversation_id", None),
                    "provider": self.settings.model_provider,
                    "model_id": self.settings.model_id,
                },
            },
        }
        callbacks: List[Callable[..., None]] = []
        existing_callback = getattr(self.model(), "callback_handler", None)
        if callable(existing_callback):
            callbacks.append(existing_callback)
        tool_call_limit = self.effects.resolved_max_tool_calls_per_task()
        turn.tool_call_limit_handler = None
        turn.runtime_instruction_parts = []
        if turn.is_peer_answer_turn:
            # Peer-question answer turns must never read, consume, or inject local-task
            # resume directives, partial tool-call limits, or steering/intent state.
            turn.start_notes = None
            turn.partial_finalization_requested = False
        else:
            runtime_resume_directive = await self.tasks.runtime.run(
                self.tasks.read_runtime_resume_directive, turn.active_task_id
            )
            partial_tool_call_limit = await self.tasks.runtime.run(
                self.tasks.read_partial_tool_call_limit, turn.active_task_id
            )
            turn.start_notes = TurnStartNotes.read(
                turn.active_task_id, runtime_resume_directive, partial_tool_call_limit
            )
            turn.partial_finalization_requested = partial_tool_call_limit is not None
            if partial_tool_call_limit is not None:
                tool_call_limit = partial_tool_call_limit
            if turn.work_session is not None:
                tool_call_limit = await _apply_objective_work_invocation_limits(
                    coordinator=turn.work_coordinator,
                    runtime=self.tasks.runtime,
                    session=turn.work_session,
                    invoke_kwargs=turn.invoke_kwargs,
                    runtime_instruction_parts=turn.runtime_instruction_parts,
                    explicit_tool_call_limit=partial_tool_call_limit,
                )
            if runtime_resume_directive:
                turn.runtime_instruction_parts.append(runtime_resume_directive)
            queued_guidance = await self.effects.consume_pending_proactive_guidance_message(
                turn.active_task_id
            )
            if queued_guidance:
                turn.runtime_instruction_parts.append(
                    f"Runtime mid-turn requester steering was received before this task turn resumed. Treat this requester input as authoritative and update the task objective accordingly:\n{queued_guidance}"
                )
            if self.effects.is_steering_hold_timed_out_locally(turn.active_task_id):
                from ua_kernel.agent_constants import HOLD_ENDED_WITHOUT_WORD_NOTE

                turn.runtime_instruction_parts.append(
                    f"Runtime steering hold notice: {HOLD_ENDED_WITHOUT_WORD_NOTE}"
                )
            lead_steering_context = await self.effects.build_lead_steering_context(
                turn.active_task_id
            )
            if lead_steering_context:
                turn.runtime_instruction_parts.append(lead_steering_context)
            worker_intent_context = await self.effects.build_worker_intent_context(
                turn.active_task_id
            )
            if worker_intent_context:
                turn.runtime_instruction_parts.append(worker_intent_context)
            if turn.partial_finalization_requested:
                turn.runtime_instruction_parts.append(
                    "Runtime partial-result instruction: the requester asked for the best partial result(s) now. Use existing evidence and task history; avoid broad new research or exploratory tool use. Return the clearest useful partial answer you can."
                )
        if turn.runtime_instruction_parts:
            turn.assembly = self._append_provider_prompt_suffix(
                turn.assembly,
                text="\n".join(turn.runtime_instruction_parts),
                name="runtime_turn_instructions",
                source="UniversalAgent.process_llm_interaction",
            )
            turn.full_prompt = turn.assembly.prompt
        if tool_call_limit is not None:
            turn.tool_call_limit_handler = ToolCallLimitCallbackHandler(
                max_tool_calls=tool_call_limit,
                raise_on_exceeded=False,
                cancel_callback=None
                if turn.work_session is not None
                else getattr(self.model(), "cancel", None),
                resolve_name=self.resolve_tool_name,
            )
            callbacks.append(turn.tool_call_limit_handler)
        terminal_reasoning_enabled = self._terminal_reasoning_enabled()
        model_diagnostics = self._terminal_reasoning_model_diagnostics()
        self.logger.info(
            "[%s] Terminal reasoning effective state: task_id=%s enabled=%s provider=%s model_id=%s stream=%s reasoning_effort=%s reasoning_summary=%s litellm_api_mode=%s model_adapter=%s model_config_model_id=%s model_config_stream=%s model_config_reasoning_effort=%s model_config_reasoning_summary=%s stderr_isatty=%s stderr_type=%s model_config_params=%s",
            self.settings.id,
            turn.active_task_id or "-",
            terminal_reasoning_enabled,
            self.settings.model_provider,
            self.settings.model_id,
            self.settings.stream,
            self.settings.reasoning_effort,
            self.settings.reasoning_summary,
            self.settings.litellm_api_mode,
            model_diagnostics.get("model_adapter"),
            model_diagnostics.get("model_config_model_id"),
            model_diagnostics.get("model_config_stream"),
            model_diagnostics.get("model_config_reasoning_effort"),
            model_diagnostics.get("model_config_reasoning_summary"),
            getattr(sys.stderr, "isatty", lambda: False)(),
            type(sys.stderr).__name__,
            _compact_debug_preview(
                model_diagnostics.get("model_config_params"), max_chars=800
            ),
        )
        callback_factory = TURN_CALLBACK_FACTORY_PORT.require()
        if terminal_reasoning_enabled:
            callbacks.append(callback_factory.create_terminal_reasoning_handler())
            callbacks.append(
                callback_factory.create_terminal_reasoning_diagnostics_handler(
                    logger=self.logger,
                    agent_id=self.settings.id,
                    task_id=turn.active_task_id,
                )
            )
        turn.telemetry_turn_id = f"turn_{uuid4().hex}"
        turn.first_token_tracker = _FirstTokenTracker()
        callbacks.append(turn.first_token_tracker)
        callbacks.append(
            callback_factory.create_activity_phase_handler(
                emit_activity=self.effects.emit_activity_event,
                task_id=turn.active_task_id,
                resolve_name=self.resolve_tool_name,
                is_team_lead=self.settings.is_team_lead,
            )
        )
        turn.callback_handler = CompositeCallbackHandler(*callbacks)
        telemetry_ctx, ua_span_attrs = self._safe_telemetry_prep(turn)
        turn.telemetry_context = telemetry_ctx
        turn.span_attributes = {
            "team_id": self.settings.team_id or "",
            "agent_id": self.settings.id,
            "named_agent_type": self.settings.named_agent_type or "",
            "correlation_id": getattr(turn.msg_meta, "msg_correlation_id", None) or "",
            "task_id": getattr(turn.msg_content, "task_id", None) or "",
            "conversation_id": getattr(turn.msg_meta, "conversation_id", None) or "",
            **ua_span_attrs,
        }

    def _safe_telemetry_prep(self, turn: _TurnState) -> tuple[Any, dict[str, str]]:
        """Resolve telemetry context & ``ua.*`` span attributes without ever failing a turn (C84, C86)."""

        from custom_agents.telemetry_capture import build_ua_trace_attributes_from_context
        from ua_kernel.telemetry_context import TelemetryContext

        task_id = getattr(turn.msg_content, "task_id", None) or turn.active_task_id
        parent_task_id = getattr(turn.msg_content, "parent_task_id", None)
        objective_id = getattr(turn.work_session, "objective_id", None) or getattr(
            turn.msg_meta, "objective_id", None
        )
        fallback_ctx = TelemetryContext(
            visibility_scope="private_unowned",
            owner_canonical_user_id=None,
            team_id=self.settings.team_id,
            conversation_id=getattr(turn.msg_meta, "conversation_id", None),
            top_level_task_id=task_id,
            task_id=task_id,
            parent_task_id=parent_task_id,
            objective_id=objective_id,
            agent_id=self.settings.id,
            agent_name=self.settings.name,
            named_agent_type=self.settings.named_agent_type,
        )
        try:
            resolved = self.effects.resolve_telemetry_context(
                task_id=task_id,
                msg_meta=turn.msg_meta,
                msg_content=turn.msg_content,
                objective_id=objective_id,
            )
            if isinstance(resolved, TelemetryContext):
                return resolved, build_ua_trace_attributes_from_context(
                    resolved, turn_id=turn.telemetry_turn_id
                )
            return fallback_ctx, {}
        except Exception:  # noqa: BLE001 - telemetry preparation must never alter turn outcomes
            self.logger.warning(
                "[%s] Failed to prepare telemetry context; falling back to private_unowned. "
                "event=telemetry_turn_prep_error",
                self.settings.id,
                exc_info=True,
            )
            return fallback_ctx, {}

    def _emit_turn_telemetry(
        self,
        turn: _TurnState,
        *,
        turn_id: str,
        outcome: str,
        error_kind: Optional[str] = None,
        metrics_source: Any = None,
        metrics_before: Any = None,
        elapsed_ms: int = 0,
        first_token_ms: Optional[int] = None,
        tool_seq_delta: Optional[int] = None,
        provider: Optional[str] = None,
        model_id: Optional[str] = None,
        invocation_state: Optional[dict[str, Any]] = None,
    ) -> None:
        try:
            from custom_agents.telemetry_capture import build_turn_record, extract_strands_turn_usage
            from ua_kernel.telemetry_context import TelemetryContext

            ctx = turn.telemetry_context
            if not isinstance(ctx, TelemetryContext):
                ctx, _ = self._safe_telemetry_prep(turn)
            usage = extract_strands_turn_usage(metrics_source, before=metrics_before)
            tool_count = usage["tool_call_count"]
            if tool_count is None:
                tool_count = tool_seq_delta
            elif tool_seq_delta is not None and tool_count == 0 and tool_seq_delta > 0:
                tool_count = tool_seq_delta
            effective_first_token_ms = (
                first_token_ms if first_token_ms is not None else usage["first_token_ms"]
            )
            resolved_provider = provider or self.settings.model_provider
            resolved_model_id = model_id or self.settings.model_id
            effective_invocation_state = (
                invocation_state
                if invocation_state is not None
                else self._post_invocation_state(turn)
            )
            checks_summary = summarize_prompt_cache_checks(effective_invocation_state)
            manifest = getattr(getattr(turn, "assembly", None), "manifest", None)
            offloaded_count = count_offloaded_tool_events(effective_invocation_state)
            manifest_payload: Optional[dict[str, Any]] = None
            if manifest is not None:
                manifest_payload = update_context_manifest_offloaded(
                    manifest, offloaded_count=offloaded_count
                ).to_dict()
            cache_cost = compute_cache_cost_telemetry(
                provider=resolved_provider,
                model_id=resolved_model_id,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                total_tokens=usage["total_tokens"],
                cache_read_tokens=usage["cache_read_tokens"],
                cache_write_tokens=usage["cache_write_tokens"],
                cache_ttl=checks_summary.get("cache_ttl"),
                stable_block_tokens=(
                    manifest.stable_block_tokens if manifest is not None else None
                ),
                dynamic_block_tokens=(
                    manifest.dynamic_block_tokens if manifest is not None else None
                ),
                model_calls=checks_summary.get("model_calls") or usage["cycle_count"],
                stable_boundary_applied=bool(
                    checks_summary.get("stable_boundary_applied", False)
                ),
            )
            telemetry_metadata: dict[str, Any] = {
                "prompt_cache": {
                    **cache_cost,
                    "checks": checks_summary,
                }
            }
            if manifest_payload is not None:
                telemetry_metadata["context_manifest"] = manifest_payload
            req_state = (
                effective_invocation_state.get("request_state")
                if isinstance(effective_invocation_state, dict)
                else None
            )
            subagent_usage = (
                req_state.get("readonly_subagent_usage")
                if isinstance(req_state, dict)
                else None
            )
            if isinstance(subagent_usage, dict) and int(subagent_usage.get("runs") or 0) > 0:
                telemetry_metadata["readonly_subagent_usage"] = {
                    "runs": int(subagent_usage.get("runs") or 0),
                    "steps": int(subagent_usage.get("steps") or 0),
                    "tool_calls": int(subagent_usage.get("tool_calls") or 0),
                    "input_tokens": int(subagent_usage.get("input_tokens") or 0),
                    "output_tokens": int(subagent_usage.get("output_tokens") or 0),
                    "total_tokens": int(subagent_usage.get("total_tokens") or 0),
                }

            record = build_turn_record(
                turn_id=turn_id,
                team_id=ctx.team_id or self.settings.team_id,
                owner_canonical_user_id=ctx.owner_canonical_user_id,
                visibility_scope=ctx.visibility_scope,
                conversation_id=ctx.conversation_id,
                top_level_task_id=ctx.top_level_task_id,
                task_id=ctx.task_id,
                parent_task_id=ctx.parent_task_id,
                objective_id=ctx.objective_id,
                schedule_id=ctx.schedule_id,
                agent_id=ctx.agent_id or self.settings.id,
                agent_name=ctx.agent_name or self.settings.name,
                named_agent_type=ctx.named_agent_type or self.settings.named_agent_type,
                provider=resolved_provider,
                model_id=resolved_model_id,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                total_tokens=usage["total_tokens"],
                cache_read_tokens=usage["cache_read_tokens"],
                cache_write_tokens=usage["cache_write_tokens"],
                reasoning_tokens=usage["reasoning_tokens"],
                latency_ms=(
                    usage["sdk_latency_ms"]
                    if usage["sdk_latency_ms"] is not None
                    else max(0, int(elapsed_ms))
                ),
                first_token_ms=effective_first_token_ms,
                cycle_count=usage["cycle_count"],
                tool_call_count=tool_count,
                failover_occurred=turn.failover_occurred,
                failover_from_model=turn.failover_from_model,
                failover_to_model=turn.failover_to_model,
                failover_reason=turn.failover_reason,
                outcome=outcome,
                error_kind=error_kind,
                metadata=telemetry_metadata,
                capture_settings=self.effects.telemetry_capture_settings,
            )
            self.logger.info(
                "[%s] Prompt cache turn telemetry: event=prompt_cache_turn_telemetry "
                "turn_id=%s provider=%s model_id=%s outcome=%s model_calls=%s "
                "input_tokens=%s output_tokens=%s cache_read_tokens=%s cache_write_tokens=%s "
                "effective_input_tokens=%s cache_hit_ratio=%s cache_ttl=%s "
                "cached_cost_usd=%s uncached_equivalent_cost_usd=%s estimated_cache_savings_usd=%s "
                "stable_boundary_applied=%s offloaded_count=%s",
                self.settings.id,
                turn_id,
                resolved_provider,
                resolved_model_id,
                outcome,
                checks_summary.get("model_calls"),
                cache_cost.get("input_tokens"),
                cache_cost.get("output_tokens"),
                cache_cost.get("cache_read_tokens"),
                cache_cost.get("cache_write_tokens"),
                cache_cost.get("effective_input_tokens"),
                cache_cost.get("cache_hit_ratio"),
                cache_cost.get("cache_ttl"),
                cache_cost.get("cached_cost_usd"),
                cache_cost.get("uncached_equivalent_cost_usd"),
                cache_cost.get("estimated_cache_savings_usd"),
                checks_summary.get("stable_boundary_applied"),
                offloaded_count,
            )
            self.effects.emit_telemetry_turn(record)
            # F7: Clear failover state right after emitting so later reinvocations on the same
            # _TurnState (e.g. context recovery or repair retries) never double-count failover.
            turn.failover_occurred = False
            turn.failover_from_model = None
            turn.failover_to_model = None
            turn.failover_reason = None
        except Exception:  # noqa: BLE001 - telemetry capture never alters turn outcomes
            self.logger.debug(
                "[%s] Ignored turn telemetry emission error. event=telemetry_turn_capture_error",
                self.settings.id,
                exc_info=True,
            )

    def _flush_pending_failed_call_telemetry(self, turn: _TurnState) -> bool:
        """Emit and clear any deferred failed-call telemetry payload on ``turn`` (C125)."""
        pending = turn.pending_failed_call_telemetry
        if pending is None:
            return False
        turn.pending_failed_call_telemetry = None
        self._emit_turn_telemetry(turn, **pending)
        return True

    async def _invoke_model(self, turn: _TurnState) -> None:
        from custom_agents.telemetry_capture import snapshot_strands_metrics

        tracing_port = RUNTIME_TRACING_PORT.require()
        with tracing_port.start_runtime_span(
            "process_llm_interaction",
            enabled=self.settings.otel_enabled and self.settings.otel_enable_traces,
            attributes=turn.span_attributes,
        ):
            turn.provider_retry_attempt = 0
            turn.strands_invocation_attempt = 0
            turn.reasoning_summary_repair_attempted = False
            turn.stall_retry_attempted = False
            turn.failover_tried_candidates = set()
            turn.last_call_model_key = None
            turn.invocation_started = time.monotonic()
            loop_iterations = 0
            while True:
                if (
                    turn.strands_invocation_attempt
                    >= MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN
                    or loop_iterations >= MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN
                ):
                    self.logger.error(
                        "[%s] Reached hard model invocation attempt cap in a single turn. "
                        "event=strands_invocation_attempt_limit_reached task_id=%s attempts=%s "
                        "loop_iterations=%s limit=%s",
                        self.settings.id,
                        turn.active_task_id or "unknown",
                        turn.strands_invocation_attempt,
                        loop_iterations,
                        MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN,
                    )
                    raise RuntimeError(
                        "Exceeded maximum model invocation attempts "
                        f"({MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN}) in a single turn."
                    )
                loop_iterations += 1
                try:
                    model = self._require_model()
                    layer2_in_system = is_prompt_cache_middleware_registered(model)
                    direct_images = await self._direct_images_for_attempt(turn)
                    stable_prompt = str(getattr(turn.assembly, "stable_prompt", "") or "")
                    dynamic_prompt = str(getattr(turn.assembly, "dynamic_prompt", "") or "")
                    current_user_block = str(
                        getattr(turn.assembly, "current_user_block", "") or ""
                    )
                    deliver_layer2_in_system = bool(
                        layer2_in_system
                        and stable_prompt
                        and (dynamic_prompt or current_user_block or direct_images[0])
                    )
                    strands_prompt_input = self._build_strands_prompt_input(
                        turn.full_prompt,
                        turn.prompt_content,
                        direct_images=direct_images,
                        assembly=turn.assembly,
                        layer2_in_system=layer2_in_system,
                    )
                    invocation_state = turn.invoke_kwargs.get("invocation_state")
                    if isinstance(invocation_state, dict):
                        invocation_state[PROMPT_CACHE_DYNAMIC_TRAILING_BLOCKS_KEY] = (
                            self._dynamic_trailing_blocks_for_prompt_input(
                                strands_prompt_input,
                                turn.assembly,
                                layer2_in_system=layer2_in_system,
                            )
                        )
                        telemetry_ctx = getattr(turn, "telemetry_context", None)
                        invocation_state[PROMPT_CACHE_TURN_CONTEXT_KEY] = {
                            "team_id": getattr(telemetry_ctx, "team_id", None)
                            or self.settings.team_id,
                            "named_agent_type": self.settings.named_agent_type,
                            "is_team_lead": self.settings.is_team_lead,
                            "verified_person_id": getattr(
                                telemetry_ctx, "owner_canonical_user_id", None
                            ),
                            "conversation_id": getattr(
                                telemetry_ctx, "conversation_id", None
                            )
                            or getattr(turn.msg_meta, "conversation_id", None),
                            "top_level_task_id": getattr(
                                telemetry_ctx, "top_level_task_id", None
                            ),
                            "task_id": getattr(telemetry_ctx, "task_id", None)
                            or getattr(turn, "task_id", None),
                            "included_task_ids": [
                                *list(getattr(turn.assembly, "visible_history_task_ids", ()) or ()),
                                *(
                                    [str(getattr(telemetry_ctx, "task_id", None) or getattr(turn, "task_id", None))]
                                    if (getattr(telemetry_ctx, "task_id", None) or getattr(turn, "task_id", None))
                                    else []
                                ),
                            ],
                            "is_scheduled": bool(
                                getattr(telemetry_ctx, "schedule_id", None)
                                or getattr(turn.msg_meta, "schedule_id", None)
                                or getattr(turn.msg_meta, "requester_type", None)
                                == RequesterType.TIMER_REQUESTER
                            ),
                            "is_background_upkeep": is_upkeep_agent_type(
                                self.settings.named_agent_type
                            ),
                            "is_one_shot": bool(
                                getattr(turn.assembly, "disable_cache_for_run", False)
                            ),
                            "interaction_class": getattr(
                                turn.assembly, "interaction_class", None
                            ),
                            "domain_profile": getattr(
                                turn.assembly, "domain_profile", None
                            ),
                            "provider": self.settings.model_provider,
                            "model_id": self.settings.model_id,
                            "litellm_api_mode": self.settings.litellm_api_mode,
                            "reasoning_effort": self.settings.reasoning_effort,
                            "stable_prompt": stable_prompt,
                            "stable_first_block": (
                                current_user_block
                                if (layer2_in_system and current_user_block)
                                else (stable_prompt or current_user_block)
                            ),
                            "layer2_system_block": (
                                stable_prompt if deliver_layer2_in_system else ""
                            ),
                            "layer2_snapshot_revision": getattr(
                                turn.assembly, "layer2_snapshot_revision", None
                            ),
                            "layer2_snapshot_sha256": getattr(
                                turn.assembly, "layer2_snapshot_sha256", None
                            ),
                        }
                    prompt_input_summary = _strands_prompt_input_summary(
                        strands_prompt_input
                    )
                    self.logger.info(
                        "[%s] Strands invoke input summary: attempt=%s summary=%s",
                        self.settings.id,
                        turn.strands_invocation_attempt,
                        _compact_debug_preview(prompt_input_summary, max_chars=1600),
                    )
                    self._write_strands_prompt_input_debug_dump(
                        request=turn.context_request,
                        assembly=turn.assembly,
                        strands_prompt_input=strands_prompt_input,
                        attempt=turn.strands_invocation_attempt,
                    )
                    tool_stop = self._require_tool_stop(turn)
                    call_turn_id = (
                        turn.telemetry_turn_id
                        if turn.strands_invocation_attempt == 0
                        else f"turn_{uuid4().hex}"
                    )
                    call_started = time.monotonic()
                    if turn.first_token_tracker is not None:
                        turn.first_token_tracker.reset(call_started)
                    metrics_before = snapshot_strands_metrics(model)
                    tool_seq_before = (
                        len(turn.tool_call_limit_handler.tool_sequence)
                        if turn.tool_call_limit_handler is not None
                        else None
                    )
                    call_provider = self.settings.model_provider
                    call_model_id = self.settings.model_id
                    turn.last_call_model_key = (
                        f"{call_provider}/{call_model_id}"
                        if call_provider and call_model_id
                        else None
                    )
                    call_result: Any = None
                    call_outcome = "completed"
                    call_error_kind: Optional[str] = None
                    invocation_span_attrs = {**turn.span_attributes, "ua.turn_id": call_turn_id}
                    defer_failed_telemetry = False
                    call_invocation_state: Optional[dict[str, Any]] = None

                    def _capture_call_invocation_state(state: dict[str, Any]) -> None:
                        nonlocal call_invocation_state
                        call_invocation_state = state
                        turn.last_call_invocation_state = state

                    with tracing_port.start_runtime_span(
                        "llm_invocation",
                        enabled=self.settings.otel_enabled and self.settings.otel_enable_traces,
                        attributes=invocation_span_attrs,
                    ):
                        try:
                            call_result = await invoke_with_tool_stop(
                                model,
                                strands_prompt_input,
                                tool_stop=tool_stop,
                                invoke_kwargs=turn.invoke_kwargs,
                                callback_handler=turn.callback_handler,
                                logger=self.logger,
                                on_call_invocation_state=_capture_call_invocation_state,
                            )
                            turn.result = call_result
                            if call_paused(call_result):
                                call_outcome = "paused"
                        except BaseException as call_exc:
                            if isinstance(call_exc, asyncio.CancelledError):
                                call_outcome = "cancelled"
                            else:
                                call_outcome = "failed"
                                defer_failed_telemetry = isinstance(call_exc, Exception)
                            call_error_kind = type(call_exc).__name__
                            raise
                        finally:
                            self._accumulate_readonly_subagent_usage(
                                turn, call_invocation_state
                            )
                            elapsed_ms = max(
                                0, int(round((time.monotonic() - call_started) * 1000.0))
                            )
                            tool_seq_delta = (
                                max(
                                    0,
                                    len(turn.tool_call_limit_handler.tool_sequence)
                                    - tool_seq_before,
                                )
                                if (
                                    turn.tool_call_limit_handler is not None
                                    and tool_seq_before is not None
                                )
                                else None
                            )
                            telemetry_kwargs: dict[str, Any] = {
                                "turn_id": call_turn_id,
                                "outcome": call_outcome,
                                "error_kind": call_error_kind,
                                "metrics_source": (
                                    call_result if call_result is not None else model
                                ),
                                "metrics_before": metrics_before,
                                "elapsed_ms": elapsed_ms,
                                "first_token_ms": (
                                    turn.first_token_tracker.first_token_ms
                                    if turn.first_token_tracker is not None
                                    else None
                                ),
                                "tool_seq_delta": tool_seq_delta,
                                "provider": call_provider,
                                "model_id": call_model_id,
                                "invocation_state": call_invocation_state,
                            }
                            if defer_failed_telemetry:
                                # C125: Wait for _recover_invocation so a requeue failover annotates
                                # this exact failed call instead of writing a second phantom row.
                                turn.pending_failed_call_telemetry = telemetry_kwargs
                            else:
                                self._emit_turn_telemetry(turn, **telemetry_kwargs)
                    if call_paused(turn.result):
                        # A paused Strands agent takes only interrupt answers:
                        # called again with text it raises TypeError and stays
                        # paused. It is marked first, so no later turn reuses
                        # it even if this one ends before saving the pause.
                        # For a Task, _complete_turn hands the pause to
                        # send_interrupt_request_for_result; guidance waits for
                        # the resumed turn (its next new tool call, or
                        # task_steering_runtime._call_until_guidance_read).
                        self._keep_new_turns_off_paused_agent(turn, model)
                        break
                    if await self._read_late_guidance(turn, tool_stop):
                        continue
                    refuse_unfinished_reply(turn.result, tool_stop, self.logger)
                    break
                except Exception as invoke_error:
                    try:
                        # The output limit arrives as an error, before the check above.
                        if (
                            isinstance(invoke_error, ModelReplyUnfinished)
                            and invoke_error.stop_reason == OUTPUT_LIMIT_STOP_REASON
                            and not tool_stop.is_requested()
                            and await self._read_late_guidance(turn, tool_stop)
                        ):
                            continue
                        await self._recover_invocation(turn, invoke_error)
                    finally:
                        self._flush_pending_failed_call_telemetry(turn)

    def _keep_new_turns_off_paused_agent(self, turn: _TurnState, model: Any) -> None:
        """Mark the agent whose call just paused for replacement before the next turn (``strands_parts.mark_paused``)."""

        if mark_paused(model):
            return
        self.logger.warning(
            "A call paused on a Strands agent that the turn's work record does not hold, so it could not be "
            "marked for replacement before the next turn. event=paused_strands_agent_unmarked agent_id=%s task_id=%s",
            self.settings.id,
            turn.active_task_id,
        )

    async def _read_late_guidance(self, turn: _TurnState, tool_stop: ToolStopHandle) -> bool:
        """Wait out a steering hold, then prepare another call if guidance is waiting; return whether it is."""

        hold_outcome = await self.effects.wait_for_steering_hold_before_commit(
            turn.active_task_id,
            poll_stop=tool_stop.is_requested,
        )
        if hold_outcome == "stopped":
            # C29: Treat registry 'stopped' as authoritative even if
            # stop_task_execution has not yet written runtime_housekeeping.stop_reasons_by_task_id.
            self.effects.raise_if_stop_requested(turn.active_task_id)
            raise asyncio.CancelledError(
                f"Task {turn.active_task_id or '-'} stopped while held for steering."
            )
        return await self._reinvoke_for_late_guidance(turn)

    async def _reinvoke_for_late_guidance(self, turn: _TurnState) -> bool:
        """Prepare another call when guidance arrived during a call that did not pause; return whether it did.

        The turn decision is not always a tool call that ``RuntimeSteeringPlugin``
        can cancel with the guidance (``task_steering_runtime`` module
        docstring), so the turn reads waiting guidance before it carries out
        its decision and calls the model again with a fresh conversation.
        """

        if turn.is_peer_answer_turn:
            return False
        late_guidance = await self.effects.consume_pending_proactive_guidance_message(
            turn.active_task_id
        )
        if not late_guidance:
            return False
        self.logger.info(
            "[%s] Re-invoking task %s because mid-turn steering arrived after the model call.",
            self.settings.id,
            turn.active_task_id or "unknown",
        )
        work_details = await self._record_turn_work(
            turn,
            decision=None,
            ended_by=ENDED_BY_LATE_GUIDANCE,
        )
        suffix_parts = [late_guidance_instruction(late_guidance)]
        work_summary = render_restart_work_summary(work_details) if work_details else ""
        if work_summary:
            suffix_parts.append(work_summary)
        turn.assembly = self._append_provider_prompt_suffix(
            turn.assembly,
            text="\n\n".join(suffix_parts),
            name="late_requester_steering",
            source="task_steering_runtime.consume_pending_proactive_guidance_message",
        )
        turn.full_prompt = turn.assembly.prompt
        self.effects.reset_llm_conversation()
        self.effects.refresh_skills_plugins()
        self._take_optional_strands_snapshot()
        turn.strands_invocation_attempt += 1
        return True

    async def _recover_invocation(
        self, turn: _TurnState, invoke_error: Exception
    ) -> None:
        if turn.tool_stop is not None and turn.tool_stop.is_requested():
            # The failed invocation's commands were stopped (turn_tool_stop):
            # its tool work was cut short, and a set stop would cancel any new
            # invocation at once, so the turn is not run again inline.
            raise invoke_error
        if isinstance(invoke_error, ModelReplyUnfinished):
            # Only safety-filtered / refused stops may trigger a configured
            # fallback model; other unfinished stops (such as max_tokens) never
            # enter provider recovery or text-based error classification.
            if (
                classify_provider_error(invoke_error).content_filtered
                and turn.strands_invocation_attempt + 1
                < MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN
            ):
                tool_calls_started = self._model_failover_tool_activity_started(
                    turn.tool_call_limit_handler
                )
                if await self._recover_after_provider_failure(
                    error=invoke_error,
                    task_id=turn.active_task_id,
                    tool_calls_started=tool_calls_started,
                    msg_content=turn.msg_content,
                    msg_header=turn.msg_header,
                    msg_meta=turn.msg_meta,
                    tool_call_limit_handler=turn.tool_call_limit_handler,
                    turn_state=turn,
                ):
                    turn.provider_retry_attempt = 0
                    turn.strands_invocation_attempt += 1
                    return None
            raise invoke_error
        if turn.strands_invocation_attempt + 1 >= MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN:
            self.logger.warning(
                "[%s] Reached hard model invocation attempt cap during recovery; propagating failure. "
                "event=strands_invocation_attempt_limit_reached task_id=%s attempts=%s limit=%s error_type=%s",
                self.settings.id,
                turn.active_task_id or "unknown",
                turn.strands_invocation_attempt + 1,
                MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN,
                type(invoke_error).__name__,
            )
            _raise_provider_timeout_failure(invoke_error)
            raise invoke_error
        if (
            not turn.reasoning_summary_repair_attempted
            and is_unsupported_reasoning_summary_error(
                invoke_error,
                provider=self.settings.model_provider,
                model_id=self.settings.model_id,
                litellm_api_mode=self.settings.litellm_api_mode,
                requested_summary=self.settings.reasoning_summary,
            )
        ):
            turn.reasoning_summary_repair_attempted = True
            try:
                repair = disable_unsupported_reasoning_summary(
                    provider=self.settings.model_provider,
                    model_id=self.settings.model_id,
                    requested_summary=self.settings.reasoning_summary,
                    instance_root=self.settings.instance_root,
                    explicit_override_path=self.settings.llm_override_path,
                )
            except Exception as repair_error:
                self.logger.exception(
                    "[%s] event=reasoning_summary_repair_persistence_failed task_id=%s provider=%s model_id=%s error_type=%s error=%s",
                    self.settings.id,
                    turn.active_task_id or "unknown",
                    self.settings.model_provider,
                    self.settings.model_id,
                    type(repair_error).__name__,
                    repair_error,
                )
                raise RuntimeError(
                    "The model rejected reasoning_summary, but the runtime could not safely update LLM_OVERRIDES.yaml; the request was not retried."
                ) from repair_error
            await self._record_reasoning_summary_repair_event(
                task_id=turn.active_task_id, repair=repair, error=invoke_error
            )
            notified = await self._notify_user_of_reasoning_summary_repair(
                repair=repair,
                task_id=turn.active_task_id,
                msg_header=turn.msg_header,
                msg_meta=turn.msg_meta,
            )
            if not notified:
                turn.runtime_instruction_parts.append(
                    "Runtime configuration notice for the final user response: "
                    + _reasoning_summary_repair_notice(repair)
                )
                turn.assembly = self._append_provider_prompt_suffix(
                    turn.assembly,
                    text=turn.runtime_instruction_parts[-1],
                    name="reasoning_summary_repair_notice",
                    source="reasoning_summary_recovery",
                )
                turn.full_prompt = turn.assembly.prompt
            self.effects.refresh_persistent_llm_override()
            self.effects.reset_llm_conversation()
            self.effects.refresh_skills_plugins()
            self._take_optional_strands_snapshot()
            if turn.tool_call_limit_handler is not None:
                turn.tool_call_limit_handler.cancel_callback = getattr(
                    self.model(), "cancel", None
                )
            turn.strands_invocation_attempt += 1
            return None
        (
            context_retry_allowed,
            tool_calls_started,
            context_retry_decision,
        ) = await self._resolve_provider_context_retry(
            task_id=turn.active_task_id,
            error=invoke_error,
            budget_state=turn.context_retry_budget,
            provider_retry_attempt=turn.provider_retry_attempt,
            tool_call_limit_handler=turn.tool_call_limit_handler,
        )
        if context_retry_allowed:
            turn.provider_retry_attempt += 1
            compaction_result = None
            try:
                compaction_result = await self._run_off_lane_context_compaction(
                    ContextCompactionReason.OVERFLOW_RECOVERY,
                    turn.context_request,
                )
                await self._notify_if_conversation_summary_trimmed(
                    compaction_result=compaction_result,
                    request=turn.context_request,
                )
            except Exception as compact_error:
                self.logger.warning(
                    "[%s] Provider-overflow compaction attempt failed: %s",
                    self.settings.id,
                    compact_error,
                )
            degraded_sections = self._context_overflow_degrade_sections()
            await self._record_provider_context_retry_event(
                task_id=turn.active_task_id,
                attempt=turn.provider_retry_attempt,
                error=invoke_error,
                assembly=turn.assembly,
                compaction_result=compaction_result,
                degraded_sections=degraded_sections,
                total_recovery_attempt=getattr(
                    context_retry_decision.recovery_attempt, "attempt", None
                ),
                max_total_recovery_attempts=getattr(
                    context_retry_decision.recovery_attempt, "max_attempts", None
                ),
            )
            turn.context_request = replace(
                turn.context_request,
                recovery_attempt=max(
                    int(turn.context_request.recovery_attempt or 0),
                    turn.provider_retry_attempt,
                ),
                degraded_sections=degraded_sections,
            )
            turn.assembly = await self.tasks.runtime.run(
                self._require_context().assemble, turn.context_request
            )
            turn.assembly.warnings.append(
                {
                    "warning": "provider_context_overflow_retry",
                    "attempt": turn.provider_retry_attempt,
                    "context_epoch_id": getattr(
                        compaction_result, "context_epoch_id", None
                    ),
                    "degraded_sections": list(degraded_sections),
                }
            )
            _remember_context_assembly(turn.assembly)
            turn.full_prompt = turn.assembly.prompt
            if turn.runtime_instruction_parts:
                turn.assembly = self._append_provider_prompt_suffix(
                    turn.assembly,
                    text="\n".join(turn.runtime_instruction_parts),
                    name="runtime_turn_instructions",
                    source="UniversalAgent.process_llm_interaction",
                )
                turn.full_prompt = turn.assembly.prompt
            self.effects.reset_llm_conversation()
            self.effects.refresh_skills_plugins()
            self._take_optional_strands_snapshot()
            turn.strands_invocation_attempt += 1
            return None
        if await self._recover_after_provider_failure(
            error=invoke_error,
            task_id=turn.active_task_id,
            tool_calls_started=tool_calls_started,
            msg_content=turn.msg_content,
            msg_header=turn.msg_header,
            msg_meta=turn.msg_meta,
            tool_call_limit_handler=turn.tool_call_limit_handler,
            turn_state=turn,
        ):
            turn.provider_retry_attempt = 0
            turn.strands_invocation_attempt += 1
            return None
        if self._retry_stalled_model_call(
            turn, invoke_error, tool_calls_started=tool_calls_started
        ):
            return None
        _raise_provider_timeout_failure(invoke_error)
        raise invoke_error

    def _retry_stalled_model_call(
        self,
        turn: _TurnState,
        invoke_error: Exception,
        *,
        tool_calls_started: bool,
    ) -> bool:
        """Retry a stalled or mid-stream-dropped model call once before failing when no tools started."""
        if turn.stall_retry_attempted or tool_calls_started:
            return False
        classified = classify_provider_error(invoke_error)
        if (
            classified.model_key
            or classified.key_rejected
            or classified.billing_exhausted
            or classified.connectivity
            or classified.content_filtered
        ):
            return False
        if not (
            isinstance(invoke_error, ModelStreamTimeoutError)
            or classified.timeout
            or classified.connection_dropped
        ):
            return False
        turn.stall_retry_attempted = True
        self._flush_pending_failed_call_telemetry(turn)
        self.logger.warning(
            "[%s] Retrying stalled or dropped model call once before failing. "
            "event=model_call_stall_retry task_id=%s provider=%s model_id=%s error_type=%s",
            self.settings.id,
            turn.active_task_id or "unknown",
            self.settings.model_provider,
            self.settings.model_id,
            type(invoke_error).__name__,
        )
        self.effects.reset_llm_conversation()
        self.effects.refresh_skills_plugins()
        self._take_optional_strands_snapshot()
        if turn.tool_call_limit_handler is not None:
            turn.tool_call_limit_handler.cancel_callback = getattr(
                self.model(), "cancel", None
            )
        turn.strands_invocation_attempt += 1
        return True

    def decode_result(
        self, *, result: AgentResult, msg_content: ContentType, msg_meta: MessageMeta
    ) -> TurnDecisionOutcome:
        """Interpret SDK state once, before exposing a decision to workflows."""
        fallback_details = self._structured_output_fallback_details(result)
        structured_output_details = self._structured_output_input_details(result)
        if is_reply_routing_trace_enabled(self.settings.debug):
            structured_output = getattr(result, "structured_output", None)
            structured_actions = getattr(structured_output, "actions", None)
            action_types = None
            if isinstance(structured_actions, list):
                action_types = [
                    getattr(action, "action_type", action.__class__.__name__)
                    for action in structured_actions
                ]
            self.logger.info(
                "[%s] event=llm_structured_output_received task_id=%s correlation_id=%s conversation_id=%s structured_output_type=%s action_types=%s structured_input_details=%s fallback_failures=%s fallback_last_error=%s",
                self.settings.id,
                getattr(msg_content, "task_id", None) or "unknown",
                getattr(msg_meta, "msg_correlation_id", None) or "unknown",
                getattr(msg_meta, "conversation_id", None) or "unknown",
                structured_output.__class__.__name__
                if structured_output is not None
                else None,
                action_types,
                structured_output_details,
                (fallback_details or {}).get("observed_failures"),
                (fallback_details or {}).get("last_error_preview"),
            )
        if fallback_details:
            error_message = f"ModelAgentTurnDecision validation failed repeatedly; the runtime stopped the turn without asking the model for handwritten JSON. Last error: {fallback_details.get('last_error_preview', 'not available')}"
            self.logger.error(
                "[%s] ModelAgentTurnDecision failed validation %s consecutive times; stopping turn because raw-text JSON is not a transport contract. task_id=%s correlation_id=%s last_error=%s",
                self.settings.id,
                fallback_details.get("observed_failures", "unknown"),
                getattr(msg_content, "task_id", None) or "unknown",
                getattr(msg_meta, "msg_correlation_id", None) or "unknown",
                fallback_details.get("last_error_preview", "not available"),
            )
            raise RuntimeError(error_message)
        else:
            structured_output = getattr(result, "structured_output", None)
            decision = self.effects.turn_decision_from_structured_output(
                structured_output
            )
            if decision is None:
                comms_message = self._extract_comms_message(result)
                decision = self.effects.turn_decision_from_comms_message(comms_message)
        return TurnDecisionOutcome(decision, structured_output_details)

    async def _stop_at_wait_limit(self, turn: _TurnState, decision: Any) -> None:
        """Refuse a wait past ``MAX_WAITS_PER_TASK`` before anything is sent (``task_wait_limit``)."""

        limit = self.settings.max_waits_per_task
        content = turn.msg_content
        task_id = turn.active_task_id
        if not (
            limit
            and task_id
            and isinstance(content, Task)
            and content.task_type == MessageMetaType.REQUEST
            and decision_starts_wait(decision)
        ):
            return
        waits = await self.tasks.runtime.run(self.tasks.count_started_waits, task_id)
        if waits < limit:
            return
        self.logger.warning(
            "A task would wait again after reaching its wait limit; stopping it. "
            "event=task_wait_limit_reached agent_id=%s task_id=%s waits=%s limit=%s",
            self.settings.id,
            task_id,
            waits,
            limit,
        )
        raise TaskWaitLimitReached(task_id=task_id, waits=waits, limit=limit)

    async def yield_for_missing_work_skills(
        self,
        *,
        msg_content: ContentType,
        msg_meta: MessageMeta,
        task_id: Optional[str],
        start_notes: TurnStartNotes | None,
    ) -> Optional[Task]:
        """Stop a resumed work-session turn whose required skills are still missing; None to carry on.

        A fresh turn whose call paused leaves this check to the resumed turn
        (``_finalize_objective_work_invocation``), which calls it before its
        decision is carried out (``task_steering_runtime._run_resumed_turn``).
        Without it, a session whose last turn paused finished without its
        required skills and without a checkpoint. Like a fresh turn with
        missing skills, the session gets its saved checkpoint or the degraded
        one (which asks for a person), the decision is dropped, and the task
        answers with the same yield response. The session limit is not checked
        here: the saved session status refuses the next plan step.
        """

        coordinator, session = await self._resolve_objective_work_context(msg_meta, task_id)
        if session is None:
            return None
        missing_skills = await self.tasks.runtime.run(coordinator.missing_required_skills, session)
        if not missing_skills:
            return None
        reason = _missing_skills_reason(missing_skills)
        checkpoint = await _saved_work_checkpoint(
            coordinator=coordinator, runtime=self.tasks.runtime, session=session
        )
        if checkpoint is None:
            checkpoint = await self.tasks.runtime.run(coordinator.degraded_checkpoint, session, reason=reason)
        self.logger.info(
            "A resumed work-session turn stopped before its decision because required skills were not "
            "activated. event=objective_work_session_yield_after_resume agent_id=%s task_id=%s session_id=%s "
            "checkpoint_id=%s missing_skills=%s",
            self.settings.id,
            task_id,
            session.session_id,
            checkpoint.checkpoint_id,
            missing_skills,
        )
        # The yield is the turn's saved result, as for a fresh turn's yield.
        await self._release_start_notes(start_notes, task_id)
        return _objective_work_yield_response(
            msg_content=msg_content, active_task_id=task_id, checkpoint=checkpoint, reason=reason
        )

    async def prepare_turn_decision(
        self, *, msg_content: ContentType, msg_header: MessageHeader, msg_meta: MessageMeta,
        task_id: Optional[str], decision: Any, strands_agent: Any, decision_tool_name: str = "",
    ) -> None:
        """Check and save a completed invocation before either path sends actions.

        Live SDK interrupt resumes use their retained model, which may differ
        from the agent's current model after another task ran in between.
        """

        turn = _TurnState(msg_content=msg_content, msg_header=msg_header, msg_meta=msg_meta)
        turn.active_task_id = task_id
        turn.turn_decision_tool_name = decision_tool_name
        await self._stop_at_wait_limit(turn, decision)
        await self._record_turn_work(turn, decision=decision, strands_agent=strands_agent)

    async def record_held_answer_work(
        self, *, msg_content: ContentType, msg_header: MessageHeader, msg_meta: MessageMeta,
        task_id: Optional[str], decision: Any, content: Any, strands_agent: Any, decision_tool_name: str = "",
    ) -> None:
        """Save what a turn did when the outbox held its final answer back (``turn_work_notes``).

        ``prepare_turn_decision`` saves no note for a decision that finishes
        the task. A hold (an access workflow's unfinished steps, pending
        delegated work, a question or a runtime plan) leaves the task open
        after all and returns a request naming the turn's own task, and the
        turn that runs the task again needs what this one did and answered.
        Both paths that run a turn's decision call this after the outbox: a
        fresh turn and a turn resumed after a person's decision.
        """

        if not (
            isinstance(content, Task)
            and content.task_type == MessageMetaType.REQUEST
            and content.task_id == task_id
        ):
            return
        await self._record_unsent_answer(
            msg_content=msg_content, msg_header=msg_header, msg_meta=msg_meta, task_id=task_id,
            decision=decision, strands_agent=strands_agent, decision_tool_name=decision_tool_name,
        )

    async def record_unsent_answer_work(
        self, *, msg_content: ContentType, msg_header: MessageHeader, msg_meta: MessageMeta,
        task_id: Optional[str], decision: Any, strands_agent: Any, decision_tool_name: str = "",
    ) -> None:
        """Save what a turn did when the outbox stopped before its final answer went out.

        The outbox raised ``TurnActionRecoveryScheduled``: it retries an
        action or runs the task again with a recovery note, and the answer was
        not delivered. A fault right after a workflow hold ends here too; the
        retry holds the same answer again (``access_workflow_runtime``) and the
        task runs again, so its next turn needs this note. When a retry later
        delivers the answer, the task ends and no turn reads the note.
        """

        await self._record_unsent_answer(
            msg_content=msg_content, msg_header=msg_header, msg_meta=msg_meta, task_id=task_id,
            decision=decision, strands_agent=strands_agent, decision_tool_name=decision_tool_name,
        )

    async def _record_unsent_answer(
        self, *, msg_content: ContentType, msg_header: MessageHeader, msg_meta: MessageMeta,
        task_id: Optional[str], decision: Any, strands_agent: Any, decision_tool_name: str,
    ) -> None:
        if decision is None or leaves_task_open(decision):
            return  # nothing decided, or saved before the outbox ran
        turn = _TurnState(msg_content=msg_content, msg_header=msg_header, msg_meta=msg_meta)
        turn.active_task_id = task_id
        turn.turn_decision_tool_name = decision_tool_name
        await self._record_turn_work(
            turn, decision=decision, ended_by=ENDED_BY_ANSWER_HELD, strands_agent=strands_agent, answer_held=True
        )

    async def _record_turn_work(
        self,
        turn: _TurnState,
        *,
        decision: Any,
        ended_by: Optional[str] = None,
        strands_agent: Any = None,
        answer_held: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Save what this turn did when it leaves its task open (``turn_work_notes``).

        Only a task request's own turn: answering a question about another
        task, or a protocol message, has no later turn that continues it. A
        decision that finishes the task saves nothing, unless the outbox held
        its answer back (``answer_held``, ``record_held_answer_work``), and
        neither does a turn that called no tools and sent nothing (for example
        a check-back wake that only keeps waiting).
        """

        content = turn.msg_content
        task_id = getattr(turn, "active_task_id", None)
        if not (
            task_id
            and isinstance(content, Task)
            and content.task_type == MessageMetaType.REQUEST
        ):
            return None
        if not (hasattr(self, "model") and hasattr(self, "tasks")):
            return None
        if decision is not None and not answer_held and not leaves_task_open(decision):
            return None
        started_wait = decision is not None and decision_starts_wait(decision)
        model = self.model() if strands_agent is None else strands_agent
        decision_tool_name = getattr(turn, "turn_decision_tool_name", "") or ""
        exclude_names = (decision_tool_name,) if decision_tool_name else ()
        tool_calls = tool_calls_from_messages(
            list(getattr(model, "messages", None) or []),
            exclude_tool_names=exclude_names,
            resolve_name=getattr(self, "resolve_tool_name", None),
        )
        sent = sent_items(decision) if decision is not None else []
        if not tool_calls and not sent:
            return None
        details = note_details(
            tool_calls=tool_calls,
            sent=sent,
            started_wait=started_wait,
            ended_by=ended_by or (ENDED_BY_WAIT if started_wait else ENDED_BY_OPEN),
        )
        try:
            entry = await self.tasks.runtime.run(
                partial(
                    self.tasks.record_turn_work,
                    task_id,
                    details,
                    agent_name=self.settings.name,
                    agent_id=self.settings.id,
                )
            )
        except Exception:  # noqa: BLE001 - the turn's own result still counts; the note only helps its next turn
            self.logger.exception(
                "Could not save what a turn did before its task waited; its next turn may repeat work. "
                "event=turn_work_note_failed agent_id=%s task_id=%s",
                self.settings.id,
                task_id,
            )
            return details
        if entry is None:
            self.logger.warning(
                "Could not save what a turn did before its task waited; its next turn may repeat work. "
                "event=turn_work_note_failed agent_id=%s task_id=%s reason=not_saved",
                self.settings.id,
                task_id,
            )
            return details
        self.logger.info(
            "Saved what a turn did before its task waited. event=turn_work_note_saved "
            "agent_id=%s task_id=%s ended_by=%s started_wait=%s tool_calls=%s sent=%s",
            self.settings.id,
            task_id,
            details["ended_by"],
            started_wait,
            len(tool_calls),
            len(sent),
        )
        return details

    async def _complete_turn(self, turn: _TurnState) -> ContentType:
        if turn.work_session is not None:
            work_yield_response = await _finalize_objective_work_invocation(
                model=self._require_model(),
                logger=self.logger,
                coordinator=turn.work_coordinator,
                runtime=self.tasks.runtime,
                session=turn.work_session,
                result=turn.result,
                invocation_started=turn.invocation_started,
                invoke_kwargs=turn.invoke_kwargs,
                tool_call_limit_handler=turn.tool_call_limit_handler,
                msg_content=turn.msg_content,
                active_task_id=turn.active_task_id,
                tool_stop=self._require_tool_stop(turn),
                resolve_tool_name=self.resolve_tool_name,
            )
            if work_yield_response is not None:
                return work_yield_response
        self.effects.raise_if_stop_requested(turn.active_task_id)
        turn.result = self._apply_agent_result_transformer(
            turn.msg_content, turn.result
        )
        if call_paused(turn.result) and isinstance(turn.msg_content, Task):
            # The task is mid-work: the resumed turn's decision releases what
            # this turn read (TurnStartNotes).
            turn.start_notes_handed_over = True
            return await self.effects.send_interrupt_request_for_result(
                result=turn.result,
                task=turn.msg_content,
                msg_header=turn.msg_header,
                msg_meta=turn.msg_meta,
                invoke_kwargs=turn.invoke_kwargs,
                callback_handler=turn.callback_handler,
                full_prompt=turn.full_prompt,
                start_notes=turn.start_notes,
            )
        if (
            turn.tool_call_limit_handler is not None
            and turn.tool_call_limit_handler.limit_error is not None
        ):
            # The budget pause may be resumed; keep this turn's work for it.
            await self._record_turn_work(turn, decision=None, ended_by=ENDED_BY_TOOL_LIMIT)
            raise turn.tool_call_limit_handler.limit_error
        await self.effects.record_tool_result_budget_events(
            msg_content=turn.msg_content, result=turn.result
        )
        self.effects.record_model_invocation_success(task_id=turn.active_task_id)
        outcome = self.decode_result(
            result=turn.result, msg_content=turn.msg_content, msg_meta=turn.msg_meta
        )
        # Saved before the outbox sends anything, so a reply cannot resume the
        # task before its next turn can see what this one did.
        await self.prepare_turn_decision(
            msg_content=turn.msg_content, msg_header=turn.msg_header, msg_meta=turn.msg_meta,
            task_id=turn.active_task_id, decision=outcome.decision, strands_agent=self.model(),
            decision_tool_name=turn.turn_decision_tool_name,
        )
        # The outbox releases what this turn read when it records the batch;
        # a failure before that keeps it for the task's next turn.
        turn.start_notes_handed_over = True
        try:
            turn.content = await self.effects.execute_turn_decision_outbox(
                decision=outcome.decision,
                incoming_content=turn.msg_content,
                incoming_header=turn.msg_header,
                incoming_meta=turn.msg_meta,
                structured_output_details=outcome.structured_output_details,
                start_notes=None if turn.is_peer_answer_turn else turn.start_notes,
            )
        except TurnActionRecoveryScheduled:
            await self.record_unsent_answer_work(
                msg_content=turn.msg_content, msg_header=turn.msg_header, msg_meta=turn.msg_meta,
                task_id=turn.active_task_id, decision=outcome.decision,
                strands_agent=self.model(), decision_tool_name=turn.turn_decision_tool_name,
            )
            raise
        await self.record_held_answer_work(
            msg_content=turn.msg_content, msg_header=turn.msg_header, msg_meta=turn.msg_meta,
            task_id=turn.active_task_id, decision=outcome.decision, content=turn.content,
            strands_agent=self.model(), decision_tool_name=turn.turn_decision_tool_name,
        )
        await self._write_context_debug_post_turn(
            request=turn.context_request,
            assembly=turn.assembly,
            dump_dir=turn.context_debug_dump_dir,
            result=turn.result,
            parsed_content=turn.content,
            after_action_report=turn.after_action_report,
            invocation_state=self._post_invocation_state(turn),
        )
        return turn.content

from __future__ import annotations

from custom_agents.task_operation_runtime import TaskOperationRuntime
from tests.llm_turn_fixtures import turn_executor_for

import asyncio
import hashlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from strands.models.litellm import LiteLLMModel
from strands.models.openai import OpenAIModel

from custom_agents import model_failover_runtime
from custom_agents.provider_error_runtime import (
    ProviderTimeoutError,
)
from custom_agents.reasoning_summary_recovery import ReasoningSummaryRepair
from custom_messages.contracts.attachments_v1 import (
    UserTaskAttachment,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType


def _quiet_logger() -> SimpleNamespace:
    return SimpleNamespace(
        info=lambda *_, **__: None,
        warning=lambda *_, **__: None,
    )


@pytest.mark.asyncio
async def test_terminal_provider_timeout_unwinds_without_duplicate_traceback(caplog):
    import logging

    clear = MagicMock()
    async def prepare(turn):
        turn.context_request = None
        turn.assembly = None

    subject = SimpleNamespace(
        id="timeout_agent",
        _logger=logging.getLogger("timeout_turn_test"),
        _prepare_turn=prepare,
        _prepare_invocation=AsyncMock(),
        _invoke_model=AsyncMock(side_effect=ProviderTimeoutError()),
        _write_context_debug_post_turn=AsyncMock(),
        _clear_active_execution_context=clear,
    )
    executor = turn_executor_for(subject)
    with pytest.raises(ProviderTimeoutError, match="model service timed out"):
        await executor.process_llm_interaction(
            Task(task_id="timeout", task_type=MessageMetaType.REQUEST, problem_statement="work"),
            MessageHeader(), MessageMeta(),
        )
    clear.assert_called_once()
    subject._write_context_debug_post_turn.assert_awaited_once()
    assert not caplog.records


class _MemoryBlobStore:
    def __init__(self, payloads: dict[str, bytes] | None = None) -> None:
        self.payloads: dict[str, bytes] = dict(payloads or {})
        self.get_count = 0

    def register(self, attachment: UserTaskAttachment, data: bytes) -> None:
        ref = attachment.blob_ref()
        assert ref is not None
        self.payloads[str(ref["sha256"])] = data

    async def get(self, ref: dict[str, Any], *, max_bytes: int | None = None) -> bytes:
        del max_bytes
        self.get_count += 1
        return self.payloads[str(ref["sha256"])]


def _image_attachment(
    path,
    *,
    content_type: str = "image/png",
    kind: str = "image",
    blobs: _MemoryBlobStore | None = None,
) -> UserTaskAttachment:
    data = path.read_bytes()
    att = UserTaskAttachment(
        attachment_id="att_image_1",
        filename=path.name,
        content_type=content_type,
        kind=kind,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        storage_refs=[],
    ).to_blob_attachment()
    if blobs is not None:
        blobs.register(att, data)
    return att


def test_terminal_reasoning_model_diagnostics_reports_safe_params() -> None:
    class FakeModel:
        def get_config(self):
            return {
                "model_id": "litellm_proxy/novita/minimax/minimax-m3",
                "params": {
                    "stream": True,
                    "reasoning_effort": "medium",
                    "api_key": "secret-value",
                },
            }

    agent = SimpleNamespace(_strands_agent=SimpleNamespace(model=FakeModel()))

    diagnostics = turn_executor_for(agent)._terminal_reasoning_model_diagnostics()

    assert diagnostics["model_adapter"] == "FakeModel"
    assert (
        diagnostics["model_config_model_id"]
        == "litellm_proxy/novita/minimax/minimax-m3"
    )
    assert diagnostics["model_config_stream"] is True
    assert diagnostics["model_config_reasoning_effort"] == "medium"
    assert diagnostics["model_config_params"]["api_key"] == "[redacted]"


def test_reasoning_summary_repair_notification_is_gateway_visible(tmp_path) -> None:
    send_message = AsyncMock()
    agent = SimpleNamespace(
        id="agent_1",
        name="Assistant",
        team_comms=SimpleNamespace(send_message=send_message),
        _logger=_quiet_logger(),
    )
    repair = ReasoningSummaryRepair(
        provider="litellm",
        model_id="openai/gpt-5.6-luna",
        requested_summary="detailed",
        override_path=tmp_path / "LLM_OVERRIDES.yaml",
        yaml_path=("model_capabilities.litellm.openai/gpt-5.6-luna.reasoning_summary"),
        backup_path=tmp_path / "LLM_OVERRIDES.yaml.bak",
        changed=True,
    )

    notified = asyncio.run(
        turn_executor_for(agent)._notify_user_of_reasoning_summary_repair(
            repair=repair,
            task_id="task_1",
            msg_header=MessageHeader(response_routing_key="gateway.reply"),
            msg_meta=MessageMeta(
                conversation_id="conversation_1",
                gateway_context=GatewayContext(session_key="session_1"),
            ),
        )
    )

    assert notified is True
    envelope = send_message.await_args.kwargs["message"]
    assert envelope.msg_content.reason == "reasoning_summary_unsupported_repaired"
    assert (
        "ensure model_capabilities.litellm.openai/gpt-5.6-luna.reasoning_summary is null"
        in (envelope.msg_content.text)
    )
    assert send_message.await_args.kwargs["routing_key"] == "gateway.reply"


def _failover_outcome(
    *,
    retry_inline: bool = True,
    selection_reason: str = "provider_failover",
) -> model_failover_runtime.ModelFailoverOutcome:
    return model_failover_runtime.ModelFailoverOutcome(
        from_candidate=model_failover_runtime.ModelCandidate(
            provider="litellm",
            model_id="openai/primary-model",
        ),
        to_candidate=model_failover_runtime.ModelCandidate(
            provider="openai",
            model_id="fallback-model",
        ),
        notice="Switched model provider.",
        retry_inline=retry_inline,
        requeue_required=not retry_inline,
        selection_reason=selection_reason,
    )


def test_model_failover_notification_is_gateway_system_message() -> None:
    send_message = AsyncMock()
    agent = SimpleNamespace(
        id="agent_1",
        name="Assistant",
        llm_failover={"enabled": True, "notify_user": True},
        instance_config_path=None,
        team_comms=SimpleNamespace(send_message=send_message),
        _logger=_quiet_logger(),
    )
    gateway_context = GatewayContext(
        session_key="session_1", delivery_mode="interactive"
    )
    task = Task(
        task_id="task_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Finish the request.",
    )

    notified = asyncio.run(
        turn_executor_for(agent)._notify_user_of_model_failover(
            outcome=_failover_outcome(),
            task_id=task.task_id,
            msg_content=task,
            msg_header=MessageHeader(response_routing_key="gateway.reply"),
            msg_meta=MessageMeta(
                msg_correlation_id="task_correlation",
                conversation_id="conversation_1",
                gateway_context=gateway_context,
            ),
        )
    )

    assert notified is True
    envelope = send_message.await_args.kwargs["message"]
    assert isinstance(envelope.msg_content, UserNotification)
    assert envelope.msg_content.reason == "model_provider_failover"
    assert "litellm/openai/primary-model" in envelope.msg_content.text
    assert "openai/fallback-model" in envelope.msg_content.text
    assert "is retrying the request" in envelope.msg_content.text
    assert envelope.msg_meta.msg_correlation_id != "task_correlation"
    assert envelope.msg_meta.msg_correlation_id == envelope.msg_content.notification_id
    assert envelope.msg_header.idempotency_key == envelope.msg_content.notification_id
    assert envelope.msg_meta.gateway_context is not gateway_context
    assert send_message.await_args.kwargs["routing_key"] == "gateway.reply"


@pytest.mark.asyncio
async def test_provider_context_retry_is_suppressed_after_tool_activity() -> None:
    error = RuntimeError("maximum context length exceeded")
    task_manager = SimpleNamespace(
        operations_runtime=TaskOperationRuntime(), append_history_entry=MagicMock()
    )
    agent = SimpleNamespace(
        id="agent_1",
        name="Agent",
        inner_loop_context={"reactive_overflow": {"max_total_recovery_attempts": 3}},
        _strands_agent=SimpleNamespace(messages=[]),
        _logger=_quiet_logger(),
        task_manager=task_manager,
        _should_recover_context_overflow=lambda: True,
        _is_provider_context_overflow_error=lambda candidate: candidate is error,
        _max_provider_context_retry_attempts=lambda: 1,
    )
    tool_call_limit_handler = SimpleNamespace(tool_sequence=[{"tool": "mutating_tool"}])
    budget_state: dict[str, object] = {}

    with pytest.raises(RuntimeError) as raised:
        await turn_executor_for(agent)._resolve_provider_context_retry(
            task_id="task_1",
            error=error,
            budget_state=budget_state,
            provider_retry_attempt=0,
            tool_call_limit_handler=tool_call_limit_handler,
        )

    assert raised.value is error
    assert budget_state == {}
    details = task_manager.append_history_entry.call_args.kwargs["details"]
    assert details["suppression_reason"] == "tool_activity_started"


def _write(path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _vision_agent(instance_root, *, blob_store: Any = None) -> SimpleNamespace:
    return SimpleNamespace(
        id="agent_vision",
        supports_image_input=True,
        instance_root=str(instance_root),
        blob_store=blob_store,
        _logger=_quiet_logger(),
    )


@pytest.mark.asyncio
async def test_build_strands_prompt_input_includes_image_blocks_when_supported(
    tmp_path,
) -> None:
    blobs = _MemoryBlobStore()
    image_path = _write(
        tmp_path / "state" / "uploads" / "conv_1" / "mystery.png",
        b"\x89PNG\r\n\x1a\nimage-bytes",
    )
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Can you see this?",
        attachments=[_image_attachment(image_path, blobs=blobs)],
    )

    executor = turn_executor_for(_vision_agent(tmp_path, blob_store=blobs))
    prompt = executor._build_strands_prompt_input(
        "full prompt",
        task,
        direct_images=await executor._collect_direct_model_image_blocks(task, conversation_id="conv_1"),
    )

    assert isinstance(prompt, list)
    assert prompt[0]["text"].startswith("full prompt")
    assert "native image content blocks" in prompt[0]["text"]
    assert prompt[1]["text"].startswith("Direct image attachment:")
    assert prompt[2]["image"]["format"] == "png"
    assert prompt[2]["image"]["source"]["bytes"] == image_path.read_bytes()


@pytest.mark.asyncio
async def test_a_turn_reads_its_images_and_their_settings_once_off_the_event_loop(tmp_path) -> None:
    """The turn re-invokes the model once (late guidance); both calls get the image, fetched once from UA1_BLOBS."""

    from collections import deque

    from tests.test_runtime_owner_boundaries import build_turn_owner

    blobs = _MemoryBlobStore()
    image = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG upload")
    prompts: list[Any] = []

    async def invoke(prompt, **_kwargs):
        prompts.append(prompt)
        return result

    executor, result = build_turn_owner(
        invoke=invoke,
        guidance=deque(["", "Use the corrected photo notes", ""]),
        committed=[],
        cleared=[],
        settings_overrides={"supports_image_input": True, "instance_root": str(tmp_path), "blob_store": blobs},
    )
    task = Task(
        task_id="task_photo",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photo.",
        attachments=[_image_attachment(image, blobs=blobs)],
    )

    await executor.process_llm_interaction(task, MessageHeader(), MessageMeta(conversation_id="conv_1"))

    assert len(prompts) == 2
    for prompt in prompts:
        assert [block["image"]["source"]["bytes"] for block in prompt if "image" in block] == [b"\x89PNG upload"]
    assert blobs.get_count == 1  # read once for the turn


@pytest.mark.asyncio
@pytest.mark.parametrize(("first_takes_images", "fallback_takes_images"), [(True, False), (False, True)])
async def test_after_an_inline_failover_each_attempt_sends_images_only_if_its_model_takes_them(
    tmp_path, first_takes_images: bool, fallback_takes_images: bool
) -> None:
    """POST-1: the turn's images are fetched once from UA1_BLOBS, and an inline failover toggles whether they are sent."""

    from collections import deque
    from dataclasses import replace

    from tests.test_runtime_owner_boundaries import build_turn_owner

    blobs = _MemoryBlobStore()
    image = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG upload")
    prompts: list[Any] = []

    async def invoke(prompt, **_kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise RuntimeError("primary model provider is unavailable")
        return result

    executor, result = build_turn_owner(
        invoke=invoke,
        guidance=deque(["", ""]),
        committed=[],
        cleared=[],
        settings_overrides={
            "supports_image_input": first_takes_images,
            "instance_root": str(tmp_path),
            "blob_store": blobs,
        },
    )
    current = {"settings": executor.read_settings()}
    executor.read_settings = lambda: current["settings"]

    async def fail_over(**_kwargs):
        # The configured fallback replaces the turn's model and its settings, then retries inline.
        current["settings"] = replace(current["settings"], supports_image_input=fallback_takes_images)
        return _failover_outcome(retry_inline=True)

    executor.effects = replace(executor.effects, handle_provider_failure=fail_over, should_notify_user=lambda: False)
    task = Task(
        task_id="task_photo",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photo.",
        attachments=[_image_attachment(image, blobs=blobs)],
    )

    await executor.process_llm_interaction(task, MessageHeader(), MessageMeta(conversation_id="conv_1"))

    def images(prompt: Any) -> list[bytes]:
        return [block["image"]["source"]["bytes"] for block in prompt if "image" in block] if isinstance(prompt, list) else []

    assert len(prompts) == 2
    assert images(prompts[0]) == ([b"\x89PNG upload"] if first_takes_images else [])
    assert images(prompts[1]) == ([b"\x89PNG upload"] if fallback_takes_images else [])
    assert blobs.get_count == 1  # read once for the turn when a model first took images


@pytest.mark.asyncio
async def test_direct_image_input_reads_a_delegated_tasks_images_only_with_valid_blob_refs(
    tmp_path, caplog
) -> None:
    """A delegated task's file records are not vouched for by the gateway.

    Records with missing blob refs or inconsistent digests give the model no
    image; a valid UA1_BLOBS attachment still does.
    """

    blobs = _MemoryBlobStore()
    upload = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG upload")
    good = _image_attachment(upload, blobs=blobs).model_copy(update={"attachment_id": "att_upload"})
    no_ref = good.model_copy(update={"attachment_id": "att_no_ref", "storage_refs": []})
    bad_digest = good.model_copy(update={"attachment_id": "att_bad_digest", "sha256": "0" * 64})
    bad_size = good.model_copy(update={"attachment_id": "att_bad_size", "size_bytes": 999})
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photos.",
        parent_task_id="task_parent",
        attachments=[no_ref, bad_digest, bad_size, good],
    )

    with caplog.at_level("WARNING"):
        blocks, diagnostics = await turn_executor_for(
            _vision_agent(tmp_path, blob_store=blobs)
        )._collect_direct_model_image_blocks(task, conversation_id="conv_1")

    images = [block["image"]["source"]["bytes"] for block in blocks if "image" in block]
    assert images == [b"\x89PNG upload"]
    assert {item["attachment_id"]: (item["status"], item.get("reason")) for item in diagnostics} == {
        "att_no_ref": ("skipped", "no_local_copy"),
        "att_bad_digest": ("skipped", "corrupted"),
        "att_bad_size": ("skipped", "corrupted"),
        "att_upload": ("included", None),
    }
    refused = [
        record.getMessage()
        for record in caplog.records
        if "event=attachment_blob_digest_refused" in record.getMessage()
    ]
    assert len(refused) == 2
    assert all(f"task_id={task.task_id}" in message for message in refused)


@pytest.mark.asyncio
async def test_direct_image_input_skips_a_corrupted_blob_and_the_turn_goes_on(tmp_path, caplog) -> None:
    """SEC-2: a corrupted or unreadable blob skips that image without failing the whole turn."""

    blobs = _MemoryBlobStore()
    good_path = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG upload")
    bad_path = _write(tmp_path / "state" / "uploads" / "conv_1" / "bad.png", b"\x89PNG original")
    good_att = _image_attachment(good_path, blobs=blobs).model_copy(update={"attachment_id": "att_good"})
    bad_att = _image_attachment(bad_path, blobs=blobs).model_copy(update={"attachment_id": "att_corrupted"})
    bad_ref = bad_att.blob_ref()
    assert bad_ref is not None
    blobs.payloads[str(bad_ref["sha256"])] = b"\x89PNG TAMPERED"
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photos.",
        attachments=[bad_att, good_att],
    )

    executor = turn_executor_for(_vision_agent(tmp_path, blob_store=blobs))
    with caplog.at_level("WARNING"):
        images = await executor._collect_direct_model_image_blocks(task, conversation_id="conv_1")
    prompt = executor._build_strands_prompt_input("full prompt", task, direct_images=images)

    assert isinstance(prompt, list)
    assert [block["image"]["source"]["bytes"] for block in prompt if "image" in block] == [b"\x89PNG upload"]
    assert any(
        "event=direct_image_read_refused attachment_id=att_corrupted" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_direct_image_input_skips_an_upload_over_the_size_limit_before_reading_it(
    tmp_path, monkeypatch
) -> None:
    from custom_agents.conversation_attachments import LocatedUpload

    blobs = _MemoryBlobStore()
    upload = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG" + bytes(60))
    monkeypatch.setattr("custom_agents.sdk.strands.turn.DIRECT_MODEL_IMAGE_MAX_BYTES", 16)

    async def no_read(*_args, **_kwargs):
        raise AssertionError("an image over the limit was read")

    monkeypatch.setattr(LocatedUpload, "read_bytes_async", no_read)
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photo.",
        attachments=[_image_attachment(upload, blobs=blobs)],
    )

    blocks, diagnostics = await turn_executor_for(
        _vision_agent(tmp_path, blob_store=blobs)
    )._collect_direct_model_image_blocks(task, conversation_id="conv_1")

    assert blocks == []
    assert diagnostics[0]["reason"] == "image_too_large_for_direct_model_input"
    assert (diagnostics[0]["size_bytes"], diagnostics[0]["max_bytes"]) == (64, 16)


@pytest.mark.asyncio
async def test_direct_image_input_refuses_a_blob_with_wrong_digest(
    tmp_path,
) -> None:
    """UA1_BLOBS bytes whose SHA-256 does not match the attachment digest are refused."""

    blobs = _MemoryBlobStore()
    upload = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG upload")
    att = _image_attachment(upload, blobs=blobs)
    ref = att.blob_ref()
    assert ref is not None
    blobs.payloads[str(ref["sha256"])] = b"\x89PNG secret"
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photo.",
        attachments=[att],
    )

    blocks, diagnostics = await turn_executor_for(
        _vision_agent(tmp_path, blob_store=blobs)
    )._collect_direct_model_image_blocks(task, conversation_id="conv_1")

    assert blocks == []
    assert diagnostics[0]["status"] == "skipped"
    assert diagnostics[0]["reason"] == "read_refused"


def test_litellm_formatter_preserves_direct_image_block_as_image_url() -> None:
    formatted = LiteLLMModel.format_request_messages(
        [
            {
                "role": "user",
                "content": [
                    {"text": "describe this image"},
                    {"image": {"format": "png", "source": {"bytes": b"abc"}}},
                ],
            }
        ]
    )

    assert formatted == [
        {
            "role": "user",
            "content": [
                {"text": "describe this image", "type": "text"},
                {
                    "image_url": {
                        "detail": "auto",
                        "format": "image/png",
                        "url": "data:image/png;base64,YWJj",
                    },
                    "type": "image_url",
                },
            ],
        }
    ]


def test_openai_formatter_preserves_direct_image_block_as_image_url() -> None:
    formatted = OpenAIModel.format_request_messages(
        [
            {
                "role": "user",
                "content": [
                    {"text": "describe this image"},
                    {"image": {"format": "png", "source": {"bytes": b"abc"}}},
                ],
            }
        ]
    )

    assert formatted == [
        {
            "role": "user",
            "content": [
                {"text": "describe this image", "type": "text"},
                {
                    "image_url": {
                        "detail": "auto",
                        "format": "image/png",
                        "url": "data:image/png;base64,YWJj",
                    },
                    "type": "image_url",
                },
            ],
        }
    ]

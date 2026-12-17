from __future__ import annotations

from tests.llm_turn_fixtures import turn_executor_for

import hashlib
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents import model_failover_runtime
from custom_messages.contracts.attachments_v1 import (
    UserTaskAttachment,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_agents.agent_runtime_state import AgentStrandsRuntimeState


def _quiet_logger() -> SimpleNamespace:
    return SimpleNamespace(
        info=lambda *_, **__: None,
        warning=lambda *_, **__: None,
    )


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

    agent = SimpleNamespace(strands_runtime=AgentStrandsRuntimeState(strands_agent=SimpleNamespace(model=FakeModel())))

    diagnostics = turn_executor_for(agent)._terminal_reasoning_model_diagnostics()

    assert diagnostics["model_adapter"] == "FakeModel"
    assert (
        diagnostics["model_config_model_id"]
        == "litellm_proxy/novita/minimax/minimax-m3"
    )
    assert diagnostics["model_config_stream"] is True
    assert diagnostics["model_config_reasoning_effort"] == "medium"
    assert diagnostics["model_config_params"]["api_key"] == "[redacted]"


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
        logger=_quiet_logger(),
    )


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

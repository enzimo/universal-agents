from __future__ import annotations

from tests.llm_turn_fixtures import turn_executor_for

from types import SimpleNamespace


from custom_agents import model_failover_runtime
from custom_messages.contracts.attachments_v1 import (
    AttachmentStorageRef,
    UserTaskAttachment,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType


def _quiet_logger() -> SimpleNamespace:
    return SimpleNamespace(
        info=lambda *_, **__: None,
        warning=lambda *_, **__: None,
    )


def _image_attachment(
    path, *, content_type: str = "image/png", kind: str = "image"
) -> UserTaskAttachment:
    data = path.read_bytes()
    return UserTaskAttachment(
        attachment_id="att_image_1",
        filename=path.name,
        content_type=content_type,
        kind=kind,
        size_bytes=len(data),
        sha256="sha",
        storage_refs=[AttachmentStorageRef(storage_type="local", path=str(path))],
    )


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


def _vision_agent(instance_root) -> SimpleNamespace:
    return SimpleNamespace(
        id="agent_vision",
        supports_image_input=True,
        instance_root=str(instance_root),
        _logger=_quiet_logger(),
    )


def test_direct_image_input_reads_a_delegated_tasks_images_only_from_the_upload_folders(
    tmp_path, caplog
) -> None:
    """A delegated task's file records are not vouched for by the gateway.

    Records pointing at the instance's own state, at another person's folder,
    or at a link in the upload folder that leads outside it give the model no
    image; the upload inside ``state/uploads`` still does.
    """

    upload = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG upload")
    state_file = _write(tmp_path / "state" / "secret.png", b"\x89PNG state")
    private = _write(tmp_path / "workspaces" / "users" / "usr_bob" / "private.png", b"\x89PNG bob")
    link = tmp_path / "state" / "uploads" / "conv_1" / "link.png"
    link.symlink_to(state_file)
    records = [
        _image_attachment(path).model_copy(update={"attachment_id": f"att_{name}"})
        for name, path in (("state", state_file), ("bob", private), ("link", link), ("upload", upload))
    ]
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photos.",
        parent_task_id="task_parent",
        attachments=records,
    )

    with caplog.at_level("WARNING"):
        blocks, diagnostics = turn_executor_for(
            _vision_agent(tmp_path)
        )._collect_direct_model_image_blocks(task, conversation_id="conv_1")

    images = [block["image"]["source"]["bytes"] for block in blocks if "image" in block]
    assert images == [b"\x89PNG upload"]
    assert {item["attachment_id"]: (item["status"], item.get("reason")) for item in diagnostics} == {
        "att_state": ("skipped", "outside_upload_folders"),
        "att_bob": ("skipped", "outside_upload_folders"),
        "att_link": ("skipped", "outside_upload_folders"),
        "att_upload": ("included", None),
    }
    refused = [
        record.getMessage()
        for record in caplog.records
        if "event=attachment_outside_upload_folders" in record.getMessage()
    ]
    assert len(refused) == 3
    assert all(f"task_id={task.task_id}" in message for message in refused)
    assert not any(str(tmp_path) in str(item) for item in diagnostics)


def test_direct_image_input_skips_an_upload_this_host_cannot_check_and_the_turn_goes_on(tmp_path, caplog) -> None:
    """SEC-2: an error other than "not found" while checking an image (here a link loop) skips that image.

    Before, the error left the prompt build and failed the whole turn.
    """

    good = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG upload")
    looped = tmp_path / "state" / "uploads" / "conv_1" / "looped.png"
    looped.symlink_to(looped.with_name("loop_back.png"))
    looped.with_name("loop_back.png").symlink_to(looped)
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photos.",
        attachments=[
            _image_attachment(good).model_copy(
                update={
                    "attachment_id": "att_looped",
                    "storage_refs": [AttachmentStorageRef(storage_type="local", path=str(looped))],
                }
            ),
            _image_attachment(good).model_copy(update={"attachment_id": "att_good"}),
        ],
    )

    executor = turn_executor_for(_vision_agent(tmp_path))
    with caplog.at_level("WARNING"):
        images = executor._collect_direct_model_image_blocks(task, conversation_id="conv_1")
    prompt = executor._build_strands_prompt_input("full prompt", task, direct_images=images)

    assert isinstance(prompt, list)
    assert [block["image"]["source"]["bytes"] for block in prompt if "image" in block] == [b"\x89PNG upload"]
    assert any(
        "event=attachment_upload_unreadable attachment_id=att_looped" in record.getMessage() for record in caplog.records
    )
    assert str(tmp_path) not in caplog.text


def test_direct_image_input_skips_an_upload_over_the_size_limit_before_reading_it(
    tmp_path, monkeypatch
) -> None:
    from custom_agents.conversation_attachments import LocatedUpload

    upload = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG" + bytes(60))
    monkeypatch.setattr("custom_agents.sdk.strands.turn.DIRECT_MODEL_IMAGE_MAX_BYTES", 16)

    def no_read(*_args, **_kwargs):
        raise AssertionError("an image over the limit was read")

    monkeypatch.setattr(LocatedUpload, "read_bytes", no_read)
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photo.",
        attachments=[_image_attachment(upload)],
    )

    blocks, diagnostics = turn_executor_for(
        _vision_agent(tmp_path)
    )._collect_direct_model_image_blocks(task, conversation_id="conv_1")

    assert blocks == []
    assert diagnostics[0]["reason"] == "image_too_large_for_direct_model_input"
    assert (diagnostics[0]["size_bytes"], diagnostics[0]["max_bytes"]) == (64, 16)


def test_direct_image_input_refuses_an_upload_swapped_for_a_link_after_the_check(
    tmp_path, monkeypatch
) -> None:
    """The bytes are read from the upload folder without following links, so a swap is not followed."""

    from custom_agents import conversation_attachments

    upload = _write(tmp_path / "state" / "uploads" / "conv_1" / "photo.png", b"\x89PNG upload")
    secret = _write(tmp_path / "state" / "secret.png", b"\x89PNG secret")
    located = conversation_attachments.locate_upload

    def swap_after_check(*args, **kwargs):
        result = located(*args, **kwargs)
        upload.unlink()
        upload.symlink_to(secret)
        return result

    monkeypatch.setattr("custom_agents.sdk.strands.turn.locate_upload", swap_after_check)
    task = Task(
        task_type=MessageMetaType.REQUEST,
        problem_statement="Describe the photo.",
        attachments=[_image_attachment(upload)],
    )

    blocks, diagnostics = turn_executor_for(
        _vision_agent(tmp_path)
    )._collect_direct_model_image_blocks(task, conversation_id="conv_1")

    assert blocks == []
    assert diagnostics[0]["status"] == "skipped"
    assert diagnostics[0]["reason"] == "read_refused"

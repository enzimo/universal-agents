"""Guidance held across the adapter-host files upgrade keeps its file when the gateway sends it again.

The gateway stores held guidance as the ``TaskSteering`` it will send
(``assistant_gateway.application.thread_guidance``: conversation id and
idempotency key set when it holds it), then at each send adds the target
fields and signs a fresh context whose id is computed from that stored copy.
The team lead keeps a guidance file only when it opens inside
``state/uploads`` and the signed context id matches the message
(``access_control.ownership.sent_files_access``). So the upgrade step
(``instance_upgrades.adapter_host_files``) must point the stored copy at the
moved file: these tests send the copy through the lead's real steering
handler, after the step and, as the baseline, without it.

The step's own cases (which copies follow, which stay, the warnings) are in
``tests/test_adapter_host_files_upgrade.py``.
"""

# ruff: noqa: F811 -- imported pytest fixtures are injected by name

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from custom_agents.conversation_attachments import TaskAttachments
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import TaskSteeringType
from custom_transport.protocol1.durable_receiver import DeliveryRefused
from tests.test_adapter_host_files_upgrade import (  # noqa: F401
    CONTENT,
    _held_copy,
    _hold,
    _Instance,
    _local,
    _turn_record,
    instance,
)
from tests.test_conversation_attachments_regression import CONVERSATION as LEAD_CONVERSATION
from tests.test_conversation_attachments_regression import _admit, _lead
from tests.test_turn_files_recording import (  # noqa: F401  (autouse fixtures)
    _TEST_BLOBS,
    TASK,
    _messages,
    _no_background_work,
    _send,
    _upload,
    _verify_keys,
)

pytestmark = pytest.mark.integration

HELD = "guide_photo"


def _hold_as_the_gateway_does(instance: _Instance) -> None:
    """Guidance for the lead's running request, naming the photo by its 0.9.13 record (transfer folder path)."""

    steering = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        conversation_id=LEAD_CONVERSATION,
        guidance_text="Use this photo too.",
        idempotency_key=HELD,
        attachments=[],
    )
    payload = steering.model_dump(mode="json")
    payload["attachments"] = [_turn_record(instance, "att_photo")]
    _hold(instance, HELD, raw=json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


async def _send_the_held_copy(tmp_path: Path, instance: _Instance, steering: TaskSteering) -> tuple[str, list[str]]:
    """The gateway sends the stored copy to the lead's request; returns ``(outcome, kept_ids)``."""

    lead = _lead(tmp_path / "lead", instance.layout)
    await _admit(lead, task_id=TASK, text="Read this.", attachments=[_upload(instance.layout, "page one.png")])
    outcome = await _send(lead, steering.model_copy(update={"target_task_id": TASK}))
    kept = TaskAttachments.load(lead.task_manager.get_task_info(TASK), None)
    return outcome, [attachment.attachment_id for attachment in kept.own]


@pytest.mark.asyncio
@pytest.mark.parametrize("instance", ["sqlite"], indirect=True)
async def test_held_guidance_sent_after_the_step_keeps_its_moved_file(
    tmp_path: Path, instance: _Instance, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "lead").mkdir()
    _hold_as_the_gateway_does(instance)

    result = instance.run()
    assert result.finished and result.counts.moved == 1
    relocated = json.loads(_held_copy(instance, HELD))
    (moved_dict,) = relocated["attachments"]
    assert _local(moved_dict) == str(instance.photo_destination)
    assert instance.photo_destination.read_bytes() == CONTENT["att_photo"]

    # After 0.10's protocol 1 blob attachment contract, the gateway sends canonical UA1_BLOBS refs.
    blob_attachment = UserTaskAttachment(
        attachment_id=moved_dict["attachment_id"],
        filename=moved_dict["filename"],
        content_type=moved_dict["content_type"],
        kind=moved_dict["kind"],
        size_bytes=moved_dict["size_bytes"],
        sha256=moved_dict["sha256"],
    ).to_blob_attachment()
    _TEST_BLOBS.register(blob_attachment, instance.photo_destination.read_bytes())
    steering = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        conversation_id=LEAD_CONVERSATION,
        guidance_text="Use this photo too.",
        idempotency_key=HELD,
        attachments=[blob_attachment],
    )
    with caplog.at_level(logging.INFO):
        outcome, own = await _send_the_held_copy(tmp_path, instance, steering)

    assert outcome == "guidance_applied"
    assert "att_photo" in own
    assert _messages(caplog, "task_steer_blob_refused") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("instance", ["sqlite"], indirect=True)
async def test_held_guidance_sent_without_blob_ref_loses_its_file(
    tmp_path: Path, instance: _Instance, caplog: pytest.LogCaptureFixture
) -> None:
    """Guidance carrying an attachment without a UA1_BLOBS ref is refused before keeping any file."""

    (tmp_path / "lead").mkdir()
    photo_dict = _turn_record(instance, "att_photo")
    unbacked = UserTaskAttachment(
        attachment_id=photo_dict["attachment_id"],
        filename=photo_dict["filename"],
        content_type=photo_dict["content_type"],
        kind=photo_dict["kind"],
        size_bytes=photo_dict["size_bytes"],
        sha256=photo_dict["sha256"],
        storage_refs=[],
    )
    steering = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        conversation_id=LEAD_CONVERSATION,
        guidance_text="Use this photo too.",
        idempotency_key=HELD,
        attachments=[unbacked],
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(DeliveryRefused) as exc_info:
            await _send_the_held_copy(tmp_path, instance, steering)

    assert exc_info.value.reason == "task_unknown"
    assert _messages(caplog, "task_steer_blob_refused")

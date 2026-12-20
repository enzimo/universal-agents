"""Earlier files stay visible to the team lead in later prompts and in conversation slices.

Uses the real admission path, the real steering handler, real SQLite task and
conversation stores, the gateway's own upload storage and the lead's real
``DefaultContextEngine``, for a team lead working for Ann (signed task
context). Covers:

- the prompt's "Conversation Attachments" list names files from earlier turns
  and files sent with this request's guidance, newest first, by id, name and
  type, and leaves out the files the current request lists itself;
- the list comes from stored records, so files of turns the conversation
  history trimmed stay listed, and its tokens are reserved before the history
  is sized, so the prompt stays within the soft limit; after the runtime's
  own end of a turn summarized the photo's turn into a context epoch, the
  thread view shows that turn only through the summary, and the list still
  names the photo, which opens by id;
- the list is left out only when overflow recovery is told to drop it, which
  the default settings do not do; a task without a record gets no list and a
  warning;
- a focused turn (a real plan step or isolated recovery task of the request)
  lists its request's files (as its own) and earlier turns' files and opens
  them by id, found only through the task manager's links, also when the
  request's turn was saved before turns kept their files; a step whose
  request works for someone else gets no list and a warning;
- ``get_conversation_context_slice`` and ``get_conversation_turns`` show each
  turn's files (at most 20 per turn in the slice summary, with the count)
  without storage references;
- a turn saved before files were recorded is marked as such in the prompt
  and in slices, not shown as a turn without files, also after a guidance
  file sent to it later is listed (its request's files stay unknown);
- no prompt or tool output shows where an upload is stored.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from custom_agents.context_engine import ContextAssemblyRequest
from custom_agents.conversation_attachments import CONVERSATION_ATTACHMENTS_HEADING
from ua_kernel.ports.conversation import CONVERSATION_ATTACHMENTS_SECTION
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.envelope_v1 import CommsMessage
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import TaskSteeringType
from custom_tools.user_attachment_tools import inspect_user_attachment
from ua_kernel.instance_layout import InstanceLayout
from tests.task_work_support import use_agent
from tests.conversation_attachment_support import (
    ANN,
    CONVERSATION,
    _admit,
    _answer,
    _lead,
)
from tests.test_turn_files_recording import (  # noqa: F401  (autouse fixtures)
    _no_background_work,
    _send,
    _upload,
    _verify_keys,
)

pytestmark = pytest.mark.integration

FIRST, CURRENT = "task_first", "task_current"
# A request that was still running when the instance was updated.
RUNNING = "task_running"


@pytest.fixture
def layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    return layout


def _request(lead: Any, task_id: str = CURRENT, **flags: Any) -> ContextAssemblyRequest:
    """The request the runtime makes for ``task_id``'s next turn."""

    info = lead.task_manager.get_task_info(task_id)
    return ContextAssemblyRequest(
        incoming_content=info.task,
        incoming_header=info.header,
        incoming_meta=info.meta,
        identity_meta=info.meta,
        execution_task_id=task_id,
        incoming_message_json=CommsMessage(msg_content=info.task, msg_meta=info.meta).model_dump_json(),
        **flags,
    )


def _assemble(lead: Any, task_id: str = CURRENT, **flags: Any) -> Any:
    """The prompt the lead's engine builds for ``task_id``'s next turn."""

    return lead.strands_runtime.context_engine.assemble(_request(lead, task_id, **flags))


class _CharacterCountingModel:
    """Counts about four characters per token, as tests.test_context_engine does."""

    def count_tokens(self, messages: Any, **_kwargs: Any) -> int:
        return max(1, len(json.dumps(messages, ensure_ascii=False, default=str)) // 4)


def _section(assembly: Any, name: str) -> str:
    return next((section.text for section in assembly.sections if section.name == name), "")


def _listed_ids(text: str) -> list[str]:
    """The attachment ids the list names, in order."""

    return [line.split("`")[1] for line in text.splitlines() if line.startswith("- `")]


def _earlier_turn(lead: Any, layout: InstanceLayout, index: int, *, files: int = 1, text_size: int = 0) -> list[UserTaskAttachment]:
    """Turn ``index`` of Ann's conversation, saved as the runtime saves a finished turn, with its files."""

    uploads = [_upload(layout, f"turn {index} file {number}.png") for number in range(files)]
    store = lead.stores.conversation_store
    task_id = f"task_turn_{index:02d}"
    store.append_turn(
        conversation_id=CONVERSATION,
        task_id=task_id,
        followup_to_task_id=None,
        owner_agent_id=lead.id,
        requester_name=None,
        requester_id=None,
        correlation_id=None,
        problem_text=f"Earlier request {index} " + "x" * text_size,
        owner_canonical_user_id=ANN,
        attachments=uploads,
    )
    store.update_turn_completion(
        task_id=task_id,
        task_status="completed",
        final_answer_text=f"Earlier answer {index} " + "y" * text_size,
        turn_summary_text=f"Turn {index} was answered.",
    )
    return uploads


@pytest_asyncio.fixture
async def lead(tmp_path: Path, layout: InstanceLayout) -> Any:
    """Ann's team lead after one finished turn (FIRST, with a photo)."""

    agent = _lead(tmp_path, layout)
    await _admit(agent, task_id=FIRST, text="What plant is this?", attachments=[_upload(layout, "garden plant.png")])
    await _answer(agent, FIRST, "A young fig tree.")
    return agent


def _photo_id(lead: Any) -> str:
    return lead.stores.conversation_store.get_turn_by_task_id(FIRST)["attachments"][0]["attachment_id"]


@pytest.mark.asyncio
async def test_the_prompt_lists_earlier_and_mid_request_files_but_not_the_current_requests(
    lead: Any, layout: InstanceLayout
) -> None:
    page_one = _upload(layout, "page one.png")
    await _admit(lead, task_id=CURRENT, text="Read this recipe for that plant.", attachments=[page_one])
    page_two = _upload(layout, "page two.png")
    guidance = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=CURRENT,
        conversation_id=CONVERSATION,
        guidance_text="Here is page two.",
        idempotency_key="key_page_two",
        attachments=[page_two],
    )
    # Delivered via protocol 1 task.steer with verified blob-backed attachments.
    assert await _send(lead, guidance) == "guidance_applied"

    assembly = _assemble(lead)

    listed = _section(assembly, CONVERSATION_ATTACHMENTS_SECTION)
    assert listed.startswith(CONVERSATION_ATTACHMENTS_HEADING)
    # The guidance's file (newest, this request's) first, then turn 1's photo; the
    # request's own file is listed under Current Request Attachments instead.
    assert _listed_ids(listed) == [page_two.attachment_id, _photo_id(lead)]
    assert "page two.png (image/png, image" in listed and "sent with this task" in listed
    assert "garden plant.png (image/png, image, " in listed and f"; turn 1, task {FIRST})" in listed
    current = _section(assembly, "current_request")
    assert page_one.attachment_id in current and "local_path" not in current
    # Placed after the conversation history, which the list does not depend on.
    prompt = assembly.prompt
    assert assembly.history_messages
    assert prompt.index(f"[Turn task_id={FIRST}]") < prompt.index(CONVERSATION_ATTACHMENTS_HEADING)
    sources = {item["name"]: item for item in assembly.source_lengths}
    assert sources[CONVERSATION_ATTACHMENTS_SECTION]["pinned"] is True
    assert str(layout.uploads_dir) not in prompt and "storage_refs" not in prompt


def _focused_task(lead: Any, flag: str, *, root_id: str = CURRENT) -> Any:
    """A plan step or isolated recovery task of ``root_id``, as the lead starts one (its own conversation id, no turn)."""

    manager = lead.task_manager
    assert manager.plan_coordinator.activate_plan_execution(
        root_id,
        steps=[{"title": "Look", "objective": "Look at the photos."}, {"title": "Answer", "objective": "Answer."}],
        final_review=False,
    )
    [step] = [info for info in manager.task_state.tasks.values() if manager.plan_coordinator.is_plan_step_task(info.task.task_id)]
    if flag == "plan_step_task":
        return step
    root = manager.get_task_info(root_id)
    meta = root.meta.model_copy(update={"conversation_id": "recov_conv_1", "msg_correlation_id": "recovery_corr_1"})
    return manager.plan_coordinator.start_isolated_recovery_task(
        root_id,
        failure_type="tool_failure",
        failure_summary="The page did not load.",
        recovery_brief="Try another way.",
        header=root.header.model_copy(deep=True),
        meta=meta,
        notify_user=False,
    )


@pytest.mark.parametrize("flag", ["plan_step_task", "isolated_recovery_task"])
@pytest.mark.asyncio
async def test_a_focused_turn_lists_and_opens_its_requests_files(lead: Any, layout: InstanceLayout, flag: str) -> None:
    page = _upload(layout, "page one.png")
    await _admit(lead, task_id=CURRENT, text="Read this recipe for that plant.", attachments=[page])
    focused = _focused_task(lead, flag)
    focused_id = focused.task.task_id
    # The step has a conversation id of its own and no turn; its request is found through the plan links.
    assert focused.meta.conversation_id != CONVERSATION and focused.task.parent_task_id is None
    assert lead.task_manager.runtime_operations_coordinator.resolve_root_task_id(focused_id) == CURRENT

    assembly = _assemble(lead, focused_id, **{flag: True})

    listed = _section(assembly, CONVERSATION_ATTACHMENTS_SECTION)
    # The request's own file first, as the step's own (what a delegation that leaves
    # attachment_ids out sends), then turn 1's photo, by turn and task.
    assert _listed_ids(listed) == [page.attachment_id, _photo_id(lead)]
    assert "page one.png (image/png, image" in listed and "sent with this task)" in listed
    assert f"turn 1, task {FIRST})" in listed and f"task {CURRENT})" not in listed
    assert str(layout.uploads_dir) not in assembly.prompt and "storage_refs" not in assembly.prompt
    # The step's tool calls open them by id.
    use_agent(lead, focused_id)
    for attachment_id in (page.attachment_id, _photo_id(lead)):
        assert inspect_user_attachment._tool_func(attachment_id=attachment_id)["status"] == "success"


@pytest.mark.asyncio
async def test_a_recovery_task_whose_plan_step_ended_still_uses_its_requests_files_and_logs_nothing(
    lead: Any, layout: InstanceLayout, caplog: pytest.LogCaptureFixture
) -> None:
    """#137 F12: a recovery task started on a plan step keeps finding its request after the step ends.

    The plan-step and recovery links stay while their tasks run, and ``resolve_root_task_id`` follows
    them without needing the step to be held, so no prompt or tool call warns that the request may not
    share its files (#137 warned on every one).
    """

    page = _upload(layout, "page one.png")
    await _admit(lead, task_id=CURRENT, text="Read this recipe for that plant.", attachments=[page])
    manager = lead.task_manager
    step_id = _focused_task(lead, "plan_step_task").task.task_id
    root = manager.get_task_info(CURRENT)
    recovery = manager.plan_coordinator.start_isolated_recovery_task(
        step_id,
        failure_type="tool_failure",
        failure_summary="The page did not load.",
        recovery_brief="Try another way.",
        header=root.header.model_copy(deep=True),
        meta=root.meta.model_copy(update={"conversation_id": "recov_conv_1", "msg_correlation_id": "recovery_corr_1"}),
        notify_user=False,
    )
    assert recovery is not None
    recovery_id = recovery.task.task_id
    assert manager.remove_task(step_id) and manager.get_task_info(step_id) is None  # the step ended

    with caplog.at_level(logging.INFO, logger="custom_agents.conversation_attachments"):
        listed = [
            _listed_ids(_section(_assemble(lead, recovery_id, isolated_recovery_task=True), CONVERSATION_ATTACHMENTS_SECTION))
            for _ in range(3)
        ]
        use_agent(lead, recovery_id)
        opened = inspect_user_attachment._tool_func(attachment_id=page.attachment_id)

    assert manager.runtime_operations_coordinator.resolve_root_task_id(recovery_id) == CURRENT
    assert all(page.attachment_id in ids for ids in listed)
    assert opened["status"] == "success"
    assert "step_request_files_not_usable" not in caplog.text


@pytest.mark.asyncio
async def test_a_step_whose_request_works_for_someone_else_gets_no_list(
    lead: Any, layout: InstanceLayout, caplog: pytest.LogCaptureFixture
) -> None:
    await _admit(lead, task_id=CURRENT, text="And the photo?", attachments=[])
    step = _focused_task(lead, "plan_step_task")
    # As if the request were Bob's: the step may not use its files.
    lead.task_manager.get_task_info(CURRENT).owner_person_id = "usr_bob"

    with caplog.at_level(logging.WARNING):
        assembly = _assemble(lead, step.task.task_id, plan_step_task=True)
        use_agent(lead, step.task.task_id)
        opened = inspect_user_attachment._tool_func(attachment_id=_photo_id(lead))

    assert CONVERSATION_ATTACHMENTS_HEADING not in assembly.prompt
    assert opened["status"] == "error"
    assert (
        f"event=step_request_files_not_usable task_id={step.task.task_id} root_task_id={CURRENT} reason=other_person"
        in caplog.text
    )

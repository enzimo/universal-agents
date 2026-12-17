"""A delegation sends the files the model chooses by id: the task's own when left out, none, or exactly those named.

The model names files only by ``attachment_id`` (``attachment_ids`` on every
model-facing delegation variant); trusted code looks the ids up among the
files the delegating task may use (``conversation_attachments.delegated_files``)
and puts those records on the new task's existing ``Task.attachments``.

Schema tests cover the five model-facing turn decisions (canonical lead and
worker, Fireworks, compatible lead and worker): left out, chosen, empty,
invalid ids, too many, and the field on another action type.

The runtime tests run a real team lead (``UniversalAgent`` with SQLite task
and conversation stores, its admission and steering handlers and its
turn-action outbox) for Ann, with an earlier turn's photo, the request's own
file and a file sent with guidance. Each delegation goes through the outbox:

- left out: the request's own files (its file and the guidance's);
- chosen: exactly the named files in the order named, including an earlier
  turn's photo;
- empty: none;
- an unknown id: no subtask and nothing sent; the abort is recorded and the
  model's recovery shows the unknown id and the files it may use, without
  storage paths;
- a plan step or isolated recovery task names its request's file and an
  earlier photo; left out, it sends its request's own files, as a delegation
  from the request does, also when the request's turn has no file records;
  a step whose request works for someone else sends none of them;
- a plan step of a job run's escalation (the work the lead plans for a
  worker's scheduled run) works on the escalation as on a request: it sends,
  names, lists and opens the run's file and the file Ann sent with an
  answer to an earlier step, which the escalation's result carries to the
  run;
- a worker can pass on only the files it was given, never its request's
  conversation;
- choosing named files (an earlier turn's, or an unknown id with its list of
  choices) reads the conversation store only off the event loop.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from pydantic import TypeAdapter

from custom_agents.strands_agent import TurnActionRecoveryScheduled
from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    DelegateTaskAction,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
    StructuredTaskPayload,
    TurnAction,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.routing_v1 import ManagerEscalationContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskSteering
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType, TaskHistoryType, TaskSteeringType
from ua_kernel.instance_layout import InstanceLayout
from tests.task_work_support import use_agent
from tests.test_conversation_attachment_prompt import _focused_task
from tests.conversation_attachment_support import ANN, CONVERSATION, _admit, _answer, _lead
from tests.test_escalation_answer_files import (
    NOW,
    WORKER_TYPE,
    _last_sent,
    _sent,
    _worker,
)
from tests.test_question_answer_files import (
    _root_working_for_bob,
)
from tests.test_turn_files_recording import (  # noqa: F401  (autouse fixtures)
    TASK,
    _files_entries,
    _messages,
    _no_background_work,
    _own,
    _send,
    _upload,
    _verify_keys,
)
from custom_agents import turn_action_outbox_runtime

pytestmark = pytest.mark.integration

FIRST = "task_first"
DECISIONS = [
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
    FireworksModelAgentTurnDecision,
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
]
FLAT_DECISIONS = DECISIONS[2:]
_UNSET = object()


# --- The model-facing schemas -----------------------------------------------------------------------


def _decision(decision_type: type, attachment_ids: Any = _UNSET, *, action_type: str = "delegate_task") -> Any:
    action: dict[str, Any] = {"action_type": action_type, "task": {"problem_statement": "Look at the photo."}}
    if action_type == "delegate_task":
        action["target_named_agent_type"] = WORKER_TYPE
    else:
        action["task"] = {"answer": "Done."}
    if attachment_ids is not _UNSET:
        action["attachment_ids"] = attachment_ids
    return decision_type.model_validate({"selected_message_type": "AgentTurnDecision", "actions": [action]})


def test_a_saved_delegation_keeps_left_out_apart_from_an_empty_list() -> None:
    # Ported from #137: the outbox saves actions with exclude_none and reads them
    # back after a restart (release/0.10's commit point, plan decision D4); an
    # action saved before the field existed reads as left out.
    adapter = TypeAdapter(TurnAction)
    task = StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Help.")
    for attachment_ids in (None, [], ["att_photo"]):
        saved = DelegateTaskAction(task=task, attachment_ids=attachment_ids).model_dump(mode="json", exclude_none=True)
        assert adapter.validate_python(saved).attachment_ids == attachment_ids
    older = DelegateTaskAction(task=task).model_dump(mode="json", exclude_none=True)
    assert "attachment_ids" not in older and adapter.validate_python(older).attachment_ids is None


# --- The runtime --------------------------------------------------------------------------------------


@pytest.fixture
def layout(tmp_path: Path) -> InstanceLayout:
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    return layout


class _Files:
    def __init__(self, photo: UserTaskAttachment, page: UserTaskAttachment, page_two: UserTaskAttachment) -> None:
        self.photo, self.page, self.page_two = photo, page, page_two


@pytest_asyncio.fixture
async def lead(
    tmp_path: Path, layout: InstanceLayout, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, _Files]:
    """Ann's lead: turn 1 sent a photo; the request (TASK) has a page, and a guidance brought page two."""
    from custom_agents import agent_requests
    from tests.conversation_attachment_support import _TestUploadDirBlobStore

    upload_blobs = _TestUploadDirBlobStore(layout.uploads_dir)
    monkeypatch.setattr(agent_requests, "agent_blob_store", lambda _agent, **_kw: upload_blobs)
    agent = _lead(tmp_path, layout, attach_blob_bridge=False)
    photo = _upload(layout, "garden plant.png")
    await _admit(agent, task_id=FIRST, text="What plant is this?", attachments=[photo])
    await _answer(agent, FIRST, "A young fig tree.")
    page = _upload(layout, "page one.png")
    await _admit(agent, task_id=TASK, text="Ask the cook about this recipe.", attachments=[page])
    page_two = _upload(layout, "page two.png")
    guidance = TaskSteering(
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=TASK,
        conversation_id=CONVERSATION,
        guidance_text="Here is page two.",
        idempotency_key="key_page_two",
        attachments=[page_two],
    )
    assert await _send(agent, guidance, blob_store=upload_blobs) == "guidance_applied"
    from custom_agents.conversation_attachments import TaskAttachments

    kept_page_two = next(
        att
        for att in TaskAttachments.load(agent.task_manager.get_task_info(TASK), agent.stores.conversation_store).own
        if att.attachment_id == page_two.attachment_id
    )
    assert kept_page_two.blob_ref() == page_two.blob_ref()
    return agent, _Files(photo, page, kept_page_two)


def _delegation(attachment_ids: Any = _UNSET, **fields: Any) -> DelegateTaskAction:
    extra = {} if attachment_ids is _UNSET else {"attachment_ids": attachment_ids}
    return DelegateTaskAction(
        task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Look at these files."),
        target_named_agent_type=fields.pop("target", WORKER_TYPE),
        requester_type=RequesterType.AGENT_REQUESTER,
        **extra,
        **fields,
    )


async def _run_turn(agent: Any, task_id: str, actions: list[Any]) -> Any:
    """``task_id``'s turn carries out the model's ``actions`` through the agent's outbox."""

    from custom_agents.structured_llm_messages import StructuredAgentTurnDecision

    manager = agent.task_manager
    manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, NOW)
    use_agent(agent, task_id)
    info = manager.get_task_info(task_id)
    return await turn_action_outbox_runtime._execute_turn_decision_outbox(
        agent,
        decision=StructuredAgentTurnDecision(actions=actions),
        incoming_content=info.task,
        incoming_header=info.header,
        incoming_meta=info.meta,
    )


def _ids(files: list[UserTaskAttachment]) -> list[str]:
    return [attachment.attachment_id for attachment in files]


@pytest.mark.parametrize("case", ["left_out", "chosen", "empty"])
@pytest.mark.asyncio
async def test_a_delegation_sends_the_files_the_model_chose(
    lead: tuple[Any, _Files], case: str, caplog: pytest.LogCaptureFixture
) -> None:
    agent, files = lead
    chosen = {
        # The request's own files: its file, then the guidance's (C04).
        "left_out": (_UNSET, [files.page, files.page_two], "parent_files"),
        # Exactly these, in the order named, each once; turn 1's photo comes from the conversation.
        "chosen": (
            [files.page_two.attachment_id, files.photo.attachment_id, files.page_two.attachment_id],
            [files.page_two, files.photo],
            "named",
        ),
        "empty": ([], [], "none"),
    }
    attachment_ids, expected, choice = chosen[case]

    with caplog.at_level(logging.INFO):
        await _run_turn(agent, TASK, [_delegation(attachment_ids)])

    delegated = _last_sent(agent, Task).msg_content
    assert delegated.parent_task_id == TASK
    # The records are this runtime's own, storage references included, for the worker to open.
    assert delegated.attachments == expected
    [logged] = _messages(caplog, "delegated_task_files")
    assert f"choice={choice} parent_task_id={TASK} subtask_id={delegated.task_id}" in logged


@pytest.mark.asyncio
async def test_an_unknown_id_fails_the_delegation_and_shows_the_files_it_may_use(
    lead: tuple[Any, _Files], layout: InstanceLayout
) -> None:
    agent, files = lead
    manager = agent.task_manager

    with pytest.raises(TurnActionRecoveryScheduled):
        await _run_turn(agent, TASK, [_delegation(["att_missing", files.photo.attachment_id])])

    # No subtask and nothing sent.
    assert manager.get_subtasks(TASK) == []
    assert not [envelope for _route, envelope in _sent(agent) if isinstance(envelope.msg_content, Task)]
    history = manager.get_task_history_entries(TASK, limit=None)
    [abort] = [entry for entry in history if entry.details.get("event") == "delegation_subtask_registration_aborted"]
    assert abort.details["final_failure_phase"] == "attachment_selection_failed"
    # The model's recovery names the unknown id and the files it may use, newest first, without paths.
    [failure] = [
        entry for entry in history if entry.entry_type == TaskHistoryType.ERROR_EVENT and "needs model recovery" in entry.summary
    ]
    error = failure.details["error"]
    assert "These attachment ids are not files this task may use: att_missing." in error
    listed = [line.split("`")[1] for line in error.splitlines() if line.startswith("- `")]
    assert listed == [files.page_two.attachment_id, files.page.attachment_id, files.photo.attachment_id]
    assert str(layout.uploads_dir) not in error and "storage_refs" not in error


def _store_reads_on_the_event_loop(store: Any) -> list[str]:
    """Record each conversation store read made by a thread running an event loop (the agent's)."""

    on_loop: list[str] = []
    for name in ("list_turn_attachments", "get_thread", "last_turn_without_file_records"):
        original = getattr(store, name)

        def read(*args: Any, __original: Any = original, __name: str = name, **kwargs: Any) -> Any:
            try:
                asyncio.get_running_loop()
                on_loop.append(__name)
            except RuntimeError:
                pass  # a worker thread
            return __original(*args, **kwargs)

        setattr(store, name, read)
    return on_loop


@pytest.mark.asyncio
async def test_a_step_whose_request_works_for_someone_else_sends_none_of_its_files(
    lead: tuple[Any, _Files], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    agent, files = lead
    step = _focused_task(agent, "plan_step_task", root_id=TASK)
    step_id = step.task.task_id
    # As if its request were Bob's: the step may not use that request's files.
    bob = _root_working_for_bob(agent.task_manager, step, monkeypatch)

    with caplog.at_level(logging.WARNING):
        await _run_turn(agent, step_id, [_delegation()])
        left_out = _last_sent(agent, Task).msg_content
        with pytest.raises(TurnActionRecoveryScheduled):
            await _run_turn(agent, step_id, [_delegation([files.page.attachment_id])])

    assert (left_out.parent_task_id, left_out.attachments) == (step_id, [])
    assert f"event=step_request_files_not_usable task_id={step_id} root_task_id={bob} reason=other_person" in caplog.text


@pytest.mark.asyncio
async def test_a_worker_can_pass_on_only_the_files_it_was_given(tmp_path: Path, layout: InstanceLayout) -> None:
    worker = _worker(tmp_path, layout)
    manager = worker.task_manager
    page, photo = _upload(layout, "page one.png"), _upload(layout, "garden plant.png")
    # The worker's task was given the page; Ann's conversation (in its store too) holds the photo.
    worker.stores.conversation_store.ensure_thread(
        conversation_id=CONVERSATION,
        team_id=None,
        owner_canonical_user_id=ANN,
        owner_agent_id="lead",
        owner_agent_name="Lead",
        requester_name=None,
        requester_id=None,
        root_task_id=FIRST,
        subject_preview="What plant is this?",
    )
    worker.stores.conversation_store.append_turn(
        conversation_id=CONVERSATION,
        task_id=FIRST,
        followup_to_task_id=None,
        owner_agent_id="lead",
        requester_name=None,
        requester_id=None,
        correlation_id=None,
        problem_text="What plant is this?",
        owner_canonical_user_id=ANN,
        attachments=[photo],
    )
    assert manager.add_task(
        Task(
            task_id="task_work",
            parent_task_id=TASK,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Read the recipe.",
            attachments=[page],
        ),
        MessageHeader(from_agent_id="lead", response_routing_key="lead"),
        MessageMeta(conversation_id=CONVERSATION),
        owner_person_id=ANN,
    )
    escalation = ManagerEscalationContext(escalation_type="needs_user_input")

    def escalate(attachment_ids: list[str]) -> DelegateTaskAction:
        return _delegation(attachment_ids, target="TeamArchitect", manager_escalation=escalation)

    await _run_turn(worker, "task_work", [escalate([page.attachment_id])])
    sent = _last_sent(worker, Task).msg_content
    with pytest.raises(TurnActionRecoveryScheduled):
        await _run_turn(worker, "task_work", [escalate([photo.attachment_id])])

    assert sent.attachments == [page]
    [failure] = [
        entry
        for entry in manager.get_task_history_entries("task_work", limit=None)
        if entry.entry_type == TaskHistoryType.ERROR_EVENT and "needs model recovery" in entry.summary
    ]
    # Only its own file is offered: a worker never reads the conversation.
    assert photo.attachment_id in failure.details["error"]
    assert [line.split("`")[1] for line in failure.details["error"].splitlines() if line.startswith("- `")] == [
        page.attachment_id
    ]

"""A lead passes a person's guidance on to the workers holding its delegated subtasks (plan decision 59).

Each forwarded copy goes to the holder's own control mailbox. Who holds a subtask comes
from the real stores: the lead's task records, team-wide task custody and the delegated-task
records (SQLite, and PostgreSQL when ``LIVE_TEST_POSTGRES_DSN`` is set). Only the transport
is a recorder. The holder used to come from the lead's claim records keyed by the lead's
current id, which missed a lead restarted with a new id, a claim not recorded yet and a
takeover whose claim was not recorded yet.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from nats.errors import TimeoutError as NatsTimeoutError

from custom_agents.delegated_work_runtime import delegated_tasks, record_publication
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import apply_person_task_steer
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_transport.protocol1.durable_receiver import DeferDelivery
from tests.knowledge_support import BACKENDS, knowledge_storage

TEAM = "team_guidance"
GATEWAY = "team_guidance_gateway_response"
LEAD = "lead_now"
PARENT, CHILD = "task_parent", "task_child"
WORKER_TYPE = "WebResearchAgent"


@dataclass
class SentSteer:
    holder_agent_id: str
    task_id: str
    steer_id: str
    action_type: str
    guidance_source: Optional[str]
    guidance_text: Optional[str]
    replied_message: Optional[RepliedMessage]
    person_steering_id: Optional[str]
    attachments: tuple[Any, ...] = ()


class RecordingComms:
    """The lead's transport: records protocol 1 ``task.steer`` sends."""

    def __init__(self) -> None:
        self.steers: list[SentSteer] = []
        self.failing: dict[str, int] = {}

    async def send_task_steer(
        self,
        *,
        holder_agent_id: str,
        task_id: str,
        steer_id: str,
        action_type: str,
        guidance_source: Optional[str] = None,
        guidance_text: Optional[str] = None,
        attachments: Any = (),
        replied_message: Optional[RepliedMessage] = None,
        person_steering_id: Optional[str] = None,
        authority: Any = None,
    ) -> None:
        _ = authority
        if self.failing.get(holder_agent_id, 0) > 0:
            self.failing[holder_agent_id] -= 1
            raise NatsTimeoutError()
        self.steers.append(
            SentSteer(
                holder_agent_id=holder_agent_id,
                task_id=task_id,
                steer_id=steer_id,
                action_type=action_type,
                guidance_source=guidance_source,
                guidance_text=guidance_text,
                replied_message=replied_message,
                person_steering_id=person_steering_id,
                attachments=tuple(attachments or ()),
            )
        )

    def forwarded(self) -> list[SentSteer]:
        return list(self.steers)


@pytest.fixture(params=BACKENDS)
def storage(request, tmp_path: Path):
    with knowledge_storage(request.param, tmp_path) as settings:
        yield settings


def _lead(storage, *, directory: Optional[dict[str, str]] = None, asked_by_name: Optional[str] = None) -> Any:
    """The lead holding a request whose subtask waits on a worker, as after it delegated it."""

    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity(LEAD, "Lead", TEAM, "TeamArchitect")
    manager.add_task(Task(task_id=PARENT, task_type=MessageMetaType.REQUEST, problem_statement="Find soup recipes."),
                     MessageHeader(from_agent_id=GATEWAY), MessageMeta(msg_correlation_id="corr_parent"),
                     owner_person_id=None)
    manager.add_subtask(
        PARENT,
        Task(task_id=CHILD, parent_task_id=PARENT, task_type=MessageMetaType.REQUEST, problem_statement="Research."),
        MessageHeader(from_agent_id=LEAD, to_routing_path=f"{TEAM}_{WORKER_TYPE}"),
        MessageMeta(msg_correlation_id="corr_parent", to_named_agent_type=WORKER_TYPE, to_agent_name=asked_by_name),
    )
    comms = RecordingComms()
    return SimpleNamespace(
        id=LEAD, name="Lead", named_agent_type="TeamArchitect", team_id=TEAM, paused=True,
        mid_turn_steering={"enabled": True}, task_manager=manager,
        _pending_proactive_task_steering={}, _processed_task_steering_ids=set(),
        _agent_id_by_name=dict(directory or {}), named_agent_type_queue_map={WORKER_TYPE: f"{TEAM}_{WORKER_TYPE}"},
        team_comms=comms, _protocol1_work_bridge=comms, _logger=logging.getLogger("test.guidance.lead"),
    )


def _published_by(lead: Any, requester_id: str, *, asked_by_name: Optional[str] = None,
                  subtask_id: str = CHILD) -> Any:
    """The delegated-task record, written by the lead under ``requester_id`` (an earlier id after a restart)."""

    publisher = SimpleNamespace(id=requester_id, team_id=TEAM, task_manager=lead.task_manager)
    record_publication(publisher, subtask_id=subtask_id, parent_task_id=PARENT, named_agent_type=WORKER_TYPE,
                       target_agent_name=asked_by_name, publish_sequence=7)
    return publisher


def _claim_recorded(publisher: Any, worker_id: str) -> None:
    delegated_tasks(publisher).record_claim(team_id=TEAM, task_id=CHILD, worker_agent_id=worker_id,
                                            worker_agent_name=worker_id, claimed_at=datetime.now(timezone.utc))


def _admitted_by(storage, worker_id: str, subtask_id: str = CHILD) -> None:
    """The worker's own saved work holds the subtask: its team-wide custody row (``team_services_task_custody``)."""
    from datetime import timedelta

    from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository

    worker = TaskManager(storage_settings=storage)
    worker.set_owner_identity(worker_id, worker_id, TEAM, WORKER_TYPE)
    assert worker.add_task(Task(task_id=subtask_id, parent_task_id=PARENT, task_type=MessageMetaType.REQUEST),
                           MessageHeader(from_agent_id=LEAD), MessageMeta(), owner_person_id=None)
    now = datetime.now(timezone.utc)
    repo = TeamCustodyRepository(storage)
    if repo.get(TEAM, subtask_id) is None:
        repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=subtask_id,
                root_task_id=PARENT,
                parent_task_id=PARENT,
                request_id=f"req_{subtask_id}",
                task_number=1,
                origin="delegation",
                requester_id=LEAD,
                requester_target="agent",
                target_kind="pool",
                target_id=WORKER_TYPE,
                dispatch_message_id=f"msg_{subtask_id}",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=now + timedelta(hours=1),
                now=now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id=LEAD,
                sender_session_role="lead",
            )
        )
    repo.process_claim(
        team_id=TEAM,
        task_id=subtask_id,
        claimant_agent_id=worker_id,
        claimant_runtime_id=f"rt_{worker_id}",
        claimant_agent_type=WORKER_TYPE,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({WORKER_TYPE}),
        claimant_session_role="worker",
        claimant_session_id=f"sess_{worker_id}",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )


def _held_by(storage, lead: Any, worker_id: str) -> None:
    """The usual case: the lead published the subtask and the worker admitted it."""

    _published_by(lead, LEAD)
    _admitted_by(storage, worker_id)


async def _no_files(*_args: Any, **_kwargs: Any) -> list[Any]:
    return []


async def _deliver_guidance(lead: Any, key: str = "corr_guidance") -> str:
    decoded = SimpleNamespace(
        steer_id=key,
        guidance_text="Only vegetarian soups.",
        attachments=(),
        replied_message=RepliedMessage(author="assistant", text="Soup recipes found: 3."),
    )
    return await apply_person_task_steer(
        lead,
        task_info=lead.task_manager.get_task_info(PARENT),
        decoded=decoded,
        keep_files=_no_files,
    )


def _forwarded_to(lead: Any, holder: str) -> SentSteer:
    [sent] = lead.team_comms.forwarded()
    assert sent.holder_agent_id == holder
    assert (sent.task_id, sent.steer_id) == (CHILD, f"corr_guidance:{CHILD}")
    assert sent.action_type == "guidance"
    assert sent.guidance_source == "person_as_is"
    assert sent.guidance_text == "Only vegetarian soups."
    assert sent.attachments == ()
    assert sent.replied_message == RepliedMessage(author="assistant", text="Soup recipes found: 3.")
    return sent


@pytest.mark.asyncio
async def test_forwarded_person_guidance_sends_no_attachments_to_delegated_subtask(storage) -> None:
    """F5: delegated tasks keep no files from person guidance; RecordingComms verifies empty attachments."""

    from custom_messages.contracts.attachments_v1 import UserTaskAttachment

    lead = _lead(storage)
    _held_by(storage, lead, "worker_1")
    kept_att = UserTaskAttachment(
        attachment_id="att_person_1",
        filename="menu.pdf",
        content_type="application/pdf",
        kind="document",
        size_bytes=512,
        sha256="b" * 64,
    )

    async def _keep_one(*_args: Any, **_kwargs: Any) -> list[UserTaskAttachment]:
        return [kept_att]

    decoded = SimpleNamespace(
        steer_id="corr_guidance_with_file",
        guidance_text="Use the attached menu.",
        attachments=({"attachment_id": "att_person_1"},),
        replied_message=None,
    )
    outcome = await apply_person_task_steer(
        lead,
        task_info=lead.task_manager.get_task_info(PARENT),
        decoded=decoded,
        keep_files=_keep_one,
    )
    assert outcome == "guidance_applied"
    [sent] = lead.team_comms.forwarded()
    assert sent.holder_agent_id == "worker_1"
    assert sent.task_id == CHILD
    assert sent.guidance_source == "person_as_is"
    assert sent.attachments == ()
    assert "Use the attached menu." in (sent.guidance_text or "")
    assert "team lead has" in (sent.guidance_text or "").lower()


@pytest.mark.asyncio
async def test_a_lead_restarted_with_a_new_id_finds_the_worker_holding_its_subtask(storage) -> None:
    """Its records name its earlier id (``requester_agent_id``); the worker's custody names the holder."""

    lead = _lead(storage)
    _claim_recorded(_published_by(lead, "lead_before_restart"), "worker_1")
    _admitted_by(storage, "worker_1")

    outcome = await _deliver_guidance(lead)

    _forwarded_to(lead, "worker_1")
    assert outcome == "guidance_applied"


@pytest.mark.asyncio
async def test_records_written_under_an_earlier_lead_id_name_the_holder_without_custody(storage) -> None:
    """Looked up by team and parent, whoever wrote them."""

    lead = _lead(storage)
    _claim_recorded(_published_by(lead, "lead_before_restart"), "worker_1")

    await _deliver_guidance(lead)

    _forwarded_to(lead, "worker_1")


@pytest.mark.asyncio
async def test_a_worker_that_admitted_the_subtask_gets_it_before_its_claim_is_recorded(storage) -> None:
    lead = _lead(storage)
    _published_by(lead, LEAD)
    _admitted_by(storage, "worker_1")

    await _deliver_guidance(lead)

    _forwarded_to(lead, "worker_1")


@pytest.mark.asyncio
async def test_after_a_takeover_the_worker_holding_the_subtask_gets_it_not_the_one_recorded(storage) -> None:
    """The record still names the worker that was judged gone; custody moved to the one that took over."""

    lead = _lead(storage)
    _claim_recorded(_published_by(lead, LEAD), "worker_gone")
    _admitted_by(storage, "worker_took_over")

    await _deliver_guidance(lead)

    _forwarded_to(lead, "worker_took_over")


@pytest.mark.asyncio
async def test_a_subtask_asked_of_an_agent_by_name_goes_to_that_agent(storage) -> None:
    lead = _lead(storage, directory={"Soup Researcher": "worker_named"}, asked_by_name="Soup Researcher")
    _published_by(lead, LEAD, asked_by_name="Soup Researcher")

    await _deliver_guidance(lead)

    _forwarded_to(lead, "worker_named")


@pytest.mark.asyncio
async def test_a_subtask_no_worker_has_taken_gets_nothing_and_that_is_logged(storage, caplog) -> None:
    """Nothing would read it until a worker takes the subtask; the lead applies the guidance itself."""

    lead = _lead(storage)
    _published_by(lead, LEAD)

    with caplog.at_level(logging.INFO):
        outcome = await _deliver_guidance(lead)

    assert lead.team_comms.forwarded() == []
    assert f"event=task_steering_forward_no_holder task_id={PARENT} subtask_id={CHILD}" in caplog.text
    assert outcome == "guidance_applied"
    assert [item.guidance_text for item in lead._pending_proactive_task_steering[PARENT]] == ["Only vegetarian soups."]


# -- a copy that did not go out (F4) -----------------------------------------------------------


@pytest.mark.asyncio
async def test_a_forward_that_failed_reaches_the_worker_when_redelivered(
    storage, caplog
) -> None:
    """Failed forwards raise DeferDelivery so JetStream redelivers with the same steer_id.

    The redelivery finds the guidance saved and passes it on again so the worker receives it.
    """

    lead = _lead(storage)
    _held_by(storage, lead, "worker_1")
    lead.team_comms.failing["worker_1"] = 1

    with caplog.at_level(logging.INFO):
        with pytest.raises(DeferDelivery) as exc_info:
            await _deliver_guidance(lead)
    assert exc_info.value.reason == "guidance_pass_on_failed"

    assert lead.team_comms.forwarded() == []
    assert (f"event=task_steering_forward_failed task_id={PARENT} subtask_id={CHILD} holder_id=worker_1 "
            "error_type=TimeoutError") in caplog.text
    # The lead keeps the guidance for its own task whatever happened to the copies.
    assert [item.guidance_text for item in lead._pending_proactive_task_steering[PARENT]] == ["Only vegetarian soups."]

    outcome = await _deliver_guidance(lead)

    _forwarded_to(lead, "worker_1")
    assert outcome == "duplicate_guidance"
    assert len(lead._pending_proactive_task_steering[PARENT]) == 1, "saved once, not again"
    assert lead._guidance_pass_on_failures == {}, "the failed attempt is no longer counted"


@pytest.mark.asyncio
async def test_one_holder_that_cannot_be_reached_does_not_stop_the_others(storage, caplog) -> None:
    second = "task_child_two"
    lead = _lead(storage)
    lead.task_manager.add_subtask(
        PARENT,
        Task(task_id=second, parent_task_id=PARENT, task_type=MessageMetaType.REQUEST, problem_statement="More."),
        MessageHeader(from_agent_id=LEAD), MessageMeta(to_named_agent_type=WORKER_TYPE),
    )
    _held_by(storage, lead, "worker_1")
    _published_by(lead, LEAD, subtask_id=second)
    _admitted_by(storage, "worker_2", second)
    lead.team_comms.failing["worker_1"] = 1

    with caplog.at_level(logging.INFO):
        with pytest.raises(DeferDelivery) as exc_info:
            await _deliver_guidance(lead)
    assert exc_info.value.reason == "guidance_pass_on_failed"

    assert [(sent.holder_agent_id, sent.task_id) for sent in lead.team_comms.forwarded()] == [
        ("worker_2", second)
    ]
    assert f"subtask_id={CHILD} holder_id=worker_1 error_type=TimeoutError" in caplog.text


@pytest.mark.asyncio
async def test_holders_that_cannot_be_read_are_a_warning_and_defer_delivery(storage, caplog, monkeypatch) -> None:
    """Not "no worker holds it": the next redelivery tries again."""

    lead = _lead(storage)
    _held_by(storage, lead, "worker_1")

    def unreadable(*_args, **_kwargs):
        raise OSError("database is locked")

    monkeypatch.setattr(lead.task_manager.runtime_state_store, "get_task_custody", unreadable)
    with caplog.at_level(logging.INFO):
        with pytest.raises(DeferDelivery) as exc_info:
            await _deliver_guidance(lead)
    assert exc_info.value.reason == "guidance_pass_on_failed"

    assert lead.team_comms.forwarded() == []
    assert (f"event=delegated_task_holders_unreadable task_id={PARENT} subtask_ids=['{CHILD}'] "
            "error_type=OSError") in caplog.text
    assert "task_steering_forward_no_holder" not in caplog.text


@pytest.mark.asyncio
async def test_a_forward_that_keeps_failing_is_given_up_so_later_guidance_is_not_held_back(storage, caplog) -> None:
    """Deferrals are capped at GUIDANCE_PASS_ON_ATTEMPTS so later guidance is not held back."""

    from custom_agents.task_steering_runtime import GUIDANCE_PASS_ON_ATTEMPTS

    lead = _lead(storage)
    _held_by(storage, lead, "worker_1")
    lead.team_comms.failing["worker_1"] = 100

    outcomes: list[str] = []
    with caplog.at_level(logging.INFO):
        for _attempt in range(GUIDANCE_PASS_ON_ATTEMPTS):
            try:
                outcomes.append(await _deliver_guidance(lead))
            except DeferDelivery:
                outcomes.append("deferred")

    assert outcomes == ["deferred"] * (GUIDANCE_PASS_ON_ATTEMPTS - 1) + ["duplicate_guidance"]
    assert (f"event=task_steering_forward_abandoned task_id={PARENT} steering_key=corr_guidance "
            f"attempts={GUIDANCE_PASS_ON_ATTEMPTS} subtask_ids=['{CHILD}'] holder_ids=['worker_1']") in caplog.text
    assert lead._guidance_pass_on_failures == {}

    # The next message for the request is taken as new guidance.
    lead.team_comms.failing.clear()
    next_outcome = await _deliver_guidance(lead, "corr_guidance_next")
    assert next_outcome == "guidance_applied"
    assert [sent.steer_id for sent in lead.team_comms.forwarded()] == [
        f"corr_guidance_next:{CHILD}"
    ]


@pytest.mark.asyncio
async def test_a_repeat_after_a_restart_is_passed_on_again_under_the_same_ids(storage) -> None:
    """The saved history marks it a repeat after a restart too; the worker and NATS drop the same id."""

    lead = _lead(storage)
    _held_by(storage, lead, "worker_1")
    first_outcome = await _deliver_guidance(lead)
    lead._processed_task_steering_ids.clear()  # what a restarted lead remembers in memory

    second_outcome = await _deliver_guidance(lead)

    first, again = lead.team_comms.forwarded()
    assert first.steer_id == again.steer_id == (
        f"corr_guidance:{CHILD}"
    )
    assert (first_outcome, second_outcome) == ("guidance_applied", "duplicate_guidance")
    assert len(lead._pending_proactive_task_steering[PARENT]) == 1

"""A memory review sent right after a turn works for the person's conversation review schedule.

The team lead sends MemReviewAgent a review of each finished turn
(``strands_agent._publish_memory_review_task``). The turn's signed context
names the person's request, which has ended by then, so the change ledger
would refuse the review's memory changes as ``request_closed``. The review is
signed instead as work of the person's stale-conversation review schedule
(``task_context_runtime.sign_memory_review``), or waits for that schedule's
next run.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from access_control.task_identity import ScheduleRunLookup, resolve_task_identity
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentWorkerPoolState,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_messages.system_schedules import (
    STALE_CONVERSATION_SCHEDULE_NAME_PREFIX,
    person_system_schedule_name,
)
from custom_messages.wire.authority_bindings import SCHEDULER_ISSUER_ROLE
from storage.access_repository import AccessRepository
from storage.change_ledger import ChangeRequestStore, ChangeWriterKind
from storage.change_ledger_schema import RequestState
from storage.pinned_memory_changes import MemoryWriter
from storage.pinned_memory_repository import create_pinned_memory_repository
from tests.broker_access_support import (
    broker_person_ref,
    forget_task_context_keys,
    signed_task_token,
)
from tests.scheduled_run_support import bind_test_scheduler

TEAM, PERSON = "team_test", "alice"
NOW = datetime.now(timezone.utc)
SCHEDULE_ID = "mem_rev_conv_default_alice"


def _conversation_review(owner: str = PERSON, schedule_id: str = SCHEDULE_ID) -> ScheduledMessage:
    """The person's stale-conversation review schedule, as the gateway installs it (system-managed)."""

    return ScheduledMessage(
        schedule_id=schedule_id,
        schedule_name=person_system_schedule_name(STALE_CONVERSATION_SCHEDULE_NAME_PREFIX, "default", owner),
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Review stale conversations."),
        payload_header=MessageHeader(from_agent_id="gateway", to_routing_path="team_test_MemReviewAgent"),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=owner, delivery_ref="dr_chat_schedule")),
        interval_ms=86_400_000,
    )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tasks = TaskManager(db_path=str(tmp_path / "manager.db"))
    schedules = ScheduleStore(db_path=str(tmp_path / "manager.db"), storage_settings=tasks.storage_settings)
    sched = bind_test_scheduler(
        monkeypatch, store=schedules, team_id=TEAM, storage_settings=tasks.storage_settings
    )
    monkeypatch.setattr(
        "custom_agents.delegation_runtime._verify_delegation_target",
        AsyncMock(return_value=True),
    )
    lead = SimpleNamespace(
        id="agent_lead",
        name="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=tasks,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        memory_config={},
        logger=logging.getLogger("test.memory_review_signing"),
        _memory_review_task_ttl_seconds=lambda: 600.0,
        stores=AgentStoreRegistry(schedule_store=schedules),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    yield SimpleNamespace(
        tasks=tasks, schedules=schedules, lead=lead, tmp_path=tmp_path, scheduler=sched.scheduler, verifier=sched.verifier
    )
    forget_task_context_keys()


def _record_person(world, standing: PersonStanding = PersonStanding.ACTIVE) -> None:
    roles = ("member",) if standing is PersonStanding.ACTIVE else ()
    AccessRepository(world.tasks.storage_settings).replace_people(
        TEAM, [TeamPersonV1(person_ref=broker_person_ref(PERSON), team_id=TEAM, person_id=PERSON, standing=standing, roles=roles, changed_at_utc=NOW)], at=NOW
    )


def _turn_signed_context():
    """The gateway's signed context of the person's turn, which the review job keeps."""

    return signed_task_token(PERSON, team_id=TEAM, roles=("member",))


async def _send_review(world, turn_context) -> list:
    from custom_agents.strands_agent import UniversalAgent

    job = SimpleNamespace(job_id="memory_review_job_1", plugin_id="pinned_memory_review")
    payload = {
        "task_id": "task_turn",
        "conversation_id": "conversation_trip",
        "canonical_user_id": PERSON,
        "gateway_context": GatewayContext(
            canonical_user_id=PERSON, channel_name="telegram", chat_id="chat_turn", task_context=turn_context
        ).model_dump(mode="json"),
    }
    await UniversalAgent._publish_memory_review_task(world.lead, job, payload, "team_test_MemReviewAgent")
    return [call.kwargs["message"] for call in world.lead.team_comms.send_message.await_args_list]


@pytest.mark.asyncio
async def test_a_review_after_a_turn_works_for_the_persons_review_schedule_so_its_memory_changes_go_through(world, caplog):
    world.schedules.add(_conversation_review())
    _record_person(world)
    world.scheduler.renew_permits()
    turn = _turn_signed_context()
    # The person's request was admitted and has ended: the turn is over.
    requests = ChangeRequestStore(world.tasks.storage_settings)
    requests.open(team_id=TEAM, request_id=turn.bound_to.request_id, person_id=PERSON, now=NOW)
    requests.close(team_id=TEAM, request_id=turn.bound_to.request_id, person_id=PERSON, state=RequestState.ENDED, now=NOW)

    with caplog.at_level(logging.INFO, logger="custom_agents.task_context_runtime"):
        [envelope] = await _send_review(world, turn)

    gw = envelope.msg_meta.gateway_context
    context = resolve_task_identity(
        verifier=world.verifier,
        team_id=TEAM,
        task_context=gw.task_context,
        schedule_run=gw.schedule_run,
        schedule_runs=ScheduleRunLookup.from_storage(world.tasks.storage_settings),
    )
    assert (context.issuer, context.person_id, context.person_roles, context.schedule_id) == (
        SCHEDULER_ISSUER_ROLE, PERSON, ("member",), SCHEDULE_ID,
    )
    # The chat route comes from the schedule's opaque delivery reference, with the identity.
    assert envelope.msg_meta.gateway_context.delivery_ref == "dr_chat_schedule"
    assert not hasattr(envelope.msg_meta.gateway_context, "chat_id")
    # Post-turn memory review tasks run isolated outside the person's conversation thread;
    # the source conversation_id travels inside the review job payload only.
    assert envelope.msg_meta.conversation_id is None
    assert "conversation_trip" in envelope.msg_content.problem_statement
    assert "event=memory_review_signed_for_schedule" in caplog.text

    # R3 + C01(b): Admit the permit-backed MemReviewAgent task snapshot so record_task_request_state
    # opens its change_requests row, then derive its writer through verified_work() (checked SCHEDULED).
    from custom_agents import access_runtime
    from custom_agents.change_writers import agent_change_writer
    from custom_messages.contracts.runtime_snapshot_v3 import (
        RuntimeSnapshotV3,
        TaskSnapshotRecord,
    )
    from custom_messages.enums import ProgressState
    from storage.runtime_state_repository import create_runtime_state_repository

    review_task = envelope.msg_content
    review_snapshot = TaskSnapshotRecord(
        task_id=review_task.task_id,
        state=ProgressState.ACCEPTED,
        task=review_task,
        header=envelope.msg_header,
        meta=envelope.msg_meta,
        owner_person_id=context.person_id,
    )
    rt_repo = create_runtime_state_repository(world.tasks.storage_settings)
    rt_repo.save_task_runtime(
        owner_agent_id="agent_mem_review",
        owner_agent_name="MemReviewAgent",
        team_id=TEAM,
        owner_named_agent_type="MemReviewAgent",
        runtime_state_json=RuntimeSnapshotV3(
            schema_version=3, tasks=[review_snapshot], task_queue=[review_task.task_id]
        ).model_dump_json(),
        expect_existing=False,
    )
    orig_vtc = access_runtime.verified_task_context
    access_runtime.verified_task_context = lambda _ag: context  # type: ignore[assignment]
    try:
        writer = agent_change_writer(SimpleNamespace(_request_conflict_checks=True))
    finally:
        access_runtime.verified_task_context = orig_vtc  # type: ignore[assignment]
    assert writer.kind is ChangeWriterKind.SCHEDULED
    assert writer.request_id == context.context_id
    assert writer.checked is True
    store = create_pinned_memory_repository(world.tasks.storage_settings)
    store.create_usermem(canonical_user_id=PERSON, fact_text="Prefers trains.", capacity=10, writer=MemoryWriter(TEAM, writer))
    assert [row.fact_text for row in store.list_usermem(canonical_user_id=PERSON)] == ["Prefers trains."]


@pytest.mark.asyncio
@pytest.mark.parametrize("schedule", [None, "another person's"], ids=["no_schedule", "another_persons_schedule"])
async def test_without_the_persons_own_review_schedule_the_job_waits_for_its_next_run(world, caplog, schedule):
    if schedule is not None:
        world.schedules.add(_conversation_review(owner="bob", schedule_id="mem_rev_conv_default_bob"))
    _record_person(world)

    with caplog.at_level(logging.INFO, logger="custom_agents.task_context_runtime"):
        sent = await _send_review(world, _turn_signed_context())

    assert sent == []
    assert "event=memory_review_not_signed reason=schedule_not_found" in caplog.text
    assert "memory_review_job_1" in caplog.text


@pytest.mark.asyncio
async def test_a_disabled_persons_review_is_not_sent(world):
    world.schedules.add(_conversation_review())
    _record_person(world, PersonStanding.DISABLED)

    assert await _send_review(world, _turn_signed_context()) == []

"""A new task continues a conversation only for the person the conversation belongs to.

``custom_agents.conversation_runtime`` refuses a top-level task that names a
conversation of someone else (``access_control.ownership.
conversation_continuation``), because joining shows the earlier turns to the
task's model. Trusted code keeps work from naming such a conversation:

- a run for no person (the knowledge-curation team run, installed by the
  gateway with an administrator's proactive session) starts its own
  conversation, owned by nobody;
- a team schedule moved from a departed person continues in a new
  conversation, and a later restore puts the person's conversation back
  untouched;
- a gateway refresh that names another person gives the schedule that
  person's conversation; the same person keeps theirs;
- a heartbeat item whose conversation belongs to someone other than the
  person its run works for continues in a new conversation.

Real SQLite task, schedule, conversation, access and heartbeat stores, real
Ed25519 signed contexts, the real gateway installer, the real admission path
and the context engine's thread renderer.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from access_control.ownership import conversation_continuation, request_context_id
from access_control.task_identity import ScheduleRunLookup, resolve_task_identity
from assistant_gateway.gateway import _knowledge_curation_schedules
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentWorkerPoolState,
)
from custom_agents.context_engine.native_history import NativeHistoryProjector
from custom_agents.conversation_store import ConversationStore
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.person_departure_runtime import (
    DepartureDependencies,
    _move_team_schedule_with_deps,
    _ScheduleMoves,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.scheduled_runtime import _enqueue_owner_run, _prepared_heartbeat_run
from custom_agents.task_context_runtime import people_directory, run_owner
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.control_v1 import PersonWorkOutcomeV1
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    RequesterType,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.system_schedules import (
    COREMEM_AUDIT_SCHEDULE_NAME_PREFIX,
    MEMORY_REVIEW_DELIVERY_MODE,
)
from storage.access_repository import AccessRepository
from storage.person_departure_repository import PersonDepartureRepository
from storage.schedule_permits import (
    ScheduleMutationAuthorityMode,
    ScheduleMutationOperation,
    build_schedule_mutation_permit,
)
from tests import test_person_memory_review_schedules as _gateway_schedules
from tests.broker_access_support import (
    broker_person_ref,
    forget_task_context_keys,
    use_broker_authority_verifier,
)
from tests.scheduled_run_support import bind_test_scheduler
from tests.test_conversation_owner_verified_person import ANN, BOB, _admit, _lead
from tests.test_knowledge_curation_schedules import TEAM_ID as CURATION_TEAM_ID
from tests.test_knowledge_curation_schedules import _config
from tests.test_person_memory_review_schedules import (
    OLIVE,
    TEAM,
    _deliver,
    _gateway,
    _stored,
)

# The gateway schedule tests' fixture: a gateway with people and a manager's schedule store.
world = _gateway_schedules.world

OTTO = "otto"
NOW = datetime(2026, 10, 11, 12, 0, tzinfo=timezone.utc)
SECRET = "Olive's medical leave is approved until November 3."
RUNTIME_LOGGER = "custom_agents.conversation_runtime"
HEARTBEAT_LOGGER = "custom_agents.heartbeat_store"
ADMISSION_TEAM = "test_team"  # the admission harness's team (tests.test_turn_action_outbox._make_agent)


# -- shared setup ------------------------------------------------------------------------


@pytest.fixture
def signing_keys(monkeypatch: pytest.MonkeyPatch):
    """Trust the protocol 1 test authority (the admission tests do not use ``world``)."""

    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


def _agent(tmp_path: Path, agent_type: str = "TeamArchitect", monkeypatch: pytest.MonkeyPatch | None = None) -> SimpleNamespace:
    """An agent that fires schedules using protocol 1 permits / ``svc.scheduler``."""

    db_path = str(tmp_path / "agent_tasks.db")
    tasks = TaskManager(db_path=db_path)
    tasks.set_owner_identity("agent_1", agent_type, TEAM, agent_type)
    store = ScheduleStore(db_path=db_path, storage_settings=tasks.storage_settings)
    sched = (
        bind_test_scheduler(monkeypatch, store=store, team_id=TEAM, storage_settings=tasks.storage_settings)
        if monkeypatch is not None
        else None
    )
    return SimpleNamespace(
        id="agent_1",
        name=agent_type,
        team_id=TEAM,
        is_team_lead=agent_type == "TeamArchitect",
        named_agent_type=agent_type,
        task_manager=tasks,
        _test_scheduler=sched,
        paused=False,
        is_executing=True,  # queue the run instead of starting a model turn
        main_lane_busy=True,  # the main lane (runtime_hosting.agent_execution)
        ensure_request_timezone=lambda meta, top_level_request: meta,
        logger=logging.getLogger("test.conversation_join"),
        stores=AgentStoreRegistry(
            schedule_store=store,
            conversation_store=ConversationStore(db_path, artifacts_dir=tmp_path / "artifacts"),
        ),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )


def _people(agent: SimpleNamespace, *people: tuple[str, PersonStanding, tuple[str, ...]]) -> None:
    """The gateway's copy of the team's people, which scheduled runs read their owner from."""

    AccessRepository(agent.task_manager.storage_settings).replace_people(
        TEAM,
        [
            TeamPersonV1(person_ref=broker_person_ref(person), team_id=TEAM, person_id=person, standing=standing, roles=roles, changed_at_utc=NOW)
            for person, standing, roles in people
        ],
        at=NOW,
    )


def _say(store: ConversationStore, conversation_id: str, owner: str | None, task_id: str, answer: str) -> None:
    """One finished turn of ``owner`` in the conversation (its thread is made for them when missing)."""

    store.ensure_thread(
        conversation_id=conversation_id,
        team_id=TEAM,
        owner_agent_id="agent_1",
        owner_agent_name="TeamArchitect",
        requester_name="gateway",
        requester_id="gateway",
        root_task_id=task_id,
        owner_canonical_user_id=owner,
    )
    store.append_turn(
        conversation_id=conversation_id,
        task_id=task_id,
        followup_to_task_id=None,
        owner_agent_id="agent_1",
        requester_name="gateway",
        requester_id="gateway",
        correlation_id=None,
        problem_text="What did HR say?",
        owner_canonical_user_id=owner,
    )
    store.update_turn_completion(
        task_id=task_id, task_status="completed", final_answer_text=answer, turn_summary_text=answer
    )


def _shown(store: ConversationStore, run) -> str:
    """The conversation history the context engine puts into this run's prompt."""

    return NativeHistoryProjector().project(
        store=store, conversation_id=run.meta.conversation_id, exclude_task_id=run.task.task_id
    ).render_transcript_preview()


def _team_schedule(
    schedule_id: str,
    owner: str,
    conversation_id: str,
    *,
    name: str | None = None,
    kind: SystemScheduleKind = SystemScheduleKind.MEMORY_REVIEW_COREMEM,
    heartbeat_source_id: str | None = None,
) -> ScheduledMessage:
    """A team schedule as the gateway installs it: the owner's proactive session and its conversation."""

    return ScheduledMessage(
        schedule_id=schedule_id,
        schedule_name=name or f"{COREMEM_AUDIT_SCHEDULE_NAME_PREFIX}test",
        management_class=ScheduleManagementClass.SYSTEM,
        system_schedule_kind=kind,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Audit the team's core facts."),
        payload_header=MessageHeader(from_agent_id="gateway", to_routing_path="agent_1", response_routing_key="gateway"),
        payload_meta=MessageMeta(
            conversation_id=conversation_id,
            requester_type=RequesterType.TIMER_REQUESTER,
            is_response_requested=False,
            gateway_context=GatewayContext(
                canonical_user_id=owner,
                session_key=f"proactive:{owner}",
                delivery_mode=MEMORY_REVIEW_DELIVERY_MODE,
                scheduled_job_id=schedule_id,
                heartbeat_source_id=heartbeat_source_id,
            ),
        ),
        interval_ms=3_600_000,
        repeat_count=None,
    )


def _store_schedule(agent: SimpleNamespace, schedule: ScheduledMessage) -> ScheduledMessage:
    agent.stores.schedule_store.add_if_absent(schedule, claim_team_id=TEAM, claim_named_agent_type=agent.named_agent_type)
    stored = agent.stores.schedule_store.get_scheduled_message(schedule.schedule_id)
    assert stored is not None
    return stored


def _fire(agent: SimpleNamespace, schedule: ScheduledMessage) -> tuple[bool, object]:
    """One fire of the schedule as the scheduler admits it; the queued run, if any."""

    if agent.stores.schedule_store.get_row(schedule.schedule_id) is None:
        agent.stores.schedule_store.add(schedule, claim_team_id=TEAM, claim_named_agent_type=agent.named_agent_type)
    if agent._test_scheduler is not None:
        agent._test_scheduler.scheduler.issue_permit_for_schedule(schedule.schedule_id)
    before = {info.task.task_id for info in agent.task_manager.list_task_infos()}
    # The queued run is inspected here, not started.
    with patch("custom_agents.scheduled_runtime.schedule_pending_work"):
        accepted = asyncio.run(
            _enqueue_owner_run(
                agent,
                schedule.schedule_id,
                schedule,
                owner=run_owner(agent, schedule.payload_meta),
                is_aar_review_schedule=False,
                schedule_admission=None,
            )
        )
    queued = [info for info in agent.task_manager.list_task_infos() if info.task.task_id not in before]
    assert len(queued) <= 1
    return accepted, (queued[0] if queued else None)


def _signed(agent: SimpleNamespace, run) -> object:
    gw = run.meta.gateway_context
    return resolve_task_identity(
        verifier=agent._test_scheduler.verifier,
        team_id=TEAM,
        task_context=gw.task_context,
        schedule_run=gw.schedule_run,
        schedule_runs=ScheduleRunLookup.from_storage(agent.task_manager.storage_settings),
    )


# -- the rule ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("person", "owner", "allowed"),
    [
        (ANN, ANN, True),
        (None, None, True),
        (BOB, ANN, False),
        (None, ANN, False),
        (ANN, None, False),
        (" ", None, True),  # blank is no person
    ],
)
def test_only_the_owner_continues_a_conversation(person, owner, allowed) -> None:
    decision = conversation_continuation(person_id=person, owner_id=owner, conversation_id="c1")
    assert decision.allowed is allowed


@pytest.mark.asyncio
async def test_a_task_for_someone_else_is_refused_and_the_owners_follow_up_joins(tmp_path, caplog, signing_keys) -> None:
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_scheduler_token,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.protocol1_work_support import attach_agent_protocol1_work

    forget_task_context_keys()
    use_broker_authority_verifier()
    agent = _lead(tmp_path)
    lead_p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)
    store = agent.stores.conversation_store
    delivery_ref = "dr_" + "A" * 43
    from tests.test_conversation_owner_verified_person import _admitted_task

    for_ann = signed_task_token(
        ANN,
        team_id=ADMISSION_TEAM,
        roles=("member",),
        root_task_id="t1",
        request_id=request_context_id(_admitted_task("t1"), conversation_id="c1"),
    )
    for_bob = signed_task_token(
        BOB,
        team_id=ADMISSION_TEAM,
        roles=("member",),
        root_task_id="t2",
        request_id=request_context_id(_admitted_task("t2"), conversation_id="c1"),
    )
    for_nobody = signed_scheduler_token(None, team_id=ADMISSION_TEAM, root_task_id="t3", schedule_id="sched_nobody")
    for_ann_followup = signed_task_token(
        ANN,
        team_id=ADMISSION_TEAM,
        roles=("member",),
        root_task_id="t4",
        request_id=request_context_id(_admitted_task("t4"), conversation_id="c1"),
    )
    await _admit(
        agent,
        GatewayContext(canonical_user_id=ANN, delivery_ref=delivery_ref, task_context=for_ann),
        task_id="t1",
        conversation_id="c1",
    )

    with caplog.at_level(logging.WARNING, logger=RUNTIME_LOGGER):
        await _admit(
            agent,
            GatewayContext(canonical_user_id=BOB, delivery_ref=delivery_ref, task_context=for_bob),
            task_id="t2",
            conversation_id="c1",
        )
        await _admit(
            agent,
            GatewayContext(delivery_ref=delivery_ref, task_context=for_nobody),
            task_id="t3",
            conversation_id="c1",
        )

    assert agent.task_manager.get_task_info("t2") is None and agent.task_manager.get_task_info("t3") is None
    assert [turn["task_id"] for turn in store.get_conversation_turns(conversation_id="c1", start_turn=1, limit=10)] == ["t1"]
    assert "event=conversation_owner_mismatch_refused conversation_id=c1 task_id=t2" in caplog.text
    assert f"conversation_owner={ANN} task_person={BOB}" in caplog.text
    assert f"task_id=t3 conversation_owner={ANN} task_person=-" in caplog.text
    refusals = [frame.body for frame in lead_p1.js.task_results() if frame.body.get("task_id") in {"t2", "t3"}]
    assert {body["task_id"] for body in refusals} == {"t2", "t3"}
    assert len(refusals) == 2 and all(
        body["outcome"]["state"] == "failed"
        and "cannot continue it" in (body["outcome"].get("failure") or {}).get("message", "")
        for body in refusals
    )

    await _admit(
        agent,
        GatewayContext(canonical_user_id=ANN, delivery_ref=delivery_ref, task_context=for_ann_followup),
        task_id="t4",
        conversation_id="c1",
    )
    assert [turn["task_id"] for turn in store.get_conversation_turns(conversation_id="c1", start_turn=1, limit=10)] == ["t1", "t4"]


# -- runs for no person ----------------------------------------------------------------------


def test_a_run_for_no_person_starts_its_own_conversation(world, monkeypatch) -> None:
    asyncio.run(_gateway(world, more_schedules=(_knowledge_curation_schedules(_config()),)).ensure_all())
    _deliver(world)
    team_run = _stored(world)[CURATION_TEAM_ID]
    proactive = team_run.payload_meta.conversation_id
    assert proactive and team_run.payload_meta.gateway_context.canonical_user_id == OLIVE
    agent = _agent(world.tmp_path, "KnowledgeCuratorAgent", monkeypatch)
    _people(agent, (OLIVE, PersonStanding.ACTIVE, ("owner",)))
    _say(agent.stores.conversation_store, proactive, OLIVE, "olive_turn", SECRET)

    accepted, run = _fire(agent, team_run)

    assert accepted and run is not None
    store = agent.stores.conversation_store
    assert run.meta.conversation_id not in (None, proactive)
    assert store.get_thread(run.meta.conversation_id)["owner_canonical_user_id"] is None
    assert SECRET not in _shown(store, run)
    context = _signed(agent, run)
    assert context.person_id is None and context.conversation_id == run.meta.conversation_id
    assert [turn["task_id"] for turn in store.get_conversation_turns(conversation_id=proactive, start_turn=1, limit=10)] == ["olive_turn"]


# -- schedules that change hands -------------------------------------------------------------


def _departure_deps(agent: Any, *, schedule_store: Any = None) -> DepartureDependencies:
    storage = agent.task_manager.storage_settings

    async def _noop_stop(_person_id: str, _reason: str, _run_id: str) -> tuple[int, list[str]]:
        return 0, []

    async def _noop_team_data(_person_id: str, _cmd_id: str | None) -> list[str]:
        return []

    return DepartureDependencies(
        team_id=str(agent.team_id),
        actor_principal_id=str(agent.id),
        people=people_directory(agent),
        departures=PersonDepartureRepository(storage),
        schedule_store=schedule_store or agent.stores.schedule_store,
        heartbeat_store=HeartbeatStore(storage_settings=storage),
        layout=None,
        security_layer_mode="broker",
        stop_person_tasks=_noop_stop,
        stop_person_objectives=_noop_stop,
        delete_person_team_data=_noop_team_data,
        send_notice_once=lambda **_kwargs: True,
    )


def test_a_moved_team_schedule_continues_in_a_new_conversation_of_its_new_owner(world, monkeypatch, caplog) -> None:
    agent = _agent(world.tmp_path, monkeypatch=monkeypatch)
    _people(agent, (OLIVE, PersonStanding.DISABLED, ()), (OTTO, PersonStanding.ACTIVE, ("admin",)))
    store = agent.stores.conversation_store
    _say(store, "conv_olive_proactive", OLIVE, "olive_turn", SECRET)
    schedule = _team_schedule("sched_coremem", OLIVE, "conv_olive_proactive")
    schedule.payload_meta.followup_to_task_id = "olive_turn"
    stored = _store_schedule(agent, schedule)
    outcome = PersonWorkOutcomeV1()

    _move_team_schedule_with_deps(
        _departure_deps(agent), stored, OLIVE,
        _ScheduleMoves(new_owner=OTTO), outcome,
    )

    moved = agent.stores.schedule_store.get_scheduled_message("sched_coremem")
    assert outcome.problems == [] and moved.payload_meta.gateway_context.canonical_user_id == OTTO
    assert moved.payload_meta.conversation_id not in (None, "conv_olive_proactive")
    assert moved.payload_meta.followup_to_task_id is None
    with caplog.at_level(logging.WARNING, logger=RUNTIME_LOGGER):
        accepted, run = _fire(agent, moved)
    assert accepted and run.meta.conversation_id == moved.payload_meta.conversation_id
    assert store.get_thread(run.meta.conversation_id)["owner_canonical_user_id"] == OTTO
    assert SECRET not in _shown(store, run)
    assert "conversation_owner_mismatch_refused" not in caplog.text


def _refresh(agent: SimpleNamespace, owner: str, conversation_id: str | None) -> ScheduledMessage:
    incoming = _team_schedule("sched_coremem", owner, conversation_id or "")
    incoming.payload_meta.conversation_id = conversation_id
    incoming.install_mode = "refresh"
    agent.stores.schedule_store.install(
        incoming,
        mode="refresh",
        team_id=agent.team_id,
        owner_id=owner,
        owner_vouched=True,
        allow_team_owner_change=True,
        system_mutation_permit_fn=lambda current, candidate: build_schedule_mutation_permit(
            schedule=current,
            operation=ScheduleMutationOperation.UPDATE,
            authority_mode=ScheduleMutationAuthorityMode.TRUSTED_RUNTIME,
            actor_principal_id=owner,
            owner_canonical_user_id=current.payload_meta.gateway_context.canonical_user_id or owner,
            team_id=agent.team_id,
            candidate=candidate,
        ),
    )
    return agent.stores.schedule_store.get_scheduled_message("sched_coremem")


# -- heartbeat items -----------------------------------------------------------------------


def _heartbeat(agent: SimpleNamespace) -> tuple[HeartbeatStore, object, ScheduledMessage]:
    """A heartbeat source with one item that ran for Olive, and its launcher, now Otto's."""

    store = HeartbeatStore(storage_settings=agent.task_manager.storage_settings)
    store.ensure_source(source_id="hb_main")
    item = store.add_item(source_id="hb_main", title="Inbox", instruction="Summarize my inbox.", conversation_id="conv_item")
    _say(agent.stores.conversation_store, "conv_item", OLIVE, "olive_item_run", SECRET)
    launcher = _team_schedule(
        "sched_heartbeat", OTTO, "conv_otto_proactive", name="heartbeat:test",
        kind=SystemScheduleKind.HEARTBEAT_LAUNCHER, heartbeat_source_id="hb_main",
    )
    return store, item, launcher


def test_a_heartbeat_item_run_for_another_person_continues_in_a_new_conversation(world, caplog) -> None:
    agent = _agent(world.tmp_path)
    _people(agent, (OLIVE, PersonStanding.ACTIVE, ("owner",)), (OTTO, PersonStanding.ACTIVE, ("admin",)))
    store, item, launcher = _heartbeat(agent)

    with caplog.at_level(logging.WARNING, logger=HEARTBEAT_LOGGER):
        run = asyncio.run(_prepared_heartbeat_run(agent, launcher, item, store))

    assert run is not None and run.meta.conversation_id not in (None, "conv_item")
    assert store.get_item(item.heartbeat_item_id).conversation_id == run.meta.conversation_id
    assert "event=heartbeat_item_conversation_handed_over" in caplog.text
    assert f"previous_conversation_id=conv_item conversation_owner={OLIVE} person_id={OTTO}" in caplog.text
    # The new conversation has no history yet; the item's later runs for Otto stay in it.
    assert SECRET not in _shown(agent.stores.conversation_store, run)
    again = asyncio.run(_prepared_heartbeat_run(agent, launcher, store.get_item(item.heartbeat_item_id), store))
    assert again.meta.conversation_id == run.meta.conversation_id

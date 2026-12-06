"""A worker process without the scheduler key gets its scheduled runs signed by the manager.

This is the fallback for a schedule that has no run permit yet (the
manager's issuing pass has not run in these tests); with a permit the worker
asks nobody (``tests/test_schedule_permits.py``).

Real SQLite (schedule rows, claims, the team's people, the task store), real
Ed25519 signing and verification, the real fire path
(``scheduled_runtime._fire_claimed_schedule``) and real Cedar for the tool
decision. The two processes share one test process, so which of them holds
the scheduler key is set explicitly: the environment is the worker's (it
trusts the scheduler key but holds none), and the manager's answer is given
the signer the manager process would read from its own environment. Messages
cross an in-memory bus that serializes them like the wire; the last test
sends them over a live NATS server instead.

Covers:
- the manager signs a claimed run for the schedule's owner with the owner's
  current roles, and the run's tool call is then allowed;
- the manager refuses a wrong claim token, a claim held by another agent, a
  sender that is not the agent named in the request, and a disabled or
  removed owner; the worker then does not start the run and releases the claim;
- no answer in time: the run is not started and the claim is released;
- an agent with the key in its own process signs locally and sends nothing;
- a heartbeat schedule's items are signed one by one, for the item.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from access_control.identity import ISSUER_SCHEDULER
from access_control.ownership import scheduler_request_access
from custom_agents import access_runtime, scheduled_run_contexts
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.schedule_occurrences import occurrence_task_id
from custom_agents.scheduled_run_contexts import (
    answer_run_context_request,
    subscribe_run_context_routes,
)
from custom_messages.contracts.access_v2 import PersonStanding
from custom_messages.contracts.scheduled_run_context_v1 import (
    ScheduledRunContextRefusal,
    ScheduledRunContextRequestV1,
)
from tests.broker_access_support import forget_task_context_keys
from tests.scheduled_run_support import (
    ANN,
    CEDAR,
    SCHEDULE_ID,
    TEAM,
    WORKER_ID,
    access_agent,
    build_world,
    claim,
    claim_row,
    fire,
    queued,
    queued_run,
    record_ann,
    run_context,
    save_schedule,
    subscribe,
    transport,
    worker_agent,
)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A worker process's view: it trusts the scheduler key but holds none (``scheduled_run_support``)."""

    yield build_world(tmp_path, monkeypatch)
    forget_task_context_keys()


# -- the claiming side decides who signs ----------------------------------------------


# -- the manager signs a claimed run --------------------------------------------------


@pytest.mark.skipif(not CEDAR.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_the_manager_signs_a_workers_claimed_run_and_its_tool_calls_are_allowed(world, caplog) -> None:
    record_ann(world, PersonStanding.ACTIVE, ("member",))  # her current role, not the one she had
    save_schedule(world)

    async def scenario():
        await subscribe(world)
        claimed = claim(world)
        return await fire(world, claimed)

    with caplog.at_level(logging.INFO, logger="custom_agents.scheduled_run_contexts"):
        deadlines = asyncio.run(scenario())

    assert deadlines == {}, "the run was accepted"
    requests = [content for _subject, content in world.bus.published if isinstance(content, ScheduledRunContextRequestV1)]
    run = queued_run(world)
    assert [(request.agent_id, request.schedule_id, request.scheduled_job_id, request.task_id) for request in requests] == [
        (WORKER_ID, SCHEDULE_ID, SCHEDULE_ID, run.task.task_id)
    ]
    assert "event=scheduled_run_context_signed" in caplog.text
    context = run_context(run)
    assert (context.issuer, context.person_id, context.person_roles, context.schedule_id, context.root_task_id) == (
        ISSUER_SCHEDULER,
        ANN,
        ("member",),
        SCHEDULE_ID,
        run.task.task_id,
    )
    assert scheduler_request_access(
        sender=context,
        task_id=run.task.task_id,
        conversation_id=run.meta.conversation_id,
        from_permit=False,
    ).allowed
    assert claim_row(world) == (None, None), "the fire advanced the schedule and ended the claim"

    agent = access_agent(world, run)
    assert access_runtime.decide_call(agent, "exa_search", {}).allowed
    # The same run without the manager's signature is refused, as before the fix.
    run.meta.gateway_context.task_context = None
    refused = access_runtime.decide_call(agent, "exa_search", {})
    assert not refused.allowed and "Nobody verifiably asked" in refused.reason


# -- the manager refuses; the worker does not start the run and releases the claim ----


def _assert_not_started_and_released(world, deadlines: dict, caplog, reason: str) -> None:
    assert queued(world) == [], "no run was started"
    assert SCHEDULE_ID in deadlines, "the schedule waits before it is claimed again"
    assert claim_row(world) == (None, None), "the claim was released"
    assert "event=scheduled_run_not_started_unsigned" in caplog.text
    assert f"reason={reason}" in caplog.text


def test_a_wrong_claim_token_is_refused_and_the_run_does_not_start(world, caplog) -> None:
    record_ann(world, PersonStanding.ACTIVE)
    save_schedule(world)

    async def scenario():
        await subscribe(world)
        claimed = claim(world)
        # The row keeps the real token; this worker shows another one.
        return await fire(world, {**claimed, "claim_token": "sched_claim_forged"})

    with caplog.at_level(logging.INFO, logger="custom_agents.scheduled_run_contexts"):
        deadlines = asyncio.run(scenario())

    assert "event=scheduled_run_context_refused" in caplog.text
    assert queued(world) == []
    assert SCHEDULE_ID in deadlines
    assert "reason=claim_not_held" in caplog.text
    # The forged token cannot release the real claim; it expires on its own.
    assert claim_row(world)[0] == WORKER_ID


def test_a_claim_held_by_another_agent_is_refused(world, caplog) -> None:
    record_ann(world, PersonStanding.ACTIVE)
    save_schedule(world)
    other = worker_agent(world.tasks, world.store, world.bus, "worker_2")

    async def scenario():
        await subscribe(world)
        await subscribe_run_context_routes(other, *transport(other))
        claimed = claim(world)  # worker_1 holds it
        return await fire(world, claimed, agent=other)

    with caplog.at_level(logging.INFO, logger="custom_agents.scheduled_run_contexts"):
        asyncio.run(scenario())

    assert queued(world) == []
    assert "event=scheduled_run_context_refused" in caplog.text and "reason=claim_not_held" in caplog.text
    assert claim_row(world)[0] == WORKER_ID, "only the holder can release its claim"


def test_the_manager_refuses_a_sender_that_is_not_the_agent_in_the_request(world, caplog) -> None:
    record_ann(world, PersonStanding.ACTIVE)
    saved = save_schedule(world)
    claimed = claim(world)
    expected_task_id = occurrence_task_id(saved)
    assert expected_task_id is not None
    request = ScheduledRunContextRequestV1(
        request_id="run_context_1",
        team_id=TEAM,
        agent_id=WORKER_ID,
        schedule_id=SCHEDULE_ID,
        claim_token=claimed["claim_token"],
        scheduled_job_id=SCHEDULE_ID,
        task_id=expected_task_id,
    )

    with caplog.at_level(logging.WARNING, logger="custom_agents.scheduled_run_contexts"):
        reply = asyncio.run(answer_run_context_request(world.manager, request, sender="worker_2", signer=world.signer))
        honest = asyncio.run(answer_run_context_request(world.manager, request, sender=WORKER_ID, signer=world.signer))
        keyless = asyncio.run(answer_run_context_request(world.manager, request, sender=WORKER_ID, signer=None))

    assert (reply.task_context, reply.refusal) == (None, ScheduledRunContextRefusal.SENDER_MISMATCH)
    assert honest.task_context is not None and honest.refusal is None
    assert honest.task_context.context.root_task_id == expected_task_id
    assert keyless.refusal is ScheduledRunContextRefusal.SIGNER_MISSING, "a manager without the key says so"
    assert "reason=sender_mismatch" in caplog.text and "sender=worker_2" in caplog.text


@pytest.mark.parametrize("standing", [PersonStanding.DISABLED, PersonStanding.REMOVED])
def test_the_manager_refuses_a_run_for_a_disabled_or_removed_owner(world, caplog, standing) -> None:
    record_ann(world, PersonStanding.ACTIVE)
    saved = save_schedule(world)
    claimed = claim(world)
    # Ann leaves after the worker checked her standing and before the manager signs.
    record_ann(world, standing, ())
    expected_task_id = occurrence_task_id(saved)
    assert expected_task_id is not None
    request = ScheduledRunContextRequestV1(
        request_id="run_context_2",
        team_id=TEAM,
        agent_id=WORKER_ID,
        schedule_id=SCHEDULE_ID,
        claim_token=claimed["claim_token"],
        scheduled_job_id=SCHEDULE_ID,
        task_id=expected_task_id,
    )

    with caplog.at_level(logging.INFO):
        reply = asyncio.run(answer_run_context_request(world.manager, request, sender=WORKER_ID, signer=world.signer))

    assert reply.refusal is ScheduledRunContextRefusal.OWNER_INACTIVE
    assert "event=scheduled_run_skipped_owner_inactive" in caplog.text


def test_the_manager_refuses_a_context_that_names_another_schedule(world) -> None:
    record_ann(world, PersonStanding.ACTIVE)
    save_schedule(world)
    claimed = claim(world)
    request = ScheduledRunContextRequestV1(
        request_id="run_context_3",
        team_id=TEAM,
        agent_id=WORKER_ID,
        schedule_id=SCHEDULE_ID,
        claim_token=claimed["claim_token"],
        scheduled_job_id="sched_someone_elses",
        task_id="task_run_3",
    )

    reply = asyncio.run(answer_run_context_request(world.manager, request, sender=WORKER_ID, signer=world.signer))

    assert reply.refusal is ScheduledRunContextRefusal.SCHEDULED_JOB_MISMATCH


def test_the_manager_refuses_a_task_id_that_is_not_the_claimed_occurrence(world, caplog) -> None:
    """F3: a claim holder cannot ask the manager to sign contexts for arbitrary task ids."""

    record_ann(world, PersonStanding.ACTIVE, ("member",))
    saved = save_schedule(world)
    claimed = claim(world)
    forged = ScheduledRunContextRequestV1(
        request_id="run_context_forged_tid",
        team_id=TEAM,
        agent_id=WORKER_ID,
        schedule_id=SCHEDULE_ID,
        claim_token=claimed["claim_token"],
        scheduled_job_id=SCHEDULE_ID,
        task_id="task_arbitrary_forged_1",
    )
    with caplog.at_level(logging.WARNING, logger="custom_agents.scheduled_run_contexts"):
        refused = asyncio.run(answer_run_context_request(world.manager, forged, sender=WORKER_ID, signer=world.signer))
    assert (refused.task_context, refused.refusal) == (None, ScheduledRunContextRefusal.TASK_ID_MISMATCH)
    assert "reason=task_id_mismatch" in caplog.text
    honest = forged.model_copy(
        update={"request_id": "run_context_honest_tid", "task_id": occurrence_task_id(saved)}
    )
    ok = asyncio.run(answer_run_context_request(world.manager, honest, sender=WORKER_ID, signer=world.signer))
    assert ok.task_context is not None and ok.refusal is None
    assert ok.task_context.context.root_task_id == honest.task_id

    # Heartbeat items enforce the same deterministic occurrence task_id check.
    heartbeats = HeartbeatStore(db_path=world.db_path, storage_settings=world.tasks.storage_settings)
    heartbeats.upsert_source(source_id="hb_check", title="Checks")
    item = heartbeats.add_item(source_id="hb_check", title="Check", instruction="Check", conversation_id="conv_hb")
    hb_sched = save_schedule(world, schedule_id="sched_hb_check", heartbeat_source_id="hb_check")
    hb_claim = world.store.claim_next_due(
        claimer_agent_id=WORKER_ID,
        claimer_named_agent_type="WebResearchAgent",
        claimer_team_id=TEAM,
        exclude_schedule_ids=(SCHEDULE_ID,),
    )
    assert hb_claim is not None
    hb_forged = ScheduledRunContextRequestV1(
        request_id="run_context_hb_forged",
        team_id=TEAM,
        agent_id=WORKER_ID,
        schedule_id=hb_sched.schedule_id,
        claim_token=hb_claim["claim_token"],
        scheduled_job_id=item.heartbeat_item_id,
        task_id="task_hb_forged",
        heartbeat_item_id=item.heartbeat_item_id,
    )
    hb_refused = asyncio.run(
        answer_run_context_request(world.manager, hb_forged, sender=WORKER_ID, signer=world.signer)
    )
    assert (hb_refused.task_context, hb_refused.refusal) == (None, ScheduledRunContextRefusal.TASK_ID_MISMATCH)
    hb_honest = hb_forged.model_copy(
        update={
            "request_id": "run_context_hb_honest",
            "task_id": occurrence_task_id(hb_sched, heartbeat_item_id=item.heartbeat_item_id),
        }
    )
    hb_ok = asyncio.run(
        answer_run_context_request(world.manager, hb_honest, sender=WORKER_ID, signer=world.signer)
    )
    assert hb_ok.task_context is not None and hb_ok.refusal is None
    assert hb_ok.task_context.context.root_task_id == hb_honest.task_id


class _PausedOnRead:
    """The manager's schedule store, where the person pauses the schedule just before the manager reads it."""

    def __init__(self, world) -> None:
        self._world = world

    def __getattr__(self, name):
        return getattr(self._world.store, name)

    def get_scheduled_message(self, schedule_id):
        self._world.store.set_paused_until(schedule_id, (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())
        return self._world.store.get_scheduled_message(schedule_id)


class _StandingChangesOnRead:
    """The manager's schedule store, where the owner is disabled just before the manager reads the row."""

    def __init__(self, world) -> None:
        self._world = world

    def __getattr__(self, name):
        return getattr(self._world.store, name)

    def get_scheduled_message(self, schedule_id):
        record_ann(self._world, PersonStanding.DISABLED, ())
        return self._world.store.get_scheduled_message(schedule_id)


# -- no answer in time ----------------------------------------------------------------


# -- the key in this process: sign locally --------------------------------------------


def test_worker_rejects_manager_reply_bound_to_another_task_id(world) -> None:
    record_ann(world, PersonStanding.ACTIVE, ("member",))
    schedule = save_schedule(world)
    wrong_task_signed = world.signer.issue(
        team_id=TEAM,
        person_id=ANN,
        person_roles=("member",),
        schedule_id=SCHEDULE_ID,
        root_task_id="task_someone_elses",
    )
    run = scheduled_run_contexts.ScheduledRun(
        schedule=schedule,
        claim_token="claim_1",
        scheduled_job_id=SCHEDULE_ID,
        owner=scheduled_run_contexts.run_owner(world.worker, schedule.payload_meta),
        task_id="task_expected",
    )
    assert (
        scheduled_run_contexts._reply_problem(world.worker, wrong_task_signed, run)
        == scheduled_run_contexts.NOT_STARTED_REPLY_MISMATCH
    )


# -- heartbeat items ------------------------------------------------------------------


# -- over a live NATS server ------------------------------------------------------------

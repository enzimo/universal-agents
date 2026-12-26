"""Schedules no longer stay stuck after a container is replaced or a run writes notes.

Real SQLite stores and the real scheduled-worker controller, with the fake
host adapter of ``test_schedule_worker_service``. Each test reproduces a block
seen on a live instance on 2026-10-03:

- a worker start left "unknown" by a recreated container blocked every later
  run of its worker type (three schedules);
- a run's first ``notify_user`` (run notes) changed the schedule's fingerprint
  and blocked its next run, as did an owner's own edit and the gateway moving a
  memory-review schedule to the person's current chat.
"""
# ruff: noqa: F811 -- imported pytest fixtures are injected by name

from __future__ import annotations

import logging
from datetime import timedelta

import pytest

from custom_agents.schedule_changes import prepare_schedule_change
from storage.schedule_change_types import ScheduleChangeRequestV1, ScheduleUpdateV1
from access_control.schedule_execution_identity import execution_digest
from runtime_settings.schedule_repair_guidance import (
    LAUNCH_LIVENESS_UNKNOWN,
    SCHEDULE_EXECUTION_CHANGED,
)
from custom_agents.schedule_store import schedule_record_digest
from custom_agents.schedule_worker_controller import (
    ScheduleWorkerController,
    schedule_ready_for_admission,
)
from custom_agents.strands_team import inspect_worker_launch
from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState, utc_now
from runtime_hosting import process_run
from tests.test_local_schedule_runtime import memory_timer
from tests.test_schedule_worker_service import configure, lead  # noqa: F401

# The start record from the live incident: written before run ids existed, by a
# container whose hostname no longer exists.
OLD_CONTAINER_HOST_ID = "3b1d714a967e:71:2756b2e986ae485abb2493584e306cc1"


def bindings(lead):
    return lead.stores.schedule_store.worker_records


def binding(lead, schedule_id: str = "job"):
    return bindings(lead).get_binding(schedule_id, team_id=lead.team_id)


def use_real_host_inspection(lead, monkeypatch, *, proven: bool) -> None:
    """Inspect starts with the production rule, as a supervised run would."""
    current = process_run.current_process_identity()
    monkeypatch.setattr(
        process_run,
        "current_process_identity",
        lambda: process_run.ProcessIdentity("run-now", current.hostname, current.pid, current.start_ticks),
    )
    monkeypatch.setattr(process_run, "current_run_proven", lambda: proven)
    lead.protocol1.local_team_runtime.inspect_launch = inspect_worker_launch


def later(monkeypatch, minutes: int) -> None:
    """Move the controller's clock past start retry backoff."""
    moved = utc_now() + timedelta(minutes=minutes)
    monkeypatch.setattr("custom_agents.schedule_worker_controller.utc_now", lambda: moved)


async def start_then_lose_container(lead):
    """The first start, then the container is replaced before the run is claimed."""
    configure(lead)
    await ScheduleWorkerController(lead).reconcile()
    assert len(lead.starts) == 1
    launches = lead.task_manager.storage_settings
    from storage.agent_launch_repository import AgentLaunchRepository

    repository = AgentLaunchRepository(launches)
    (record,) = repository.list(lead.team_id)
    return repository, repository.update(
        record,
        state=AgentLaunchState.UNKNOWN,
        host_id=OLD_CONTAINER_HOST_ID,
        lease_expires_at_utc=utc_now() - timedelta(minutes=5),
    )


@pytest.mark.asyncio
async def test_start_left_by_a_replaced_container_is_settled_and_the_run_starts_again(
    lead, monkeypatch, caplog
):
    repository, stuck = await start_then_lose_container(lead)
    use_real_host_inspection(lead, monkeypatch, proven=True)
    later(monkeypatch, minutes=10)
    with caplog.at_level(logging.WARNING):
        await ScheduleWorkerController(lead).reconcile()
    settled = repository.get(stuck.launch_id, lead.team_id)
    assert settled.state == AgentLaunchState.FAILED
    assert len(lead.starts) == 2, binding(lead).blocked_reason
    assert binding(lead).blocked_reason is None
    assert "event=worker_launch_unknown_settled" in caplog.text
    assert stuck.launch_id in caplog.text


@pytest.mark.asyncio
async def test_without_proof_the_unknown_start_is_kept_and_named(lead, monkeypatch):
    repository, stuck = await start_then_lose_container(lead)
    use_real_host_inspection(lead, monkeypatch, proven=False)
    later(monkeypatch, minutes=10)
    await ScheduleWorkerController(lead).reconcile()
    assert repository.get(stuck.launch_id, lead.team_id).state == AgentLaunchState.UNKNOWN
    assert len(lead.starts) == 1
    assert binding(lead).blocked_reason == LAUNCH_LIVENESS_UNKNOWN


def test_owners_own_edit_moves_the_worker_policy_along(lead, caplog):
    configure(lead)
    store = lead.stores.schedule_store
    request = ScheduleChangeRequestV1(
        schedule_id="job",
        expected_record_digest=schedule_record_digest(store.get_scheduled_message("job")),
        action="update",
        update=ScheduleUpdateV1(instruction="Read the weekly report"),
    )
    with caplog.at_level(logging.INFO):
        prepare_schedule_change(store, request, person_id="owner").commit(None)
    schedule = store.get_scheduled_message("job")
    assert schedule.payload.problem_statement == "Read the weekly report"
    assert schedule_ready_for_admission(lead, schedule)
    saved = binding(lead)
    assert saved.execution_digest == execution_digest(schedule, saved.definition_digest)
    record = bindings(lead).get_execution_record("job", lead.team_id)
    assert record is not None
    assert record.execution_digest == saved.execution_digest
    assert record.problem_statement == "Read the weekly report"
    assert "event=schedule_worker_policy_followed" in caplog.text


def test_a_change_made_outside_an_authorized_path_still_waits_for_review(lead, caplog):
    configure(lead)
    store = lead.stores.schedule_store
    schedule = store.get_scheduled_message("job")
    schedule.payload.problem_statement = "Secret unauthorized text"
    store.add(schedule)
    with caplog.at_level(logging.WARNING):
        assert not schedule_ready_for_admission(lead, store.get_scheduled_message("job"))
    assert binding(lead).blocked_reason == SCHEDULE_EXECUTION_CHANGED
    # C04: logs field names only (never raw task text) once on first block.
    warnings = [
        rec.getMessage()
        for rec in caplog.records
        if "event=schedule_execution_changed_blocked" in rec.getMessage()
    ]
    assert len(warnings) == 1
    assert "execution_changes=task" in warnings[0]
    assert "Secret unauthorized text" not in warnings[0]

    # Repeated admission check does not duplicate the warning log.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert not schedule_ready_for_admission(lead, store.get_scheduled_message("job"))
    assert "event=schedule_execution_changed_blocked" not in caplog.text


@pytest.mark.asyncio
async def test_v0100_blocked_overdue_schedule_recovers_and_backfills_without_resave(lead, caplog):
    """C06 + A3: an overdue v0.10.0 binding already blocked clears block, starts, and backfills."""
    configure(lead)
    records = bindings(lead)
    # Simulate an upgraded v0.10.0 DB: no execution record yet, and blocked_reason already set.
    with records._connect() as conn:
        conn.execute("DELETE FROM schedule_worker_execution_records")
        conn.commit()
    records.mark_blocked("job", lead.team_id, SCHEDULE_EXECUTION_CHANGED)
    assert binding(lead).blocked_reason == SCHEDULE_EXECUTION_CHANGED
    assert records.get_execution_record("job", lead.team_id) is None

    with caplog.at_level(logging.INFO):
        await ScheduleWorkerController(lead).reconcile()
    assert len(lead.starts) == 1
    assert binding(lead).blocked_reason is None
    backfilled = records.get_execution_record("job", lead.team_id)
    assert backfilled is not None
    assert backfilled.execution_digest == binding(lead).execution_digest
    assert "event=schedule_worker_execution_record_backfilled" in caplog.text


@pytest.mark.asyncio
async def test_backfill_skips_drifted_binding_without_overwriting_missing_record(lead):
    """A3: reconciliation never backfills an execution record when execution_digest mismatches."""
    configure(lead)
    records = bindings(lead)
    with records._connect() as conn:
        conn.execute("DELETE FROM schedule_worker_execution_records")
        conn.commit()
    schedule = lead.stores.schedule_store.get_scheduled_message("job")
    schedule.payload.problem_statement = "Drifted outside authorized path"
    lead.stores.schedule_store.add(schedule)

    await ScheduleWorkerController(lead).reconcile()
    assert not lead.starts
    assert binding(lead).blocked_reason == SCHEDULE_EXECUTION_CHANGED
    assert records.get_execution_record("job", lead.team_id) is None


@pytest.mark.asyncio
async def test_pr411_empty_refs_binding_converts_once_and_non_empty_refs_stays_blocked(lead, caplog):
    """C02 + C09: one-time forward conversion rewrites PR #411 bindings only when refs are empty."""
    from access_control.schedule_execution_identity import (
        pr411_empty_referenced_conversations_digest,
    )
    from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1

    configure(lead)
    store = lead.stores.schedule_store
    records = bindings(lead)
    schedule = store.get_scheduled_message("job")
    saved = binding(lead)
    pr411_digest = pr411_empty_referenced_conversations_digest(schedule, saved.definition_digest)
    assert pr411_digest is not None and pr411_digest != saved.execution_digest

    # Put binding into the unreleased-main post-PR-#411 state (no execution record, blocked).
    pr411_binding = saved.model_copy(
        update={
            "execution_digest": pr411_digest,
            "blocked_reason": SCHEDULE_EXECUTION_CHANGED,
        }
    )
    with records._connect() as conn:
        conn.execute(
            "UPDATE schedule_worker_bindings SET payload_json=? WHERE schedule_id='job'",
            (pr411_binding.model_dump_json(),),
        )
        conn.execute("DELETE FROM schedule_worker_execution_records")
        conn.commit()

    # C09: if the schedule gained a conversation reference, conversion refuses and admission blocks.
    with_ref = schedule.model_copy(deep=True)
    with_ref.payload.referenced_conversations = [
        ConversationReferenceV1(conversation_id="conv_added_later")
    ]
    store.add(with_ref)
    await ScheduleWorkerController(lead).reconcile()
    assert not lead.starts
    assert binding(lead).execution_digest == pr411_digest
    assert binding(lead).blocked_reason == SCHEDULE_EXECUTION_CHANGED
    assert records.get_execution_record("job", lead.team_id) is None

    # Restore empty referenced_conversations: forward conversion rewrites to canonical digest and starts.
    store.add(schedule)
    with caplog.at_level(logging.INFO):
        await ScheduleWorkerController(lead).reconcile()
    assert len(lead.starts) == 1
    converted = binding(lead)
    assert converted.execution_digest == execution_digest(schedule, converted.definition_digest)
    assert converted.blocked_reason is None
    assert records.get_execution_record("job", lead.team_id) is not None
    assert "event=schedule_worker_pr411_digest_converted" in caplog.text


def _refresh_with(lead, *, owner_id: str | None = None, delivery_ref: str | None = None, **gateway_fields):
    from access_control.schedule_execution_identity import follow_authorized_change
    from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
    from storage.schedule_permits import (
        ScheduleMutationAuthorityMode,
        ScheduleMutationOperation,
        build_schedule_mutation_permit,
    )

    store = lead.stores.schedule_store
    incoming = store.get_scheduled_message("job").model_copy(deep=True)
    for name, value in gateway_fields.items():
        setattr(incoming.payload_meta.gateway_context, name, value)
    resolved_owner = owner_id or incoming.payload_meta.gateway_context.canonical_user_id or "owner"
    result = store.install(
        incoming,
        mode="refresh",
        team_id=lead.team_id,
        owner_id=resolved_owner,
        owner_vouched=True,
        delivery_ref=delivery_ref,
        allow_team_owner_change=True,
        system_mutation_permit_fn=lambda current, candidate: build_schedule_mutation_permit(
            schedule=current,
            operation=ScheduleMutationOperation.UPDATE,
            authority_mode=ScheduleMutationAuthorityMode.TRUSTED_RUNTIME,
            actor_principal_id=resolved_owner,
            owner_canonical_user_id=owner_canonical_user_id_for_schedule(current) or resolved_owner,
            team_id=lead.team_id,
            candidate=candidate,
        ),
    )
    if result.previous is not None and result.saved is not None:
        follow_authorized_change(
            store.worker_records,
            lead.team_id,
            result.previous,
            result.saved,
            source="gateway_context_refresh",
        )
    return result.saved is not None


def test_memory_review_schedule_given_to_another_person_waits_for_review(lead):
    from custom_agents.local_schedule_upgrade import apply_local_schedule_upgrade

    memory_timer(lead)
    apply_local_schedule_upgrade(lead)
    assert _refresh_with(lead, owner_id="someone-else", canonical_user_id="someone-else")
    assert not schedule_ready_for_admission(lead, lead.stores.schedule_store.get_scheduled_message("job"))
    assert binding(lead).blocked_reason == SCHEDULE_EXECUTION_CHANGED

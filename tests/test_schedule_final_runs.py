"""Final runs keep authority until completion, using real stores and signatures."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from access_control.identity import ContextVerifier, IdentityRejected
from access_control.task_identity import ScheduleRunLookup, job_schedule_id, resolve_task_identity
from custom_agents.schedule_permits import renew_schedule_permits
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.access_v2 import (
    AccessLevel, GrantStatus, GrantV1, PersonStanding, SubjectKind, SubjectRefV1, TargetKind, TargetRefV1,
)
from custom_agents import scheduled_runtime
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from custom_messages.enums import ProgressState, ScheduleManagementClass, SystemScheduleKind
from custom_messages.system_schedules import MEMORY_REVIEW_PREPARER, USERMEM_AUDIT_SCHEDULE_NAME_PREFIX
from storage.access_repository import AccessRepository
from tests.broker_access_support import forget_task_context_keys
from tests.scheduled_run_support import (
    ANN, SCHEDULE_ID, TEAM, build_world, fire, queued_run, record_ann, save_schedule, subscribe,
)

USER = "user"
# A person's memory review: a system timer that an on-demand local worker runs.
MEMORY_REVIEW = "memory_review"


@pytest.fixture
def world(tmp_path, monkeypatch):
    yield build_world(tmp_path, monkeypatch)
    forget_task_context_keys()


def start_final_run(world, *, interval=None, count=1, expires=None, followup=None, kind=USER, monkeypatch=None):
    record_ann(world, PersonStanding.ACTIVE)
    base = save_schedule(world)
    changed = base.model_copy(deep=True, update={
        "interval_ms": interval, "repeat_count": count, "expires_at_utc": expires,
    })
    changed.payload_header.response_routing_key = "gateway.responses"
    changed.payload_meta.followup_to_task_id = followup
    if kind == MEMORY_REVIEW:
        world.store.remove(SCHEDULE_ID)
        changed = changed.model_copy(update={
            "management_class": ScheduleManagementClass.SYSTEM,
            "system_schedule_kind": SystemScheduleKind.MEMORY_REVIEW_USERMEM,
            "schedule_name": USERMEM_AUDIT_SCHEDULE_NAME_PREFIX + ANN,
            "claim_named_agent_type": MEM_REVIEW_AGENT_TYPE,
        })
        world.store.add(changed)
        world.worker.named_agent_type = MEM_REVIEW_AGENT_TYPE
        world.tasks.set_owner_identity(
            agent_id=world.worker.id, agent_name="reviewer", team_id=TEAM, named_agent_type=MEM_REVIEW_AGENT_TYPE,
        )
        # The review's data preparation is not under test here.
        monkeypatch.setitem(
            scheduled_runtime.SYSTEM_SCHEDULE_PREPARERS, MEMORY_REVIEW_PREPARER, lambda _agent, _id, message: message,
        )
    else:
        world.store.update(changed, base=base)
    renew_schedule_permits(world.manager, signer=world.signer)

    async def scenario():
        await subscribe(world)
        claimed = world.store.claim_next_due(
            claimer_agent_id=world.worker.id, claimer_named_agent_type=world.worker.named_agent_type,
            claimer_team_id=TEAM,
        )
        return await fire(world, claimed)

    assert asyncio.run(scenario()) == {}
    return queued_run(world)


def resolve(world, run):
    return resolve_task_identity(
        verifier=ContextVerifier.from_env(), team_id=TEAM,
        task_context=run.meta.gateway_context.task_context,
        schedule_run=run.meta.gateway_context.schedule_run,
        schedule_runs=ScheduleRunLookup.from_storage(world.tasks.storage_settings),
    )


@pytest.mark.parametrize("interval,count", [(None, 1), (60_000, 1), (None, None), (None, 5)])
@pytest.mark.parametrize("kind", [USER, MEMORY_REVIEW])
def test_final_run_keeps_identity_and_cannot_fire_again_after_restart(world, monkeypatch, interval, count, kind):
    run = start_final_run(world, interval=interval, count=count, kind=kind, monkeypatch=monkeypatch)
    restarted = ScheduleStore(storage_settings=world.tasks.storage_settings)
    assert restarted.prune_expired() == 0
    row = restarted.get_row(SCHEDULE_ID)
    assert row["remaining_count"] == 0 and row["enabled"]
    assert resolve(world, run).person_id == ANN
    assert job_schedule_id(
        resolve(world, run), ScheduleRunLookup.from_storage(world.tasks.storage_settings),
        lead_agent_type="TeamArchitect",
    ) == (SCHEDULE_ID if kind == USER else None)
    assert restarted.get_next_due() is None
    assert restarted.claim_next_due(
        claimer_agent_id="replacement_worker", claimer_named_agent_type=world.worker.named_agent_type,
        claimer_team_id=TEAM,
    ) is None
    assert restarted.get_all_enabled() == []
    assert restarted.get_earliest_fire_time() is None


@pytest.mark.parametrize("state", [ProgressState.COMPLETED, ProgressState.FAILED,
                                   ProgressState.CANCELLED, ProgressState.ABANDONED])
def test_terminal_snapshot_allows_cleanup_and_ends_job_grants(world, state):
    run = start_final_run(world)
    repository = AccessRepository(world.tasks.storage_settings)
    grant = repository.create(GrantV1(
        grant_id="grant_final_run", team_id=TEAM,
        subject=SubjectRefV1(kind=SubjectKind.SCHEDULE, id=f"{TEAM}/{SCHEDULE_ID}"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:web_research"), level=AccessLevel.READ,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ANN),
        created_at_utc=datetime.now(timezone.utc),
    ))
    assert world.store.prune_expired() == 0
    assert repository.get(grant.grant_id).status == GrantStatus.ACTIVE
    assert world.tasks.update_main_task_state(run.task.task_id, state, datetime.now(timezone.utc).isoformat())
    assert world.store.prune_expired() == 1
    assert world.store.get_row(SCHEDULE_ID) is None
    assert repository.get(grant.grant_id).status == GrantStatus.REVOKED
    assert world.store.prune_expired() == 0


@pytest.mark.parametrize("control,reason", [("remove", "no longer exists"), ("disable", "turned off"),
                                           ("owner", "belongs to someone else"), ("person", "not active")])
def test_final_run_still_obeys_live_revocation(world, control, reason):
    run = start_final_run(world)
    if control == "remove":
        world.store.remove(SCHEDULE_ID)
    elif control == "disable":
        world.store.set_enabled(SCHEDULE_ID, False)
    elif control == "person":
        record_ann(world, PersonStanding.DISABLED, ())
    else:
        base = world.store.get_scheduled_message(SCHEDULE_ID)
        changed = base.model_copy(deep=True)
        changed.payload_meta.gateway_context.canonical_user_id = "usr_bob"
        world.store.update(changed, base=base)
    with pytest.raises(IdentityRejected, match=reason):
        resolve(world, run)


def test_retiming_an_admitted_one_time_run_keeps_the_new_reminder(world):
    run = start_final_run(world)
    base = world.store.get_scheduled_message(SCHEDULE_ID)
    later = datetime.now(timezone.utc) + timedelta(days=1)
    world.store.update(base.model_copy(update={"next_fire_at": later.isoformat()}), base=base)
    assert world.tasks.update_main_task_state(run.task.task_id, ProgressState.COMPLETED, later.isoformat())
    assert world.store.prune_expired() == 0
    assert world.store.get_row(SCHEDULE_ID)["remaining_count"] == 1
    assert world.store.get_scheduled_message(SCHEDULE_ID).next_fire_at == later.isoformat()


def _age_receipts(world, *, days: int) -> None:
    """Date the schedule's run receipts ``days`` back, as if their run started then."""

    records = world.store.worker_records
    with records._connect() as conn:
        for record in records.occurrences_for_schedule(SCHEDULE_ID, TEAM):
            aged = record.model_copy(update={"admitted_at_utc": record.admitted_at_utc - timedelta(days=days)})
            conn.execute(
                "UPDATE schedule_occurrences SET payload_json=? WHERE occurrence_id=?",
                (aged.model_dump_json(), record.occurrence_id),
            )
        conn.commit()


def test_a_receipt_older_than_a_runs_identity_no_longer_keeps_the_schedule(world, caplog):
    """A run's identity lasts 7 days, so a receipt nothing closed cannot keep a schedule and its access forever."""

    run = start_final_run(world)
    repository = AccessRepository(world.tasks.storage_settings)
    grant = repository.create(GrantV1(
        grant_id="grant_final_run", team_id=TEAM,
        subject=SubjectRefV1(kind=SubjectKind.SCHEDULE, id=f"{TEAM}/{SCHEDULE_ID}"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:web_research"), level=AccessLevel.READ,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ANN),
        created_at_utc=datetime.now(timezone.utc),
    ))
    _age_receipts(world, days=6)
    assert world.store.prune_expired() == 0
    _age_receipts(world, days=2)
    caplog.set_level("WARNING")
    assert world.store.prune_expired() == 1
    assert world.store.get_row(SCHEDULE_ID) is None
    assert repository.get(grant.grant_id).status == GrantStatus.REVOKED
    assert f"event=schedule_receipt_expired schedule_id={SCHEDULE_ID} task_id={run.task.task_id}" in caplog.text

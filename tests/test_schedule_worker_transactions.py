"""Real storage contention, admission rollback and policy revision fencing."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from dataclasses import replace
from datetime import timedelta
from threading import Barrier
from uuid import uuid4

import pytest

from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import (
    AgentLaunchState,
    AgentLaunchV1,
    ScheduleOccurrenceV1,
    occurrence_identity,
    utc_now,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass

from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity, LaunchConflict
from storage.config import resolve_storage_settings
from storage.runtime_custody import DeferredMessageClaim, RuntimeCustodyLost, deferred_message_id
from storage.runtime_state_repository import create_runtime_state_repository
from storage.schedule_worker_repository import ScheduleWorkerConflict
from tests.runtime_snapshot_fixtures import snapshot_json


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
    ]
)
def stores(tmp_path, request):
    if request.param == "postgres":
        from psycopg.conninfo import make_conninfo
        from storage.postgres_connection import connect_postgres

        dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip(
                "LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL contention tests"
            )
        schema = "scheduled_worker_test_" + uuid4().hex
        with connect_postgres(dsn) as conn:
            conn.execute(f"CREATE SCHEMA {schema}")
            conn.commit()
        scoped_dsn = make_conninfo(dsn, options=f"-csearch_path={schema}")
        settings = resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": scoped_dsn}}
        )
    else:
        settings = resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "runtime.db")}}
        )
    try:
        yield (
            ScheduleStore(storage_settings=settings),
            create_runtime_state_repository(settings),
            AgentLaunchRepository(settings),
        )
    finally:
        if request.param == "postgres":
            with connect_postgres(dsn) as conn:
                conn.execute(f"DROP SCHEMA {schema} CASCADE")
                conn.commit()


def make_launch(**changes):
    fields = dict(
        launch_id=uuid4().hex,
        agent_id=uuid4().hex,
        team_id="team",
        owner_canonical_user_id="owner",
        named_agent_type="Worker",
        definition_digest="a" * 64,
        host_id="test:123:boot",
        source="schedule",
        lease_expires_at_utc=utc_now() + timedelta(minutes=2),
    )
    return AgentLaunchV1(**{**fields, **changes})


def seed_schedule(store):
    schedule = ScheduledMessage(
        schedule_id="schedule",
        management_class=ScheduleManagementClass.USER,
        payload=Task(
            task_type=MessageMetaType.REQUEST, problem_statement="Read report"
        ),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(canonical_user_id="owner")
        ),
        claim_team_id="team",
        claim_named_agent_type="Worker",
        interval_ms=60_000,
        repeat_count=None,
        next_fire_at=(utc_now() - timedelta(minutes=1)).isoformat(),
    )
    store.add(schedule)
    return schedule


def claim_occurrence(store, schedule, agent_id="worker"):
    claim = store.claim_next_due(
        claimer_agent_id=agent_id,
        claimer_named_agent_type="Worker",
        claimer_team_id="team",
    )
    key = occurrence_identity(schedule.schedule_id, schedule.next_fire_at)
    return ScheduleOccurrenceV1(
        occurrence_id=key,
        schedule_id=schedule.schedule_id,
        task_id="task_" + key,
        due_at=schedule.next_fire_at,
        team_id="team",
        owner_canonical_user_id="owner",
        named_agent_type="Worker",
        execution_digest="a" * 64,
        agent_id=agent_id,
        claim_token=claim["claim_token"],
    )


def admit(runtime, occurrence):
    runtime.save_task_runtime(
        expect_existing=False,
        owner_agent_id=occurrence.agent_id,
        owner_agent_name="worker",
        team_id="team",
        owner_named_agent_type="Worker",
        runtime_state_json=snapshot_json(
            occurrence.coalesced_into_task_id or occurrence.task_id
        ),
        schedule_admission=occurrence,
    )


def test_parallel_controllers_join_one_launch(stores):
    _, _, repository = stores
    barrier = Barrier(8)

    def reserve(_):
        barrier.wait()
        return repository.reserve(make_launch(), LaunchCapacity.defaults(), join=True)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(reserve, range(8)))
    assert sum(created for _, created in results) == 1
    assert len({launch.launch_id for launch, _ in results}) == 1


def test_expired_worker_cannot_renew_its_lease(stores):
    _, _, repository = stores
    record, _ = repository.reserve(make_launch(), LaunchCapacity.defaults(), join=False)
    starting = repository.update(record, state=AgentLaunchState.STARTING)
    ready = repository.update(
        starting,
        state=AgentLaunchState.READY,
        lease_expires_at_utc=utc_now() - timedelta(seconds=5),
    )
    with pytest.raises(LaunchConflict, match="stale_launch_lease"):
        repository.renew(ready, lease_seconds=120)


def test_occurrence_receipt_and_runtime_snapshot_commit_together(stores):
    store, runtime, _ = stores
    schedule = seed_schedule(store)
    occurrence = claim_occurrence(store, schedule)
    admit(runtime, occurrence)
    assert (
        store.get_scheduled_message(schedule.schedule_id).next_fire_at
        == schedule.next_fire_at
    )
    assert (
        store.worker_records.get_occurrence(occurrence.occurrence_id, "team").task_id
        == occurrence.task_id
    )
    # Simulate death before advancing the schedule. A second owner can acquire
    # the claim, but cannot create a second executable copy of this occurrence.
    store.release_claim(
        schedule.schedule_id,
        claim_token=occurrence.claim_token,
        claimer_agent_id="worker",
    )
    second = claim_occurrence(store, schedule, "replacement")
    with pytest.raises(ScheduleWorkerConflict, match="already_admitted"):
        admit(runtime, second)
    assert runtime.load_task_runtime_by_owner("replacement") == []
    assert len(runtime.load_task_runtime_by_owner("worker")) == 1


def test_stale_claim_rolls_back_new_runtime_custody(stores):
    store, runtime, _ = stores
    schedule = seed_schedule(store)
    occurrence = claim_occurrence(store, schedule)
    store.release_claim(
        schedule.schedule_id,
        claim_token=occurrence.claim_token,
        claimer_agent_id="worker",
    )
    with pytest.raises(ScheduleWorkerConflict, match="stale_schedule_admission_claim"):
        admit(runtime, occurrence)
    assert runtime.load_task_runtime_by_owner("worker") == []
    assert store.worker_records.for_task(occurrence.task_id, "team") is None


def test_recovery_transfers_occurrence_and_runtime_custody(stores):
    store, runtime, _ = stores
    occurrence = claim_occurrence(store, seed_schedule(store))
    admit(runtime, occurrence)
    sources = runtime.load_task_runtime_by_owner("worker")
    runtime.commit_task_runtime_recovery(
        sources=sources, replacement=replace(sources[0], owner_agent_id="replacement")
    )
    assert (
        store.worker_records.for_task(occurrence.task_id, "team").agent_id
        == "replacement"
    )
    assert runtime.load_task_runtime_by_owner("worker") == []


def test_lost_launch_fence_blocks_admission_even_with_valid_schedule_claim(stores):
    store, runtime, repository = stores
    occurrence = claim_occurrence(store, seed_schedule(store))
    launch, _ = repository.reserve(
        make_launch(agent_id="worker"), LaunchCapacity.defaults(), join=True
    )
    ready = repository.update(launch, state=AgentLaunchState.READY)
    repository.update(ready, state=AgentLaunchState.UNKNOWN)
    with pytest.raises(ScheduleWorkerConflict, match="worker_launch_custody_lost"):
        admit(runtime, occurrence.model_copy(update={"launch_id": launch.launch_id}))
    assert runtime.load_task_runtime_by_owner("worker") == []


def test_a_refused_save_records_no_outcome_and_keeps_the_receipt_with_the_new_owner(stores):
    """A previous owner still running after a takeover finishes the run: nothing is written."""
    store, runtime, _ = stores
    occurrence = claim_occurrence(store, seed_schedule(store))
    admit(runtime, occurrence)
    sources = runtime.load_task_runtime_by_owner("worker")
    runtime.commit_task_runtime_recovery(
        sources=sources, replacement=replace(sources[0], owner_agent_id="replacement")
    )
    finished = json.loads(snapshot_json(occurrence.task_id))
    finished["tasks"][0]["state"] = "completed"
    with pytest.raises(RuntimeCustodyLost):
        runtime.save_task_runtime(
            expect_existing=True,
            owner_agent_id="worker",
            owner_agent_name="worker",
            team_id="team",
            owner_named_agent_type="Worker",
            runtime_state_json=json.dumps(finished),
        )
    receipt = store.worker_records.get_occurrence(occurrence.occurrence_id, "team")
    assert (receipt.agent_id, receipt.state, receipt.finished_at_utc) == ("replacement", "admitted", None)
    assert runtime.load_task_runtime_by_owner("worker") == []


def deferred_retry_reply(runtime):
    envelope = MessageEnvelope(msg_content=Task(task_type=MessageMetaType.REQUEST, problem_statement="Retry later"))
    runtime.add_deferred_message(
        owner_agent_id="worker", owner_agent_name="worker", team_id="team",
        owner_named_agent_type="Worker", message_id=envelope.msg_header.message_id,
        envelope_json=envelope.model_dump_json(), first=False,
        expect_existing=bool(runtime.load_deferred_messages_by_owner("worker")),
    )
    return DeferredMessageClaim("worker", envelope.msg_header.message_id)


def deferred_reply_ids(runtime):
    return [
        deferred_message_id(message)
        for row in runtime.load_deferred_messages_by_owner("worker")
        for message in json.loads(row.messages_json)
    ]


def test_execution_record_atomic_configure_rebind_cas_and_immediate_delete(stores):
    """A3 + C01 + C05: SQLite and PostgreSQL atomic execution record persistence, CAS, and deletion."""
    from access_control.schedule_execution_identity import (
        build_execution_record,
        execution_digest,
    )
    from custom_messages.contracts.schedule_worker_v1 import (
        ScheduleWorkerBindingV1,
        ScheduleWorkerPolicySpecV1,
    )
    from storage.schedule_permits import schedule_control_state_digest

    store, runtime, _ = stores
    schedule = seed_schedule(store)
    records = store.worker_records
    def_digest = "d" * 64
    exec_digest = execution_digest(schedule, def_digest)
    binding = ScheduleWorkerBindingV1(
        schedule_id=schedule.schedule_id,
        team_id="team",
        owner_canonical_user_id="owner",
        target_agent_type="Worker",
        definition_digest=def_digest,
        execution_digest=exec_digest,
        revision=1,
        policy=ScheduleWorkerPolicySpecV1(),
        actor_principal_id="lead",
        authority_mode="agreement",
    )
    record = build_execution_record(
        schedule,
        schedule_id=schedule.schedule_id,
        team_id="team",
        policy_revision=1,
        definition_digest=def_digest,
    )

    # Mismatched execution_record is rejected before modifying anything.
    with pytest.raises(ScheduleWorkerConflict, match="execution_record_does_not_match_policy"):
        records.configure(
            binding,
            schedule,
            expected_revision=0,
            expected_control_digest=schedule_control_state_digest(schedule),
            execution_record=record.model_copy(update={"policy_revision": 2}),
        )
    assert records.get_binding(schedule.schedule_id, team_id="team") is None
    assert records.get_execution_record(schedule.schedule_id, "team") is None

    # Atomic configure persists both binding and execution record.
    records.configure(
        binding,
        schedule,
        expected_revision=0,
        expected_control_digest=schedule_control_state_digest(schedule),
        execution_record=record,
    )
    saved_record = records.get_execution_record(schedule.schedule_id, "team")
    assert saved_record is not None
    assert saved_record.execution_digest == exec_digest
    assert saved_record.problem_statement == "Read report"

    # save_execution_record rejects stale revision and mismatched digest, accepts exact match.
    assert not records.save_execution_record(record.model_copy(update={"policy_revision": 2}))
    assert not records.save_execution_record(record.model_copy(update={"execution_digest": "f" * 64}))
    assert records.save_execution_record(record)

    # rebind_execution updates binding and execution record atomically, syncing revision if bumped.
    updated_schedule = schedule.model_copy(deep=True)
    updated_schedule.payload.problem_statement = "Read updated report"
    new_digest = execution_digest(updated_schedule, def_digest)
    updated_record = build_execution_record(
        updated_schedule,
        schedule_id=schedule.schedule_id,
        team_id="team",
        policy_revision=1,
        definition_digest=def_digest,
    )
    # Wrong expected_digest leaves both binding and execution record untouched.
    assert not records.rebind_execution(
        schedule.schedule_id,
        "team",
        expected_digest="0" * 64,
        new_digest=new_digest,
        owner_id="owner",
        execution_record=updated_record,
    )
    assert records.get_execution_record(schedule.schedule_id, "team").problem_statement == "Read report"

    # Mismatched execution_record fails closed on rebind_execution.
    with pytest.raises(ScheduleWorkerConflict, match="execution_record_does_not_match_policy"):
        records.rebind_execution(
            schedule.schedule_id,
            "team",
            expected_digest=exec_digest,
            new_digest=new_digest,
            owner_id="owner",
            execution_record=record,
        )

    assert records.rebind_execution(
        schedule.schedule_id,
        "team",
        expected_digest=exec_digest,
        new_digest=new_digest,
        owner_id="owner",
        execution_record=updated_record,
    )
    rebound_record = records.get_execution_record(schedule.schedule_id, "team")
    assert rebound_record is not None
    assert rebound_record.execution_digest == new_digest
    assert rebound_record.problem_statement == "Read updated report"

    # C01: re-saving after an owner change updates the owner_id column and execution record.
    reassigned = updated_schedule.model_copy(deep=True)
    reassigned.payload_meta.gateway_context.canonical_user_id = "new_owner"
    store.add(reassigned)
    reassigned_digest = execution_digest(reassigned, def_digest)
    reassigned_binding = binding.model_copy(
        update={
            "owner_canonical_user_id": "new_owner",
            "execution_digest": reassigned_digest,
            "revision": 2,
        }
    )
    reassigned_record = build_execution_record(
        reassigned,
        schedule_id=schedule.schedule_id,
        team_id="team",
        policy_revision=2,
        definition_digest=def_digest,
    )
    records.configure(
        reassigned_binding,
        reassigned,
        expected_revision=1,
        expected_control_digest=schedule_control_state_digest(reassigned),
        execution_record=reassigned_record,
    )
    with records._connect() as conn:
        owner_col = conn.execute(
            f"SELECT owner_id FROM schedule_worker_bindings WHERE schedule_id={records.dialect.bind}",
            (schedule.schedule_id,),
        ).fetchone()[0]
    assert owner_col == "new_owner"
    assert records.get_execution_record(schedule.schedule_id, "team").owner == "new_owner"

    # C05: deleting a schedule removes schedule_worker_execution_records immediately even when
    # a finished occurrence receipt keeps the binding alive until retention pruning.
    occurrence = claim_occurrence(store, reassigned)
    occurrence = occurrence.model_copy(
        update={
            "owner_canonical_user_id": "new_owner",
            "execution_digest": reassigned_digest,
            "policy_revision": 2,
        }
    )
    admit(runtime, occurrence)
    assert store.worker_records.supersede_run(occurrence.task_id, "team", reason="done")
    assert store.remove(schedule.schedule_id)
    assert records.get_execution_record(schedule.schedule_id, "team") is None
    assert records.get_binding(schedule.schedule_id, team_id="team") is not None

    # F4: save_execution_record and rebind_execution refuse to resurrect deleted task text
    # when scheduled_messages is gone even while schedule_worker_bindings still exists.
    assert not records.save_execution_record(reassigned_record)
    assert records.get_execution_record(schedule.schedule_id, "team") is None
    assert not records.rebind_execution(
        schedule.schedule_id,
        "team",
        expected_digest=reassigned_digest,
        new_digest="e" * 64,
        owner_id="new_owner",
        execution_record=reassigned_record.model_copy(update={"execution_digest": "e" * 64}),
    )
    assert records.get_execution_record(schedule.schedule_id, "team") is None

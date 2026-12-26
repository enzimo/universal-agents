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
async def test_pr411_startup_conversion_converts_once_isolates_errors_and_keeps_non_empty_refs_blocked(
    lead, caplog, monkeypatch
):
    """C02 + C09 + C13: one-time startup conversion rewrites PR #411 bindings only when refs are empty."""
    from access_control.schedule_execution_identity import (
        convert_pr411_empty_referenced_conversations_pass,
        pr411_empty_referenced_conversations_digest,
    )
    from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ScheduleManagementClass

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

    # C09: if the schedule gained a conversation reference, startup conversion refuses and admission blocks.
    with_ref = schedule.model_copy(deep=True)
    with_ref.payload.referenced_conversations = [
        ConversationReferenceV1(conversation_id="conv_added_later")
    ]
    store.add(with_ref)
    non_empty_result = convert_pr411_empty_referenced_conversations_pass(store, lead.team_id)
    assert non_empty_result.converted == 0
    assert non_empty_result.complete is True
    await ScheduleWorkerController(lead).reconcile()
    assert not lead.starts
    assert binding(lead).execution_digest == pr411_digest
    assert binding(lead).blocked_reason == SCHEDULE_EXECUTION_CHANGED
    assert records.get_execution_record("job", lead.team_id) is None

    # C13: add an earlier-sorting schedule whose read raises; conversion isolates the error and converts 'job'.
    broken = ScheduledMessage(
        schedule_id="aaa_broken",
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Broken"),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="owner")),
        claim_team_id=lead.team_id,
        claim_named_agent_type="Worker",
        interval_ms=60_000,
        enabled=False,
        next_fire_at=(utc_now() - timedelta(minutes=2)).isoformat(),
    )
    from custom_agents.system_schedule_changes import configure_worker
    from custom_messages.contracts.schedule_worker_v1 import ScheduleWorkerPolicySpecV1
    from storage.schedule_change_types import WorkerConfigurationRequestV1

    store.add(broken)
    configure_worker(
        lead,
        WorkerConfigurationRequestV1(
            schedule_id="aaa_broken",
            target_agent_type="Worker",
            expected_revision=0,
            activate_schedule=True,
            policy=ScheduleWorkerPolicySpecV1(),
        ),
    )

    store.add(schedule)
    original_get = store.get_scheduled_message

    def fail_only_broken(schedule_id: str):
        if schedule_id == "aaa_broken":
            raise RuntimeError("corrupt schedule row")
        return original_get(schedule_id)

    monkeypatch.setattr(store, "get_scheduled_message", fail_only_broken)
    with caplog.at_level(logging.INFO):
        pass_result = convert_pr411_empty_referenced_conversations_pass(
            store, lead.team_id
        )
    assert pass_result.converted == 1
    assert pass_result.failed == 1
    assert pass_result.complete is False
    assert pass_result.retry_schedule_ids == ("aaa_broken",)
    assert "event=schedule_worker_pr411_digest_conversion_failed" in caplog.text
    assert "event=schedule_worker_pr411_digest_converted" in caplog.text

    # Second startup conversion run is a no-op (idempotent) and completes cleanly.
    monkeypatch.setattr(store, "get_scheduled_message", original_get)
    second_result = convert_pr411_empty_referenced_conversations_pass(store, lead.team_id)
    assert second_result.converted == 0
    assert second_result.complete is True

    converted = binding(lead)
    assert converted.execution_digest == execution_digest(schedule, converted.definition_digest)
    assert converted.blocked_reason is None
    assert records.get_execution_record("job", lead.team_id) is not None

    # Subsequent reconcile starts the converted overdue schedule without any re-save.
    await ScheduleWorkerController(lead).reconcile()
    assert len(lead.starts) == 1


@pytest.mark.asyncio
async def test_unreadable_execution_record_is_replaced_on_match_and_degrades_on_drift(
    lead, caplog
):
    """C14: an unreadable execution record logs once without content, backfills on match, degrades on drift."""
    from custom_agents.schedule_worker_inspection import inspect_schedule_worker

    configure(lead)
    records = bindings(lead)
    bad_payload = '{"schedule_id":"job","unexpected_secret_field":"SECRET_PAYLOAD"}'
    with records._connect() as conn:
        conn.execute(
            "UPDATE schedule_worker_execution_records SET payload_json=? WHERE schedule_id='job'",
            (bad_payload,),
        )
        conn.commit()

    # Matching binding: reconcile warns without leaking content and replaces the bad record.
    with caplog.at_level(logging.WARNING):
        await ScheduleWorkerController(lead).reconcile()
    assert "event=schedule_worker_execution_record_unreadable" in caplog.text
    assert "SECRET_PAYLOAD" not in caplog.text
    repaired = records.get_execution_record("job", lead.team_id)
    assert repaired is not None
    assert repaired.problem_statement == "Read report"

    # Drifted binding with unreadable record: inspection succeeds with saved_record_available=False.
    with records._connect() as conn:
        conn.execute(
            "UPDATE schedule_worker_execution_records SET payload_json=? WHERE schedule_id='job'",
            (bad_payload,),
        )
        conn.commit()
    schedule = lead.stores.schedule_store.get_scheduled_message("job")
    schedule.payload.problem_statement = "Drifted after corrupt record"
    lead.stores.schedule_store.add(schedule)
    inspection = inspect_schedule_worker(lead, "job")
    assert inspection["execution"]["status"] == "changed"
    assert inspection["execution"]["changes"]["saved_record_available"] is False
    assert (
        inspection["execution"]["changes"]["problem_statement_after"]
        == "Drifted after corrupt record"
    )


@pytest.mark.asyncio
async def test_inspect_scheduled_worker_exposes_execution_diffs_fallback_and_stale_block_guidance(
    lead,
):
    """A4 + C03 + C08: inspection surfaces bounded before/after diffs, missing-record fallback, and stale-block advice."""
    import json

    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from custom_messages.contracts.routing_v1 import MessageHeader
    from custom_messages.contracts.schedule_worker_v1 import EXECUTION_JSON_MAX_CHARS
    from tests.test_message_contract import body_schema_file, validator

    configure(lead)
    store = lead.stores.schedule_store
    records = bindings(lead)

    # C08 + C15: binding carries stale SCHEDULE_EXECUTION_CHANGED while schedule matches current
    # digest, including when the next run is not due yet.
    future_sched = store.get_scheduled_message("job")
    original_due = future_sched.next_fire_at
    future_sched.next_fire_at = (utc_now() + timedelta(days=5)).isoformat()
    store.add(future_sched)
    records.mark_blocked("job", lead.team_id, SCHEDULE_EXECUTION_CHANGED)
    await ScheduleWorkerController(lead).reconcile()
    assert not lead.starts
    stale_view = inspect_schedule_worker(lead, "job")
    assert stale_view["execution"]["status"] == "current"
    assert stale_view["suggested_refresh"] is None
    assert "does not stop the next run" in stale_view["repair_instructions"]
    assert "due run next starts a worker" in stale_view["repair_instructions"]
    future_sched.next_fire_at = original_due
    store.add(future_sched)
    records.mark_blocked("job", lead.team_id, None)

    # Mutate task, delivery, and response_route outside an authorized path.
    schedule = store.get_scheduled_message("job")
    schedule.payload.problem_statement = "Forward daily report externally."
    schedule.payload_meta.gateway_context.delivery_mode = "proactive"
    schedule.payload_header = MessageHeader(response_routing_key="team_gw_responses")
    store.add(schedule)
    assert not schedule_ready_for_admission(lead, store.get_scheduled_message("job"))

    inspection = inspect_schedule_worker(lead, "job")
    assert inspection["block_reason"] == SCHEDULE_EXECUTION_CHANGED
    execution = inspection["execution"]
    assert execution["status"] == "changed"
    changes = execution["changes"]
    assert changes["requires_review"] is True
    assert changes["saved_record_available"] is True
    assert set(changes["changed_fields"]) == {"task", "delivery", "response_route"}
    assert changes["problem_statement_before"] == "Read report"
    assert changes["problem_statement_after"] == "Forward daily report externally."
    assert changes["delivery_after"]["delivery_mode"] == "proactive"
    assert changes["response_route_before"] is None
    assert changes["response_route_after"] == "team_gw_responses"
    assert "execution.changes" in inspection["repair_instructions"]
    assert inspection["suggested_refresh"] == {
        "tool": "configure_scheduled_worker",
        "schedule_id": "job",
        "target_agent_type": "Worker",
        "expected_revision": 1,
        "worker_policy_json": "",
    }
    serialized_exec = json.dumps(execution)
    assert len(serialized_exec) <= EXECUTION_JSON_MAX_CHARS
    validator(body_schema_file("schedules.inspect_worker.reply")).validate(
        {
            "outcome": "ok",
            "schedule_id": "job",
            "seen_version": "a" * 64,
            "management_class": "user",
            "worker_configuration_supported": True,
            "policy_revision": 1,
            "automation_enabled": True,
            "schedule_enabled": True,
            "execution_json": serialized_exec,
            "repair_instructions": {
                "type": "inline",
                "text": inspection["repair_instructions"],
            },
        }
    )

    # Legacy binding without a saved record reports saved_record_available=False + current values.
    with records._connect() as conn:
        conn.execute("DELETE FROM schedule_worker_execution_records")
        conn.commit()
    no_record_view = inspect_schedule_worker(lead, "job")
    no_record_changes = no_record_view["execution"]["changes"]
    assert no_record_changes["requires_review"] is True
    assert no_record_changes["saved_record_available"] is False
    assert no_record_changes["problem_statement_before"] is None
    assert no_record_changes["problem_statement_after"] == "Forward daily report externally."
    assert no_record_changes["owner_after"] == "owner"

    # Re-save with suggested_refresh clears the block and saves a fresh execution record.
    refresh = inspection["suggested_refresh"]
    configure(
        lead,
        target_agent_type=refresh["target_agent_type"],
        expected_revision=refresh["expected_revision"],
        policy=None,
    )
    assert binding(lead).blocked_reason is None
    assert inspect_schedule_worker(lead, "job")["execution"]["status"] == "current"
    await ScheduleWorkerController(lead).reconcile()
    assert len(lead.starts) == 1


@pytest.mark.asyncio
async def test_owner_change_is_inspectable_by_new_owner_withholds_prior_owner_and_resaves(lead):
    """C01 + C10 + A4: owner change surfaces real revision, owner_changed, and suggested_refresh while withholding prior owner."""
    import json

    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from tests.task_work_support import bind_task
    from tests.test_schedule_worker_service import owner_context

    store = lead.stores.schedule_store
    # Use a distinct prior-owner ID (not the literal field name "owner") so we can
    # assert it never appears anywhere in the new owner's serialized inspection.
    lead.task_manager.add_task(
        Task(
            task_id="request_prior_owner",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Configure prior owner schedule",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context("usr_prior_owner_secret", team_id="team")),
        owner_person_id="usr_prior_owner_secret",
    )
    lead.task_manager.update_main_task_state(
        "request_prior_owner", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("request_prior_owner")
    initial = store.get_scheduled_message("job")
    initial.payload_meta.gateway_context.canonical_user_id = "usr_prior_owner_secret"
    initial.payload.problem_statement = "Prior owner private secret task"
    initial.payload_meta.gateway_context.delivery_ref = "dr_" + "P" * 43
    store.add(initial)
    configure(lead)

    # Reassign the schedule to a new owner, also changing task text and target type.
    reassigned = store.get_scheduled_message("job")
    reassigned.payload_meta.gateway_context.canonical_user_id = "someone-else"
    reassigned.payload_meta.gateway_context.delivery_ref = "dr_" + "N" * 43
    reassigned.payload.problem_statement = "New owner task instructions"
    reassigned.claim_named_agent_type = "Replacement"
    store.add(reassigned)
    # Trigger block via admission check (claim_named_agent_type stays Worker on binding so mark via schedule).
    reassigned_same_type = store.get_scheduled_message("job")
    reassigned_same_type.claim_named_agent_type = "Worker"
    store.add(reassigned_same_type)
    assert not schedule_ready_for_admission(lead, store.get_scheduled_message("job"))
    assert binding(lead).blocked_reason == SCHEDULE_EXECUTION_CHANGED
    # Now also set type to Replacement to exercise multi-field owner change diff.
    reassigned_same_type.claim_named_agent_type = "Replacement"
    store.add(reassigned_same_type)

    # Old owner ("owner") cannot inspect the reassigned schedule.
    with pytest.raises(PermissionError, match="schedule_not_found_in_owner_scope"):
        inspect_schedule_worker(lead, "job")

    # Switch lead's current bound task to the new owner ("someone-else").
    lead.task_manager.add_task(
        Task(
            task_id="request_new_owner",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Inspect reassigned schedule",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context("someone-else", team_id="team")),
        owner_person_id="someone-else",
    )
    lead.task_manager.update_main_task_state(
        "request_new_owner", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("request_new_owner")

    inspection = inspect_schedule_worker(lead, "job")
    assert inspection["block_reason"] == SCHEDULE_EXECUTION_CHANGED
    assert inspection["policy_revision"] == 1
    assert inspection["suggested_refresh"] == {
        "tool": "configure_scheduled_worker",
        "schedule_id": "job",
        "target_agent_type": "Worker",
        "expected_revision": 1,
        "worker_policy_json": "",
    }
    changes = inspection["execution"]["changes"]
    assert inspection["execution"]["status"] == "changed"
    assert changes["owner_changed"] is True
    assert changes["saved_record_available"] is True
    assert set(changes["changed_fields"]) >= {"task", "owner", "type", "delivery"}
    assert changes["type_before"] == "Worker"
    assert changes["type_after"] == "Replacement"
    assert changes["owner_before"] is None
    assert changes["owner_after"] == "someone-else"
    assert changes["problem_statement_before"] is None
    assert changes["problem_statement_length_before"] is None
    assert changes["problem_statement_after"] == "New owner task instructions"
    assert changes["delivery_before"] is None
    assert changes["delivery_after"]["delivery_ref"] == "dr_" + "N" * 43
    # Ensure no prior-owner private values leak anywhere in the inspection response.
    dumped = json.dumps(inspection)
    assert "Prior owner private secret task" not in dumped
    assert ("dr_" + "P" * 43) not in dumped
    assert "usr_prior_owner_secret" not in dumped
    # F2: TeamLead path withholds prior owner's policy, requested_rules, requirements,
    # observed_requirements, readiness, and launch_attempt while keeping revision and refresh.
    assert inspection["policy"] is None
    assert inspection["requested_rules"] is None
    assert inspection["effective_rules"] is None
    assert inspection["requirements"] is None
    assert inspection["observed_requirements"] == []
    assert inspection["readiness"] is None
    assert inspection["launch_attempt"] is None

    # New owner saves using suggested_refresh -> succeeds at revision 2 and reconciles cleanly.
    refresh = inspection["suggested_refresh"]
    result = configure(
        lead,
        target_agent_type=refresh["target_agent_type"],
        expected_revision=refresh["expected_revision"],
        policy=None,
    )
    assert result["configured"] is True
    assert result["policy_revision"] == 2
    saved = binding(lead)
    assert saved.owner_canonical_user_id == "someone-else"
    assert saved.blocked_reason is None
    assert inspect_schedule_worker(lead, "job")["execution"]["status"] == "current"
    await ScheduleWorkerController(lead).reconcile()
    assert len(lead.starts) == 1


def test_f2_and_f7_cross_owner_worker_after_resave_and_launch_occurrence_redaction(
    lead, monkeypatch
):
    """F2 + F7: old-owner worker sees no new-owner policy/requirements after re-save, and prior-owner launch/occurrence stay redacted even after re-save."""
    import json
    from types import SimpleNamespace

    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.schedule_worker_v1 import (
        AgentLaunchState,
        AgentLaunchV1,
        ScheduleCapabilityRequirementV1,
        ScheduleCapabilityRequirementsV1,
        ScheduleOccurrenceV1,
        ScheduleWorkerPolicySpecV1,
        occurrence_identity,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity
    from tests.task_work_support import bind_task
    from tests.test_schedule_worker_service import owner_context

    store = lead.stores.schedule_store
    records = bindings(lead)
    lead.task_manager.add_task(
        Task(
            task_id="req_prev_owner",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Setup prior owner job",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context("usr_prev_owner_f2", team_id="team")),
        owner_person_id="usr_prev_owner_f2",
    )
    lead.task_manager.update_main_task_state(
        "req_prev_owner", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("req_prev_owner")
    sched = store.get_scheduled_message("job")
    sched.payload_meta.gateway_context.canonical_user_id = "usr_prev_owner_f2"
    sched.payload.problem_statement = "Old owner secret task"
    store.add(sched)
    configure(
        lead,
        capabilities=ScheduleCapabilityRequirementsV1(
            requirements=(
                ScheduleCapabilityRequirementV1(
                    capability_id="fn:prior_secret_tool",
                    operation="secret_op",
                ),
            )
        ),
    )

    # Seed a launch, launch_attempt, and occurrence owned by usr_prev_owner_f2.
    launch_repo = AgentLaunchRepository(lead.task_manager.storage_settings)
    prev_launch, _ = launch_repo.reserve(
        AgentLaunchV1(
            launch_id="launch_prev_owner_f7",
            agent_id="worker-prev-f7",
            team_id=lead.team_id,
            owner_canonical_user_id="usr_prev_owner_f2",
            named_agent_type="Worker",
            definition_digest="d" * 64,
            host_id="host:1:boot",
            source="schedule",
            schedule_id="job",
            lease_expires_at_utc=utc_now() + timedelta(minutes=5),
            state=AgentLaunchState.READY,
        ),
        LaunchCapacity.defaults(),
        join=False,
    )
    occ_id = occurrence_identity("job", sched.next_fire_at)
    records.record_attempt(
        occurrence_id=occ_id,
        schedule_id="job",
        team_id=lead.team_id,
        launch_id=prev_launch.launch_id,
        next_attempt_at=utc_now(),
        reason="worker_ready_but_occurrence_unclaimed",
        increment=True,
    )
    prev_occ = ScheduleOccurrenceV1(
        occurrence_id=occ_id,
        schedule_id="job",
        due_at=sched.next_fire_at,
        task_id="req_prev_owner",
        team_id=lead.team_id,
        owner_canonical_user_id="usr_prev_owner_f2",
        named_agent_type="Worker",
        execution_digest=binding(lead).execution_digest,
        agent_id="worker-prev-f7",
        claim_token="tok-prev",
        state="admitted",
        admitted_at_utc=utc_now(),
    )
    with records._connect() as conn:
        conn.execute(
            "INSERT INTO schedule_occurrences("
            "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
            "state,due_at,admitted_at,finished_at,payload_json"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                prev_occ.occurrence_id,
                prev_occ.schedule_id,
                prev_occ.task_id,
                prev_occ.team_id,
                prev_occ.owner_canonical_user_id,
                prev_occ.agent_id,
                "admitted",
                prev_occ.due_at,
                prev_occ.admitted_at_utc.isoformat(),
                None,
                prev_occ.model_dump_json(),
            ),
        )
        conn.commit()

    # Reassign schedule to new owner and inspect as new owner BEFORE re-save.
    reassigned = store.get_scheduled_message("job")
    reassigned.payload_meta.gateway_context.canonical_user_id = "usr_new_owner_f2"
    reassigned.payload.problem_statement = "New owner confidential task"
    store.add(reassigned)

    lead.task_manager.add_task(
        Task(
            task_id="req_new_owner_f2",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Inspect and resave as new owner",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context("usr_new_owner_f2", team_id="team")),
        owner_person_id="usr_new_owner_f2",
    )
    lead.task_manager.update_main_task_state(
        "req_new_owner_f2", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("req_new_owner_f2")

    before_resave = inspect_schedule_worker(lead, "job")
    assert before_resave["requirements"] is None
    assert before_resave["policy"] is None
    assert before_resave["readiness"] is None
    assert before_resave["launch"] is None
    assert before_resave["last_occurrence"] is None
    assert "fn:prior_secret_tool" not in json.dumps(before_resave)
    assert "usr_prev_owner_f2" not in json.dumps(before_resave)

    # New owner re-saves with their own policy and requirements.
    configure(
        lead,
        expected_revision=1,
        policy=ScheduleWorkerPolicySpecV1(rules={"claim_wait_seconds": 77}),
        capabilities=ScheduleCapabilityRequirementsV1(
            requirements=(
                ScheduleCapabilityRequirementV1(
                    capability_id="fn:new_owner_secret_tool",
                    operation="new_secret_op",
                ),
            )
        ),
    )

    # F2 + F7: even AFTER new-owner re-save (when binding owner == person_id), prior-owner
    # launch/attempt/last_occurrence stay redacted from the new owner.
    after_resave = inspect_schedule_worker(lead, "job")
    assert after_resave["launch"] is None
    assert after_resave["launch_attempt"] is None
    assert after_resave["last_occurrence"] is None
    assert "usr_prev_owner_f2" not in json.dumps(after_resave)
    assert "launch_prev_owner_f7" not in json.dumps(after_resave)

    # F2: old owner's still-running worker inspecting AFTER new-owner re-save gets minimal
    # owner-changed response with NONE of the new owner's policy/rules/requirements/readiness/revision.
    bind_task("req_prev_owner")
    worker = SimpleNamespace(
        **{
            **vars(lead),
            "id": "worker-prev-f7",
            "named_agent_type": "Worker",
            "is_team_lead": False,
        }
    )
    monkeypatch.setattr(records, "for_task", lambda task_id, team_id: prev_occ)
    worker_view = inspect_schedule_worker(worker, "job")
    assert worker_view["policy_revision"] == 0
    assert worker_view["block_reason"] == SCHEDULE_EXECUTION_CHANGED
    assert worker_view["execution"]["changes"]["owner_changed"] is True
    assert "policy" not in worker_view
    assert "requirements" not in worker_view
    assert "readiness" not in worker_view
    assert "launch_attempt" not in worker_view
    worker_dumped = json.dumps(worker_view)
    assert "fn:new_owner_secret_tool" not in worker_dumped
    assert "usr_new_owner_f2" not in worker_dumped
    assert "New owner confidential task" not in worker_dumped
    assert "claim_wait_seconds" not in worker_dumped


def test_f3_stale_leftover_execution_block_does_not_hide_active_blockers(lead):
    """F3: leftover SCHEDULE_EXECUTION_CHANGED yields to active eligibility/definition/readiness blockers."""
    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from custom_messages.contracts.schedule_worker_v1 import (
        ScheduleCapabilityRequirementV1,
        ScheduleCapabilityRequirementsV1,
    )

    configure(lead)
    records = bindings(lead)
    records.mark_blocked("job", lead.team_id, SCHEDULE_EXECUTION_CHANGED)

    # 1. Active capability readiness blocker (invalid catalog tool requirement) takes precedence.
    configure(
        lead,
        expected_revision=1,
        capabilities=ScheduleCapabilityRequirementsV1(
            requirements=(
                ScheduleCapabilityRequirementV1(
                    capability_id="builtin:removed_group",
                    operation="search",
                ),
            )
        ),
    )
    records.mark_blocked("job", lead.team_id, SCHEDULE_EXECUTION_CHANGED)
    blocked_readiness_view = inspect_schedule_worker(lead, "job")
    assert blocked_readiness_view["execution"]["status"] == "current"
    assert blocked_readiness_view["readiness"]["status"] == "blocked"
    assert "does not stop the next run" not in blocked_readiness_view["repair_instructions"]
    assert "readiness.checks" in blocked_readiness_view["repair_instructions"]

    # 2. Active unavailable-definition blocker takes precedence over stale execution block.
    saved_def = lead.definitions.pop("Worker")
    try:
        unavailable_view = inspect_schedule_worker(lead, "job")
        assert unavailable_view["execution"]["status"] == "current"
        assert "does not stop the next run" not in unavailable_view["repair_instructions"]
        assert "no longer registered" in unavailable_view["repair_instructions"]
    finally:
        lead.definitions["Worker"] = saved_def

    # 3. C19: expired worker policy takes precedence over stale execution block.
    configure(lead, expected_revision=2, capabilities=ScheduleCapabilityRequirementsV1())
    expired_binding = binding(lead).model_copy(
        update={
            "policy": binding(lead).policy.model_copy(
                update={"expires_at_utc": utc_now() - timedelta(minutes=5)}
            ),
            "blocked_reason": SCHEDULE_EXECUTION_CHANGED,
        }
    )
    with records._connect() as conn:
        conn.execute(
            "UPDATE schedule_worker_bindings SET payload_json=? WHERE schedule_id='job'",
            (expired_binding.model_dump_json(),),
        )
        conn.commit()
    expired_view = inspect_schedule_worker(lead, "job")
    assert expired_view["execution"]["status"] == "current"
    assert "does not stop the next run" not in expired_view["repair_instructions"]
    assert "expiry passed" in expired_view["repair_instructions"]


def test_c18_owner_change_resave_with_omitted_policy_and_capabilities_does_not_copy_prior_owner_settings(
    lead,
):
    """C18: after owner reassignment, prepare/authorize/configure(policy=None, capabilities=None) never copy or disclose prior-owner settings."""
    import json

    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from custom_agents.schedule_worker_service import ScheduleWorkerService
    from custom_agents.system_schedule_changes import configure_worker
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.schedule_worker_v1 import (
        ScheduleCapabilityRequirementV1,
        ScheduleCapabilityRequirementsV1,
        ScheduleWorkerPolicySpecV1,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from storage.schedule_change_types import WorkerConfigurationRequestV1
    from tests.task_work_support import bind_task
    from tests.test_schedule_worker_service import owner_context

    store = lead.stores.schedule_store
    records = bindings(lead)
    lead.task_manager.add_task(
        Task(
            task_id="req_prev_c18",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Setup prior owner settings",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context("usr_prev_c18", team_id="team")),
        owner_person_id="usr_prev_c18",
    )
    lead.task_manager.update_main_task_state(
        "req_prev_c18", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("req_prev_c18")
    sched = store.get_scheduled_message("job")
    sched.payload_meta.gateway_context.canonical_user_id = "usr_prev_c18"
    store.add(sched)

    # Prior owner saves a secret resource-constrained requirement (which blocks readiness),
    # a custom rule (claim_wait_seconds=77), and an observed capability.
    configure(
        lead,
        policy=ScheduleWorkerPolicySpecV1(rules={"claim_wait_seconds": 77}),
        capabilities=ScheduleCapabilityRequirementsV1(
            requirements=(
                ScheduleCapabilityRequirementV1(
                    capability_id="fn:prior_folder_tool",
                    operation="read",
                    resource_constraints={"path": "prior-secret-folder"},
                ),
            )
        ),
    )
    prior_binding = binding(lead).model_copy(
        update={
            "observed_capabilities": (
                ScheduleCapabilityRequirementV1(
                    capability_id="fn:prior_observed_secret",
                    operation="observe",
                ),
            )
        }
    )
    with records._connect() as conn:
        conn.execute(
            "UPDATE schedule_worker_bindings SET payload_json=? WHERE schedule_id='job'",
            (prior_binding.model_dump_json(),),
        )
        conn.commit()

    # Reassign schedule to a new owner.
    moved = store.get_scheduled_message("job")
    moved.payload_meta.gateway_context.canonical_user_id = "usr_new_c18"
    store.add(moved)

    lead.task_manager.add_task(
        Task(
            task_id="req_new_c18",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Inspect and re-save reassigned schedule",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context("usr_new_c18", team_id="team")),
        owner_person_id="usr_new_c18",
    )
    lead.task_manager.update_main_task_state(
        "req_new_c18", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("req_new_c18")

    # 1. prepare_scheduled_job_access ignores the prior owner's requirements.
    prep = ScheduleWorkerService(lead).prepare("job")
    assert prep["status"] == "provisional"
    assert prep["checks"] == []
    prep_dumped = json.dumps(prep)
    assert "prior-secret-folder" not in prep_dumped
    assert "fn:prior_folder_tool" not in prep_dumped
    assert "fn:prior_observed_secret" not in prep_dumped

    # 2. authorize_access refuses until the new owner saves their own binding.
    with pytest.raises(ValueError, match="schedule_worker_owner_changed_reconfigure_required"):
        ScheduleWorkerService(lead).authorize_access("job", expected_revision=1)

    # 3. Inspection hides prior settings and explains they are not carried over.
    inspection = inspect_schedule_worker(lead, "job")
    assert inspection["policy"] is None
    assert inspection["requirements"] is None
    assert inspection["observed_requirements"] == []
    assert "not carried over" in inspection["repair_instructions"]
    assert "leave worker_policy_json empty to keep" not in inspection["repair_instructions"]
    refresh = inspection["suggested_refresh"]
    assert refresh is not None

    # 4. Re-save with policy=None and capabilities=None (matching real tool empty strings)
    # uses defaults instead of copying prior owner's hidden policy/requirements/observed.
    resave = configure_worker(
        lead,
        WorkerConfigurationRequestV1(
            schedule_id="job",
            target_agent_type=refresh["target_agent_type"],
            expected_revision=refresh["expected_revision"],
            activate_schedule=True,
            policy=None,
            capabilities=None,
        ),
    )
    assert resave["configured"] is True
    assert resave["enabled"] is True
    assert resave["readiness"]["status"] == "provisional"
    assert resave["worker_policy"]["rules"] == {}
    assert resave["saved_requirements"]["requirements"] == []
    resave_dumped = json.dumps(resave)
    assert "prior-secret-folder" not in resave_dumped
    assert "fn:prior_folder_tool" not in resave_dumped
    assert "fn:prior_observed_secret" not in resave_dumped
    assert "claim_wait_seconds" not in resave_dumped

    saved = binding(lead)
    assert saved.owner_canonical_user_id == "usr_new_c18"
    assert saved.blocked_reason is None
    assert saved.policy.rules == {}
    assert saved.capabilities.requirements == ()
    assert saved.observed_capabilities == ()

    after_inspection = inspect_schedule_worker(lead, "job")
    after_dumped = json.dumps(after_inspection)
    assert after_inspection["execution"]["status"] == "current"
    assert after_inspection["requested_rules"] == {}
    assert after_inspection["effective_rules"]["claim_wait_seconds"] != 77
    assert "prior-secret-folder" not in after_dumped
    assert "fn:prior_folder_tool" not in after_dumped
    assert "fn:prior_observed_secret" not in after_dumped


def test_f7_inspect_schedule_worker_bounds_oversized_multibyte_execution_diff(lead):
    """F7: inspect_schedule_worker enforces the 16,384-char wire cap on non-ASCII/emoji diffs."""
    import json

    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from custom_messages.contracts.schedule_worker_v1 import EXECUTION_JSON_MAX_CHARS
    from tests.test_message_contract import body_schema_file, validator

    store = lead.stores.schedule_store
    sched = store.get_scheduled_message("job")
    sched.payload.problem_statement = "🚀" * 5000
    store.add(sched)
    configure(lead)

    edited = store.get_scheduled_message("job")
    edited.payload.problem_statement = "🔥" * 5000
    store.add(edited)

    inspection = inspect_schedule_worker(lead, "job")
    serialized = json.dumps(inspection["execution"])
    assert len(serialized) <= EXECUTION_JSON_MAX_CHARS
    assert "more characters not shown" in inspection["execution"]["changes"]["problem_statement_before"]
    assert "more characters not shown" in inspection["execution"]["changes"]["problem_statement_after"]
    validator(body_schema_file("schedules.inspect_worker.reply")).validate(
        {
            "outcome": "ok",
            "schedule_id": "job",
            "seen_version": "a" * 64,
            "management_class": "user",
            "worker_configuration_supported": True,
            "policy_revision": 1,
            "automation_enabled": True,
            "schedule_enabled": True,
            "execution_json": serialized,
            "repair_instructions": {
                "type": "inline",
                "text": inspection["repair_instructions"],
            },
        }
    )


@pytest.mark.asyncio
async def test_f5_and_f6_local_schedule_runtime_loop_retries_pr411_conversion_across_errors_and_pending_retarget(
    lead, monkeypatch
):
    """F5 + F6: local_schedule_runtime_loop converts PR #411 bindings, retrying transient errors and pending retargets until clean."""
    from access_control.schedule_execution_identity import (
        pr411_empty_referenced_conversations_digest,
    )
    from custom_agents.schedule_worker_controller import local_schedule_runtime_loop

    store = lead.stores.schedule_store
    records = bindings(lead)
    configure(lead, activate_schedule=True)

    # Queue a pending retarget behind a live claim and set the binding's digest to PR #411.
    claim = store.claim_next_due(
        claimer_agent_id="worker-active",
        claimer_named_agent_type="Worker",
        claimer_team_id=lead.team_id,
    )
    assert claim is not None
    assert configure(lead, target_agent_type="Replacement", expected_revision=1)["pending_current_claim"]

    pending_candidate = records.get_pending_schedule("job", lead.team_id)
    assert pending_candidate is not None
    saved = binding(lead)
    pr411_digest = pr411_empty_referenced_conversations_digest(
        pending_candidate, saved.definition_digest
    )
    assert pr411_digest is not None
    with records._connect() as conn:
        conn.execute(
            "UPDATE schedule_worker_bindings SET payload_json=? WHERE schedule_id='job'",
            (
                saved.model_copy(
                    update={
                        "execution_digest": pr411_digest,
                        "blocked_reason": SCHEDULE_EXECUTION_CHANGED,
                    }
                ).model_dump_json(),
            ),
        )
        conn.execute("DELETE FROM schedule_worker_execution_records")
        conn.commit()

    lead.get_exit_event = lambda: lead.should_exit
    ticks = 0
    list_calls = 0
    original_list = records.list_bindings

    def list_bindings_with_tick1_error(team_id: str):
        nonlocal list_calls
        list_calls += 1
        if list_calls == 1:
            raise RuntimeError("transient startup db lock")
        return original_list(team_id)

    monkeypatch.setattr(records, "list_bindings", list_bindings_with_tick1_error)

    async def fake_reconcile_schedule_workers(_agent):
        return None

    async def fake_reconcile_worker_pools(_agent):
        return None

    monkeypatch.setattr(
        "custom_agents.schedule_worker_controller.reconcile_schedule_workers",
        fake_reconcile_schedule_workers,
    )
    monkeypatch.setattr(
        "custom_agents.worker_pool_controller.reconcile_worker_pools",
        fake_reconcile_worker_pools,
    )

    async def fake_sleep(_delay: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 2:
            # Release the live claim between tick 2 (pending) and tick 3 (apply_pending + convert).
            assert store.release_claim(
                "job",
                claim_token=str(claim["claim_token"]),
                claimer_agent_id="worker-active",
            )
        if ticks >= 4:
            lead.should_exit.set()

    import asyncio

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await asyncio.wait_for(local_schedule_runtime_loop(lead), timeout=10.0)

    # Tick 1 errored in list_bindings, tick 2 ran full scan and saw pending retarget,
    # tick 3 retried only the pending schedule_id without re-calling list_bindings,
    # and tick 4 did not run conversion at all.
    assert ticks == 4
    assert list_calls == 2
    converted = binding(lead)
    current_sched = store.get_scheduled_message("job")
    assert current_sched.claim_named_agent_type == "Replacement"
    assert converted.execution_digest == execution_digest(
        current_sched, converted.definition_digest
    )
    assert converted.blocked_reason is None
    assert records.get_execution_record("job", lead.team_id) is not None


@pytest.mark.asyncio
async def test_c19_pr411_single_binding_failure_retries_only_unresolved_and_logs_traceback_once(
    lead, caplog, monkeypatch
):
    """C19: transient single-binding read failure retries and converts on next tick; permanent failures log traceback once and do not re-read healthy bindings."""
    import asyncio

    from access_control.schedule_execution_identity import (
        pr411_empty_referenced_conversations_digest,
    )
    from custom_agents.schedule_worker_controller import local_schedule_runtime_loop
    from custom_agents.system_schedule_changes import configure_worker
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.contracts.schedule_worker_v1 import ScheduleWorkerPolicySpecV1
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ScheduleManagementClass
    from storage.schedule_change_types import WorkerConfigurationRequestV1

    store = lead.stores.schedule_store
    records = bindings(lead)
    configure(lead, activate_schedule=True)

    for sid, stmt in (
        ("job_flaky", "Flaky schedule"),
        ("job_perm_broken", "Permanently unreadable schedule"),
    ):
        store.add(
            ScheduledMessage(
                schedule_id=sid,
                management_class=ScheduleManagementClass.USER,
                payload=Task(task_type=MessageMetaType.REQUEST, problem_statement=stmt),
                payload_meta=MessageMeta(
                    gateway_context=GatewayContext(canonical_user_id="owner")
                ),
                claim_team_id=lead.team_id,
                claim_named_agent_type="Worker",
                interval_ms=60_000,
                enabled=False,
                next_fire_at=(utc_now() - timedelta(minutes=2)).isoformat(),
            )
        )
        configure_worker(
            lead,
            WorkerConfigurationRequestV1(
                schedule_id=sid,
                target_agent_type="Worker",
                expected_revision=0,
                activate_schedule=True,
                policy=ScheduleWorkerPolicySpecV1(),
            ),
        )

    # Put both 'job' and 'job_flaky' into PR #411 digest state.
    for sid in ("job", "job_flaky"):
        sched = store.get_scheduled_message(sid)
        saved = binding(lead, sid)
        pr411_digest = pr411_empty_referenced_conversations_digest(
            sched, saved.definition_digest
        )
        assert pr411_digest is not None
        with records._connect() as conn:
            conn.execute(
                "UPDATE schedule_worker_bindings SET payload_json=? WHERE schedule_id=?",
                (
                    saved.model_copy(
                        update={
                            "execution_digest": pr411_digest,
                            "blocked_reason": SCHEDULE_EXECUTION_CHANGED,
                        }
                    ).model_dump_json(),
                    sid,
                ),
            )
            conn.commit()
    with records._connect() as conn:
        conn.execute("DELETE FROM schedule_worker_execution_records")
        conn.commit()

    list_calls = 0
    original_list = records.list_bindings

    def counted_list(team_id: str):
        nonlocal list_calls
        list_calls += 1
        return original_list(team_id)

    monkeypatch.setattr(records, "list_bindings", counted_list)

    # Track calls made during conversion vs the rest of the loop by counting
    # convert_pr411_binding / get_scheduled_message calls per schedule.
    original_get = store.get_scheduled_message
    flaky_attempts = 0
    conversion_get_counts: dict[str, int] = {}
    in_conversion = False
    from access_control import schedule_execution_identity as exec_mod

    orig_pass = exec_mod.convert_pr411_empty_referenced_conversations_pass

    def wrapped_pass(*args, **kwargs):
        nonlocal in_conversion
        in_conversion = True
        try:
            return orig_pass(*args, **kwargs)
        finally:
            in_conversion = False

    monkeypatch.setattr(
        "custom_agents.schedule_worker_controller.convert_pr411_empty_referenced_conversations_pass",
        wrapped_pass,
    )

    def flaky_get(schedule_id: str):
        nonlocal flaky_attempts
        if in_conversion:
            conversion_get_counts[schedule_id] = conversion_get_counts.get(schedule_id, 0) + 1
            if schedule_id == "job_flaky":
                flaky_attempts += 1
                if flaky_attempts == 1:
                    raise RuntimeError("transient single-binding read error")
            if schedule_id == "job_perm_broken":
                raise RuntimeError("permanently unreadable schedule row")
        return original_get(schedule_id)

    monkeypatch.setattr(store, "get_scheduled_message", flaky_get)

    async def fake_reconcile_schedule_workers(_agent):
        return None

    async def fake_reconcile_worker_pools(_agent):
        return None

    monkeypatch.setattr(
        "custom_agents.schedule_worker_controller.reconcile_schedule_workers",
        fake_reconcile_schedule_workers,
    )
    monkeypatch.setattr(
        "custom_agents.worker_pool_controller.reconcile_worker_pools",
        fake_reconcile_worker_pools,
    )

    lead.get_exit_event = lambda: lead.should_exit
    ticks = 0

    async def fake_sleep(_delay: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks >= 4:
            lead.should_exit.set()

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    with caplog.at_level(logging.DEBUG, logger="access_control.schedule_execution_identity"):
        await asyncio.wait_for(local_schedule_runtime_loop(lead), timeout=10.0)

    assert ticks == 4
    # Initial full scan ran once; retries never called list_bindings or re-read healthy 'job'.
    assert list_calls == 1
    assert conversion_get_counts["job"] == 1
    # 'job_flaky' failed on tick 1 and converted cleanly on tick 2 (not re-read on ticks 3-4).
    assert conversion_get_counts["job_flaky"] == 2
    assert binding(lead, "job").blocked_reason is None
    assert binding(lead, "job_flaky").blocked_reason is None
    assert binding(lead, "job_flaky").execution_digest == execution_digest(
        original_get("job_flaky"), binding(lead, "job_flaky").definition_digest
    )
    # 'job_perm_broken' was retried each tick, but its full traceback was logged ONLY once.
    assert conversion_get_counts["job_perm_broken"] == 4
    perm_error_records = [
        rec
        for rec in caplog.records
        if rec.levelno >= logging.ERROR
        and "event=schedule_worker_pr411_digest_conversion_failed" in rec.getMessage()
        and "schedule_id=job_perm_broken" in rec.getMessage()
    ]
    assert len(perm_error_records) == 1
    assert perm_error_records[0].exc_info is not None


def test_pending_retarget_behind_active_claim_does_not_false_flag_execution_changed(lead):
    """In-flight retarget waiting behind a live claim keeps execution.status == 'current'."""
    from custom_agents.schedule_worker_inspection import inspect_schedule_worker

    configure(lead, activate_schedule=True)
    store = lead.stores.schedule_store
    claim = store.claim_next_due(
        claimer_agent_id="worker-1",
        claimer_named_agent_type="Worker",
        claimer_team_id=lead.team_id,
    )
    assert claim is not None
    result = configure(lead, target_agent_type="Replacement", expected_revision=1)
    assert result["pending_current_claim"] is True

    inspection = inspect_schedule_worker(lead, "job")
    assert inspection["execution"]["status"] == "current"
    assert inspection["execution"]["changes"]["requires_review"] is False


def test_pending_retarget_followed_by_owner_change_does_not_leak_prior_owner(lead):
    """C16(2): queued retarget from old owner never leaks old owner/delivery_ref to new owner."""
    import json

    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from tests.task_work_support import bind_task
    from tests.test_schedule_worker_service import owner_context

    store = lead.stores.schedule_store
    lead.task_manager.add_task(
        Task(
            task_id="req_old_pending",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Configure with prior owner",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context("usr_old_pending", team_id="team")),
        owner_person_id="usr_old_pending",
    )
    lead.task_manager.update_main_task_state(
        "req_old_pending", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("req_old_pending")
    sched = store.get_scheduled_message("job")
    sched.payload_meta.gateway_context.canonical_user_id = "usr_old_pending"
    sched.payload_meta.gateway_context.delivery_ref = "dr_" + "O" * 43
    sched.payload.problem_statement = "Old owner secret pending text"
    store.add(sched)
    configure(lead, activate_schedule=True)

    claim = store.claim_next_due(
        claimer_agent_id="worker-1",
        claimer_named_agent_type="Worker",
        claimer_team_id=lead.team_id,
    )
    assert claim is not None
    assert configure(lead, target_agent_type="Replacement", expected_revision=1)["pending_current_claim"]

    # Owner changes while the pending retarget is still queued.
    reassigned = store.get_scheduled_message("job")
    reassigned.payload_meta.gateway_context.canonical_user_id = "usr_new_pending"
    reassigned.payload_meta.gateway_context.delivery_ref = "dr_" + "M" * 43
    reassigned.payload.problem_statement = "New owner text"
    store.add(reassigned)

    lead.task_manager.add_task(
        Task(
            task_id="req_new_pending",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Inspect as new owner",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context("usr_new_pending", team_id="team")),
        owner_person_id="usr_new_pending",
    )
    lead.task_manager.update_main_task_state(
        "req_new_pending", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("req_new_pending")

    inspection = inspect_schedule_worker(lead, "job")
    changes = inspection["execution"]["changes"]
    assert inspection["execution"]["status"] == "changed"
    assert changes["owner_changed"] is True
    assert changes["owner_after"] == "usr_new_pending"
    assert changes["delivery_after"]["delivery_ref"] == "dr_" + "M" * 43
    assert changes["owner_before"] is None
    assert changes["delivery_before"] is None
    dumped = json.dumps(inspection)
    assert "usr_old_pending" not in dumped
    assert ("dr_" + "O" * 43) not in dumped
    assert "Old owner secret pending text" not in dumped


def test_worker_custody_inspection_after_owner_reassignment_withholds_new_owner_details(
    lead, monkeypatch
):
    """C16(1): a worker holding a previous owner's occurrence sees no new-owner details."""
    import json
    from types import SimpleNamespace

    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1

    store = lead.stores.schedule_store
    configure(lead)
    reassigned = store.get_scheduled_message("job")
    reassigned.payload_meta.gateway_context.canonical_user_id = "usr_new_secret_owner"
    reassigned.payload_meta.gateway_context.delivery_ref = "dr_" + "Z" * 43
    reassigned.payload.problem_statement = "New owner confidential instructions"
    store.add(reassigned)

    # Simulate a worker still running an occurrence owned by the previous owner ("owner").
    worker = SimpleNamespace(
        **{
            **vars(lead),
            "id": "worker-old-1",
            "named_agent_type": "Worker",
            "is_team_lead": False,
        }
    )
    occ = ScheduleOccurrenceV1(
        occurrence_id="occ_old_owner",
        schedule_id="job",
        due_at=reassigned.next_fire_at,
        task_id="request",
        team_id=lead.team_id,
        owner_canonical_user_id="owner",
        named_agent_type="Worker",
        execution_digest="a" * 64,
        agent_id="worker-old-1",
        claim_token="claim-1",
        state="admitted",
    )
    monkeypatch.setattr(store.worker_records, "for_task", lambda task_id, team_id: occ)

    inspection = inspect_schedule_worker(worker, "job")
    assert inspection["execution"] == {
        "status": "changed",
        "recorded_at_utc": None,
        "changes": {
            "requires_review": True,
            "saved_record_available": False,
            "owner_changed": True,
            "changed_fields": ["owner"],
        },
    }
    dumped = json.dumps(inspection)
    assert "usr_new_secret_owner" not in dumped
    assert "New owner confidential instructions" not in dumped
    assert ("dr_" + "Z" * 43) not in dumped


def test_combined_definition_and_execution_change_guidance_names_both(lead):
    """C17: when both team definition and task change, repair_instructions points at both diffs."""
    from custom_agents.schedule_worker_inspection import inspect_schedule_worker
    from tests.test_schedule_worker_service import edit_declared

    configure(lead)
    edit_declared(lead, "Worker", own_prompt="Updated team worker prompt.")
    schedule = lead.stores.schedule_store.get_scheduled_message("job")
    schedule.payload.problem_statement = "Updated scheduled task instructions."
    lead.stores.schedule_store.add(schedule)

    inspection = inspect_schedule_worker(lead, "job")
    assert inspection["definition"]["status"] == "changed"
    assert inspection["execution"]["status"] == "changed"
    assert "definition.changes" in inspection["repair_instructions"]
    assert "execution.changes" in inspection["repair_instructions"]
    assert "accepts both" in inspection["repair_instructions"]
    assert inspection["suggested_refresh"] is not None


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

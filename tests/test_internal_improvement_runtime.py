import logging
from types import SimpleNamespace
from custom_agents.task_operation_runtime import TaskOperationRuntime

import pytest

from custom_messages.contracts.runtime_v1 import (
    INTERNAL_IMPROVEMENT_AGENT_TYPE,
    TEAM_ARCHITECT_AGENT_TYPE,
)
from custom_agents.internal_improvement_runtime import (
    INTERNAL_IMPROVEMENT_DELIVERY_MODE,
    build_internal_improvement_schedule,
    enqueue_internal_improvement_job,
    ensure_internal_improvement_schedule_for_manager,
    internal_improvement_schedule_id,
    prepare_internal_improvement_schedule_for_manager,
)
from custom_agents.manager_bootstrap_runtime import run_manager_bootstrap
from custom_agents.schedule_store import (
    ScheduleStore,
    owner_canonical_user_id_for_schedule,
)
from custom_agents.schedule_management import (
    ScheduleMutationAuthorityMode,
    ScheduleMutationOperation,
    build_schedule_mutation_permit,
)
from custom_messages.enums import RequesterType
from access_control.task_identity import ScheduleRunLookup, resolve_task_identity
from custom_messages.wire.authority_bindings import SCHEDULER_ISSUER_ROLE
from tests.broker_access_support import forget_task_context_keys
from tests.scheduled_run_support import bind_test_scheduler


@pytest.fixture
def scheduler_key(monkeypatch):
    yield
    forget_task_context_keys()


class _Wake:
    def __init__(self) -> None:
        self.was_set = False

    def set(self) -> None:
        self.was_set = True


class _Comms:
    def __init__(self) -> None:
        self.sent = []

    async def send_message(self, *, message, routing_key, **kwargs) -> None:
        self.sent.append((message, routing_key, kwargs))


class _Worker:
    named_agent_type = INTERNAL_IMPROVEMENT_AGENT_TYPE
    team_id = "team_internal"

    def __init__(self, agent_id: str, interval_seconds: float = 21600) -> None:
        self.id = agent_id
        self.name = f"worker-{agent_id}"
        self.schedule_maintenance = {
            "internal_improvement_review_interval_seconds": interval_seconds,
        }
        self.team_comms = _Comms()
        self._logger = logging.getLogger(f"test.internal.worker.{agent_id}")


class _Manager:
    id = "manager_1"
    name = "manager"
    team_id = "team_internal"
    named_agent_type = TEAM_ARCHITECT_AGENT_TYPE
    is_team_lead = True
    default_request_timezone = "America/Chicago"

    def __init__(self, db_path=None, interval_seconds: float = 21600) -> None:
        self.task_manager = SimpleNamespace(operations_runtime=TaskOperationRuntime())
        self.schedule_maintenance = {
            "internal_improvement_review_interval_seconds": interval_seconds,
        }
        self.bootstrap_config = {
            "instance_name": "nova",
            "canonical_user_id": "user_123",
            "timezone": "America/Chicago",
        }
        self._logger = logging.getLogger("test.internal.manager")
        self._schedule_store = ScheduleStore(db_path=str(db_path)) if db_path else None
        self._scheduler_wake = _Wake()
        self._conversation_store = None
        self.team_comms = _Comms()
        self.named_agent_type_queue_map = {
            INTERNAL_IMPROVEMENT_AGENT_TYPE: f"{self.team_id}_{INTERNAL_IMPROVEMENT_AGENT_TYPE}"
        }
        self.availability_requests = []
        self.availability_result = True

    async def _probe_live_named_agent_type(
        self,
        named_agent_type,
    ):
        self.availability_requests.append(named_agent_type)
        return SimpleNamespace() if self.availability_result else None


def test_schedule_builder_uses_stable_team_singleton_and_configured_interval() -> None:
    first = build_internal_improvement_schedule(
        _Worker("worker_a", interval_seconds=30)
    )
    second = build_internal_improvement_schedule(
        _Worker("worker_b", interval_seconds=30)
    )

    assert first is not None
    assert second is not None
    assert (
        first.schedule_id
        == second.schedule_id
        == internal_improvement_schedule_id("team_internal")
    )
    assert first.schedule_id.startswith("int_imp_review_")
    assert first.payload.task_id.startswith("int_imp_launch_")
    assert first.install_mode == "ensure"
    assert first.interval_ms == 30_000
    assert first.repeat_count is None
    assert first.schedule_memory is not None
    assert first.schedule_memory.policy.notify == "never"


@pytest.mark.asyncio
async def test_multiple_manager_bootstraps_share_one_schedule_and_preserve_operator_state(
    tmp_path,
) -> None:
    manager = _Manager(tmp_path / "schedules.db", interval_seconds=60)
    expected_id = internal_improvement_schedule_id(manager.team_id)

    assert ensure_internal_improvement_schedule_for_manager(manager) is True
    original = manager._schedule_store.get_scheduled_message(expected_id)
    assert original is not None
    original_next_fire_at = original.next_fire_at
    disabled = original.model_copy(deep=True)
    disabled.enabled = False
    disable_permit = build_schedule_mutation_permit(
        schedule=original,
        operation=ScheduleMutationOperation.DISABLE,
        authority_mode=ScheduleMutationAuthorityMode.AUTHENTICATED_GATEWAY_USER,
        actor_principal_id="user_123",
        owner_canonical_user_id="user_123",
        team_id=manager.team_id,
        candidate=disabled,
    )
    assert manager._schedule_store.set_enabled(
        expected_id,
        False,
        system_mutation_permit=disable_permit,
    )
    paused_until = "2026-07-20T12:00:00+00:00"
    disabled = manager._schedule_store.get_scheduled_message(expected_id)
    assert disabled is not None
    paused = disabled.model_copy(deep=True)
    paused.paused_until = paused_until
    pause_permit = build_schedule_mutation_permit(
        schedule=disabled,
        operation=ScheduleMutationOperation.PAUSE,
        authority_mode=ScheduleMutationAuthorityMode.AUTHENTICATED_GATEWAY_USER,
        actor_principal_id="user_123",
        owner_canonical_user_id="user_123",
        team_id=manager.team_id,
        candidate=paused,
    )
    assert manager._schedule_store.set_paused_until(
        expected_id,
        paused_until,
        system_mutation_permit=pause_permit,
    )

    # Second startup with a different interval preserves the operator-paused/disabled row.
    manager.schedule_maintenance["internal_improvement_review_interval_seconds"] = 5
    assert ensure_internal_improvement_schedule_for_manager(manager) is False

    rows = manager._schedule_store.get_all()
    restored = manager._schedule_store.get_scheduled_message(expected_id)
    assert len(rows) == 1
    assert restored is not None
    assert restored.interval_ms == 60_000
    assert restored.next_fire_at == original_next_fire_at
    assert restored.enabled is False
    assert restored.paused_until == "2026-07-20T12:00:00+00:00"
    assert restored.claim_team_id == manager.team_id
    assert restored.claim_named_agent_type == TEAM_ARCHITECT_AGENT_TYPE
    assert owner_canonical_user_id_for_schedule(restored) == "user_123"
    assert restored.payload_meta is not None
    assert restored.payload_meta.gateway_context is not None
    assert (
        restored.payload_meta.gateway_context.delivery_mode
        == INTERNAL_IMPROVEMENT_DELIVERY_MODE
    )
    assert manager._scheduler_wake.was_set is True


def test_run_manager_bootstrap_installs_internal_improvement_schedule_even_without_bootstrap_config(
    tmp_path,
) -> None:
    """C01: run_manager_bootstrap ensures the schedule before bootstrap_config/owner early returns."""

    manager = _Manager(tmp_path / "schedules.db", interval_seconds=120)
    manager.bootstrap_config = {}
    manager._schedule_store = None
    store = ScheduleStore(db_path=str(tmp_path / "schedules.db"))
    manager._ensure_schedule_store = lambda: store

    run_manager_bootstrap(manager)

    saved = store.get_scheduled_message(internal_improvement_schedule_id(manager.team_id))
    assert saved is not None
    assert saved.interval_ms == 120_000
    assert manager._scheduler_wake.was_set is True


def test_run_manager_bootstrap_skips_internal_improvement_schedule_cleanly_without_store(
    caplog,
) -> None:
    """C01: minimal manager stubs without a schedule store return cleanly without raising."""

    manager = _Manager(db_path=None, interval_seconds=120)
    manager.bootstrap_config = {}

    with caplog.at_level(logging.WARNING):
        run_manager_bootstrap(manager)

    assert "event=internal_improvement_schedule_store_missing" in caplog.text


def test_manager_rejects_non_singleton_internal_schedule() -> None:
    manager = _Manager()
    schedule = build_internal_improvement_schedule(_Worker("worker_invalid"))
    assert schedule is not None
    schedule.schedule_id = "attacker_selected_id"

    assert prepare_internal_improvement_schedule_for_manager(manager, schedule) is None


@pytest.mark.asyncio
async def test_due_schedule_ensures_worker_and_dispatches_stable_occurrence(tmp_path, monkeypatch) -> None:
    manager = _Manager(tmp_path / "schedules.db")
    schedule = build_internal_improvement_schedule(_Worker("worker_dispatch"))
    assert schedule is not None
    schedule = prepare_internal_improvement_schedule_for_manager(manager, schedule)
    assert schedule is not None
    schedule.next_fire_at = "2026-07-15T12:00:00+00:00"
    manager._schedule_store.add(schedule)
    sched = bind_test_scheduler(monkeypatch, store=manager._schedule_store, team_id=manager.team_id)
    sched.scheduler.renew_permits()

    assert (
        await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule)
        is True
    )
    assert (
        await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule)
        is True
    )

    assert len(manager.availability_requests) == 2
    assert all(
        item == INTERNAL_IMPROVEMENT_AGENT_TYPE
        for item in manager.availability_requests
    )
    assert len(manager.team_comms.sent) == 2
    first_envelope = manager.team_comms.sent[0][0]
    second_envelope = manager.team_comms.sent[1][0]
    assert first_envelope.msg_content.task_id == second_envelope.msg_content.task_id
    assert first_envelope.msg_content.task_id.startswith("int_imp_")
    assert (
        first_envelope.msg_meta.msg_correlation_id == first_envelope.msg_content.task_id
    )
    assert (
        first_envelope.msg_header.idempotency_key
        == second_envelope.msg_header.idempotency_key
    )
    assert (
        first_envelope.msg_meta.to_named_agent_type == INTERNAL_IMPROVEMENT_AGENT_TYPE
    )
    assert first_envelope.msg_meta.requester_type == RequesterType.TIMER_REQUESTER
    assert (
        first_envelope.msg_meta.gateway_context.scheduled_job_id == schedule.schedule_id
    )
    # The run is system work: it names no person (the schedule still records
    # the first user, whom a worker launch names).
    assert first_envelope.msg_meta.gateway_context.canonical_user_id is None
    assert owner_canonical_user_id_for_schedule(schedule) == "user_123"
    assert "record_scheduled_run" in first_envelope.msg_content.problem_statement
    # Trusted scratch cleanup runs first and its outcome is part of the run's
    # instructions (this fake manager has no instance folders, so it says so).
    assert "Scratch cleanup did not run" in first_envelope.msg_content.problem_statement
    assert "inspect_memory_review_cleanup" in first_envelope.msg_content.problem_statement
    assert "maintain_memory_review_jobs" in first_envelope.msg_content.problem_statement
    assert (
        "suppress_outbound_dispatch=true"
        in first_envelope.msg_content.problem_statement
    )


@pytest.mark.asyncio
async def test_due_schedule_remains_pending_when_worker_cannot_be_started(monkeypatch) -> None:
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.AgentInstantiationService",
        lambda agent: SimpleNamespace(default_idle_ttl=lambda name: 600, launch=lambda **kwargs: SimpleNamespace(status="denied", reason="not_allowed")),
    )
    manager = _Manager()
    manager.availability_result = False
    schedule = build_internal_improvement_schedule(_Worker("worker_missing"))
    assert schedule is not None
    schedule = prepare_internal_improvement_schedule_for_manager(manager, schedule)
    assert schedule is not None

    assert (
        await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule)
        is False
    )
    assert manager.team_comms.sent == []


@pytest.mark.asyncio
async def test_trusted_cleanups_run_once_per_occurrence_even_when_the_worker_cannot_start(tmp_path, monkeypatch) -> None:
    """The scheduler retries an occurrence whose worker did not start every 30 seconds; clean up once."""

    from custom_agents import internal_improvement_runtime as runtime

    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.AgentInstantiationService",
        lambda agent: SimpleNamespace(default_idle_ttl=lambda name: 600, launch=lambda **kwargs: SimpleNamespace(status="denied", reason="not_allowed")),
    )
    ran: list[str] = []

    async def scratch(agent, schedule_id):
        ran.append("scratch")
        return "scratch sentence"

    async def outputs(agent, schedule_id):
        ran.append("outputs")
        return "outputs sentence"

    monkeypatch.setattr(runtime, "prune_scratch_for_maintenance", scratch)
    monkeypatch.setattr(runtime, "remove_old_outputs_for_maintenance", outputs)
    manager = _Manager(tmp_path / "schedules.db")
    manager.availability_result = False
    schedule = prepare_internal_improvement_schedule_for_manager(
        manager, build_internal_improvement_schedule(_Worker("worker_missing"))
    )
    schedule.next_fire_at = "2026-10-28T06:00:00+00:00"
    manager._schedule_store.add(schedule)
    sched = bind_test_scheduler(monkeypatch, store=manager._schedule_store, team_id=manager.team_id)
    sched.scheduler.renew_permits()

    assert await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule) is False
    assert await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule) is False
    assert ran == ["scratch", "outputs"]
    assert manager.team_comms.sent == []

    # The next occurrence cleans up again, and its dispatch carries the sentences.
    manager.availability_result = True
    schedule.next_fire_at = "2026-10-28T12:00:00+00:00"
    assert await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule) is True
    assert ran == ["scratch", "outputs", "scratch", "outputs"]
    problem = manager.team_comms.sent[0][0].msg_content.problem_statement
    assert "scratch sentence" in problem and "outputs sentence" in problem


def _due_maintenance_schedule(manager):
    schedule = build_internal_improvement_schedule(_Worker("worker_signed"))
    assert schedule is not None
    schedule = prepare_internal_improvement_schedule_for_manager(manager, schedule)
    assert schedule is not None
    schedule.next_fire_at = "2026-09-25T12:00:00+00:00"
    return schedule


@pytest.mark.asyncio
async def test_a_maintenance_run_is_signed_by_the_scheduler_as_work_for_no_person(tmp_path, monkeypatch, scheduler_key) -> None:
    manager = _Manager(tmp_path / "schedules.db")
    schedule = _due_maintenance_schedule(manager)
    manager._schedule_store.add(schedule)
    sched = bind_test_scheduler(monkeypatch, store=manager._schedule_store, team_id=manager.team_id)
    sched.scheduler.renew_permits()

    assert await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule) is True

    from storage.config import resolve_storage_settings

    gateway_context = manager.team_comms.sent[0][0].msg_meta.gateway_context
    lookup = ScheduleRunLookup.from_storage(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "schedules.db")}})
    )
    context = resolve_task_identity(
        verifier=sched.verifier,
        team_id=manager.team_id,
        task_context=gateway_context.task_context,
        schedule_run=gateway_context.schedule_run,
        schedule_runs=lookup,
    )
    assert context.issuer == SCHEDULER_ISSUER_ROLE
    assert context.person_id is None and context.person_roles == ()
    # The context names the schedule, so the run may record that schedule's run.
    assert context.schedule_id == schedule.schedule_id
    # No part of the run names a person it does not work for.
    assert gateway_context.canonical_user_id is None


@pytest.mark.asyncio
async def test_without_a_scheduler_key_the_run_is_unsigned_and_the_log_says_why(tmp_path, monkeypatch, caplog) -> None:
    forget_task_context_keys()
    manager = _Manager(tmp_path / "schedules.db")
    schedule = _due_maintenance_schedule(manager)
    manager._schedule_store.add(schedule)

    with caplog.at_level(logging.WARNING):
        assert await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule) is False

    assert manager.team_comms.sent == []
    assert "event=system_work_run_unsigned" in caplog.text
    assert schedule.schedule_id in caplog.text
    forget_task_context_keys()


@pytest.mark.asyncio
async def test_maintenance_cleans_disabled_context_dumps_expired_skill_staging_and_finished_import_reviews(
    tmp_path, monkeypatch, caplog
) -> None:
    import json
    import os
    from datetime import datetime, timedelta, timezone

    from runtime_settings.instance_layout import InstanceLayout

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    now = datetime.now(timezone.utc)
    old_dump_ts = (now - timedelta(days=20)).timestamp()
    old_import_ts = (now - timedelta(days=45)).timestamp()

    # 1. Context dumps older than 14 days while agent.debug.context_dump.enabled is False.
    old_dump = layout.diagnostics_dir / "context_dumps" / "task_old" / "20261101T000000Z_post_c1"
    old_dump.mkdir(parents=True)
    (old_dump / "post_metadata.json").write_text("{}", encoding="utf-8")
    os.utime(old_dump / "post_metadata.json", (old_dump_ts, old_dump_ts))
    os.utime(old_dump, (old_dump_ts, old_dump_ts))
    recent_dump = layout.diagnostics_dir / "context_dumps" / "task_new" / "20261130T000000Z_post_c2"
    recent_dump.mkdir(parents=True)
    (recent_dump / "post_metadata.json").write_text("{}", encoding="utf-8")

    # 2. Expired never-applied skill staging (>7 days) vs active plan.
    skill_root = layout.skill_installation_dir
    for sub in ("plans", "quarantine", "reports", "receipts"):
        (skill_root / sub).mkdir(parents=True)
    expired_id = "skill_install_123456789abc"
    (skill_root / "plans" / f"{expired_id}.json").write_text(
        json.dumps({"change_id": expired_id, "expires_at_utc": (now - timedelta(days=10)).isoformat()}),
        encoding="utf-8",
    )
    (skill_root / "quarantine" / expired_id).mkdir()
    (skill_root / "quarantine" / expired_id / "SKILL.md").write_text("stale", encoding="utf-8")
    active_id = "skill_install_abcdef123456"
    (skill_root / "plans" / f"{active_id}.json").write_text(
        json.dumps({"change_id": active_id, "expires_at_utc": (now + timedelta(hours=12)).isoformat()}),
        encoding="utf-8",
    )

    # 3. Finished team-import review (>30 days after receipt).
    layout.team_import_dir.mkdir(parents=True, exist_ok=True)
    layout.team_import_receipt_path.write_text('{"source_mac": "abc"}', encoding="utf-8")
    os.utime(layout.team_import_receipt_path, (old_import_ts, old_import_ts))
    old_review = layout.team_import_review_dir / "mac_done_1"
    old_review.mkdir(parents=True)
    (old_review / "review.json").write_text('{"schema_version": 1}', encoding="utf-8")
    os.utime(old_review / "review.json", (old_import_ts, old_import_ts))
    os.utime(old_review, (old_import_ts, old_import_ts))

    manager = _Manager(layout.dbs_dir / "schedules.db")
    manager.instance_root = str(layout.root)
    manager.workspace_dir = str(layout.workspaces_dir)
    manager.debug = {"context_dump": {"enabled": False, "retention_days": 14}}
    schedule = _due_maintenance_schedule(manager)
    manager._schedule_store.add(schedule)
    sched = bind_test_scheduler(monkeypatch, store=manager._schedule_store, team_id=manager.team_id)
    sched.scheduler.renew_permits()

    with caplog.at_level(logging.INFO):
        assert await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule) is True

    assert not old_dump.exists()
    assert recent_dump.exists()
    assert not (skill_root / "plans" / f"{expired_id}.json").exists()
    assert not (skill_root / "quarantine" / expired_id).exists()
    assert (skill_root / "plans" / f"{active_id}.json").exists()
    assert not old_review.exists()
    assert "event=context_dumps_pruned" in caplog.text
    assert "event=skill_staging_pruned" in caplog.text
    assert "event=team_import_reviews_pruned" in caplog.text

    problem = manager.team_comms.sent[0][0].msg_content.problem_statement
    assert "removed 1 context debug dumps" in problem
    assert "removed 1 expired never-applied skill plans and 1 quarantine folders" in problem
    assert "removed 1 finished team-import review folders" in problem


def test_ensure_internal_improvement_schedule_retries_after_transient_db_failure(
    tmp_path, monkeypatch, caplog
) -> None:
    """F3 (CON-2): DB failure (add_if_absent returning None) logs a warning and retries on scheduler ticks."""
    from custom_agents.internal_improvement_runtime import (
        ensure_internal_improvement_schedule_for_manager,
        retry_internal_improvement_schedule_ensure_if_pending,
    )

    manager = _Manager(tmp_path / "schedules.db")
    real_add = manager._schedule_store.add_if_absent
    calls = {"n": 0}

    def _flaky_add(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return None  # Transient DB failure
        return real_add(*args, **kwargs)

    monkeypatch.setattr(manager._schedule_store, "add_if_absent", _flaky_add)

    with caplog.at_level(logging.WARNING):
        assert ensure_internal_improvement_schedule_for_manager(manager, retry_interval_seconds=10.0) is False
    assert "event=internal_improvement_schedule_ensure_failed" in caplog.text
    assert getattr(manager, "_internal_improvement_schedule_ensured", False) is False

    # Throttled before retry deadline: does not hit the DB again yet.
    next_retry = float(getattr(manager, "_internal_improvement_schedule_next_retry_at"))
    assert retry_internal_improvement_schedule_ensure_if_pending(manager, now_monotonic=next_retry - 1.0) is False
    assert calls["n"] == 1

    # Once retry window elapses, retries and succeeds, marking ensured=True.
    assert retry_internal_improvement_schedule_ensure_if_pending(manager, now_monotonic=next_retry + 1.0) is True
    assert calls["n"] == 2
    assert getattr(manager, "_internal_improvement_schedule_ensured", False) is True

    # Subsequent scheduler passes are a zero-DB no-op.
    assert retry_internal_improvement_schedule_ensure_if_pending(manager, now_monotonic=next_retry + 100.0) is False
    assert calls["n"] == 2

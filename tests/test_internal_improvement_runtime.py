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
    prepare_internal_improvement_schedule_for_manager,
)
from custom_agents.schedule_store import (
    ScheduleStore,
    owner_canonical_user_id_for_schedule,
)
from custom_agents.schedule_management import (
    ScheduleMutationAuthorityMode,
    ScheduleMutationOperation,
    build_schedule_mutation_permit,
)
from custom_agents.scheduled_runtime import handle_scheduled_message
from access_control.identity import ISSUER_SCHEDULER, ContextVerifier
from tests.broker_access_support import forget_task_context_keys, use_scheduler_key


@pytest.fixture
def scheduler_key(monkeypatch):
    use_scheduler_key(monkeypatch)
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

    def __init__(self, db_path=None) -> None:
        self.task_manager = SimpleNamespace(operations_runtime=TaskOperationRuntime())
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


@pytest.mark.asyncio
async def test_multiple_worker_starts_share_one_manager_schedule_and_preserve_operator_state(
    tmp_path,
) -> None:
    manager = _Manager(tmp_path / "schedules.db")
    first = build_internal_improvement_schedule(
        _Worker("worker_first", interval_seconds=60)
    )
    second = build_internal_improvement_schedule(
        _Worker("worker_second", interval_seconds=5)
    )
    assert first is not None and second is not None

    await handle_scheduled_message(manager, first)
    original = manager._schedule_store.get_scheduled_message(first.schedule_id)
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
        first.schedule_id,
        False,
        system_mutation_permit=disable_permit,
    )
    paused_until = "2026-07-20T12:00:00+00:00"
    disabled = manager._schedule_store.get_scheduled_message(first.schedule_id)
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
        first.schedule_id,
        paused_until,
        system_mutation_permit=pause_permit,
    )

    await handle_scheduled_message(manager, second)

    rows = manager._schedule_store.get_all()
    restored = manager._schedule_store.get_scheduled_message(first.schedule_id)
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


def test_manager_rejects_non_singleton_internal_schedule() -> None:
    manager = _Manager()
    schedule = build_internal_improvement_schedule(_Worker("worker_invalid"))
    assert schedule is not None
    schedule.schedule_id = "attacker_selected_id"

    assert prepare_internal_improvement_schedule_for_manager(manager, schedule) is None


def _due_maintenance_schedule(manager):
    schedule = build_internal_improvement_schedule(_Worker("worker_signed"))
    assert schedule is not None
    schedule = prepare_internal_improvement_schedule_for_manager(manager, schedule)
    assert schedule is not None
    schedule.next_fire_at = "2026-09-25T12:00:00+00:00"
    return schedule


@pytest.mark.asyncio
async def test_a_maintenance_run_is_signed_by_the_scheduler_as_work_for_no_person(scheduler_key) -> None:
    manager = _Manager()
    schedule = _due_maintenance_schedule(manager)

    assert await enqueue_internal_improvement_job(manager, schedule.schedule_id, schedule) is True

    gateway_context = manager.team_comms.sent[0][0].msg_meta.gateway_context
    context = ContextVerifier.from_env().verify(gateway_context.task_context, team_id=manager.team_id)
    assert context.issuer == ISSUER_SCHEDULER
    assert context.person_id is None and context.person_roles == ()
    # The context names the schedule, so the run may record that schedule's run.
    assert context.schedule_id == schedule.schedule_id
    # No part of the run names a person it does not work for.
    assert gateway_context.canonical_user_id is None

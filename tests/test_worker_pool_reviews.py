"""Worker pool problems: when TeamArchitect gets a review and when administrators are told.

Real SQLite worker pool store; the review admission (``open_review``) and the
stuck-work notice engine are captured.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from custom_agents import worker_pool_reviews as reviews
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentWorkerPoolState,
)
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.worker_pool_controller import PoolObservation, _report_start_history
from custom_agents.worker_pool_limits import PoolLimit, worker_pool_repository
from runtime_settings.worker_pools import WorkerPoolsConfig
from storage import resolve_storage_settings
from storage.worker_pool_repository import (
    INCIDENT_CAPACITY,
    INCIDENT_PROVIDER_LIMITED,
    INCIDENT_START_FAILED,
    ProviderLimitEventV1,
)

WORKER_TYPE = "WebResearchAgent"
# The real review admission, kept before the ``world`` fixture replaces it.
REAL_OPEN_REVIEW = reviews.open_review
CRASH = "crashed_before_ready: BadRequestError (NATS 10026: maximum consumers limit reached)"


@pytest.fixture
def world(tmp_path, monkeypatch):
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "pools.db")}})
    agent = SimpleNamespace(
        id="lead",
        team_id="team",
        # The real lane: it copies every argument and result, so a call that hands it
        # the agent itself fails here as in the runtime (2026-11-20: every pool pass).
        task_manager=SimpleNamespace(storage_settings=storage, operations_runtime=TaskOperationRuntime()),
        worker_pool_state=AgentWorkerPoolState(
            rate_limited_types=set(),
            refusals_in_row={},
        ),
        # Like the real agent's locks and running tasks: cannot be copied.
        _uncopyable=threading.Lock(),
        protocol1=AgentProtocol1Collaborators(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    opened: list[dict] = []

    async def record_review(_agent, incident, *, recurrences, recurring, settings):
        opened.append({"kind": incident.kind, "scope": incident.agent_type, "recurring": recurring, "details": incident.details})
        return f"review_{len(opened)}"

    told: list = []

    async def capture_stuck_work(_agent, source, *, notice_after, now):
        told.append(source.findings(now))

    monkeypatch.setattr(reviews, "open_review", record_review)
    monkeypatch.setattr("custom_agents.stuck_work.report_stuck_work", capture_stuck_work)
    return SimpleNamespace(agent=agent, opened=opened, told=told)


def _settings(**overrides) -> WorkerPoolsConfig:
    return WorkerPoolsConfig(**overrides)


def _observation(**overrides) -> PoolObservation:
    values = dict(
        agent_type=WORKER_TYPE,
        waiting=5,
        asking=0,
        unacknowledged=0,
        oldest_wait_seconds=60.0,
        running=2,
        starting=0,
        unknown=0,
        draining=0,
        cooling_down=0,
        limit=PoolLimit(scope=WORKER_TYPE, effective=4, default=4, ceiling=16),
        observed_at=datetime.now(timezone.utc),
    )
    values.update(overrides)
    return PoolObservation(**values)


def _provider_event(agent_type: str = WORKER_TYPE, minutes_ago: float = 1) -> ProviderLimitEventV1:
    return ProviderLimitEventV1(
        team_id="team",
        agent_type=agent_type,
        agent_id="w1",
        provider="litellm",
        model_id="model-x",
        status_code=429,
        at_utc=datetime.now(timezone.utc) - timedelta(minutes=minutes_ago),
    )


@pytest.mark.asyncio
async def test_repeated_provider_limits_open_one_review_until_the_repeat_time(world):
    repository = worker_pool_repository(world.agent)
    for _ in range(3):
        repository.record_provider_limit(_provider_event())
    settings = _settings()

    first = reviews.WorkerPoolIncidents(world.agent, settings)
    await first.observe_provider_limits([_observation(cooling_down=1)])
    await first.settle()
    assert [(item["kind"], item["scope"]) for item in world.opened] == [(INCIDENT_PROVIDER_LIMITED, WORKER_TYPE)]
    details = world.opened[0]["details"]
    assert (details["provider_limit_events_in_window"], details["status_codes"]) == (3, [429])
    assert details["workers_waiting_out_the_limit"] == 1

    again = reviews.WorkerPoolIncidents(world.agent, settings)
    await again.observe_provider_limits([_observation(cooling_down=1)])
    await again.settle()
    assert len(world.opened) == 1  # still open, reviewed recently


@pytest.mark.asyncio
async def test_a_failed_start_is_reviewed_and_administrators_are_told_until_a_start_works(world):
    settings = _settings()
    failing = reviews.WorkerPoolIncidents(world.agent, settings)
    failing.start_failed(_observation(failed_starts_in_row=2, last_start_failure=CRASH), CRASH)
    await failing.settle()
    assert [item["kind"] for item in world.opened] == [INCIDENT_START_FAILED]
    (findings,) = world.told
    assert [finding.subject_id for finding in findings] == [f"{WORKER_TYPE}:{INCIDENT_START_FAILED}"]
    assert findings[0].tell_administrators

    recovered = reviews.WorkerPoolIncidents(world.agent, settings)
    recovered.start_succeeded(WORKER_TYPE)
    await recovered.settle()
    assert worker_pool_repository(world.agent).list_open_incidents("team") == ()
    assert world.told[-1] == []  # nothing left to report; the engine sends the recovery notice


@pytest.mark.asyncio
async def test_one_failed_start_opens_nothing_and_a_second_in_a_row_opens_review_and_notice(world):
    """The lead's decision on CRIT-2: a single passing failure no longer reaches TeamArchitect or administrators."""

    crash = "crashed_before_ready: BadRequestError (NATS 10026: maximum consumers limit reached)"
    settings = _settings()
    first = reviews.WorkerPoolIncidents(world.agent, settings)
    _report_start_history(_observation(failed_starts_in_row=1, last_start_failure=crash, start_retry_in_seconds=9.0), first)
    await first.settle()
    assert world.opened == [] and world.told == [[]]

    second = reviews.WorkerPoolIncidents(world.agent, settings)
    _report_start_history(_observation(failed_starts_in_row=2, last_start_failure=crash, start_retry_in_seconds=19.0), second)
    await second.settle()
    assert [(item["kind"], item["details"]["start_refused_because"]) for item in world.opened] == [
        (INCIDENT_START_FAILED, crash)
    ]
    assert [finding.subject_id for finding in world.told[-1]] == [f"{WORKER_TYPE}:{INCIDENT_START_FAILED}"]


@pytest.mark.asyncio
async def test_a_problem_that_keeps_coming_back_is_raised_to_administrators(world):
    repository = worker_pool_repository(world.agent)
    now = datetime.now(timezone.utc)
    for hours_ago in (5, 3):
        incident, _ = repository.record_incident(
            team_id="team", agent_type=WORKER_TYPE, kind=INCIDENT_CAPACITY, details={},
            now=now - timedelta(hours=hours_ago),
        )
        repository.close_incident(incident, now=now - timedelta(hours=hours_ago) + timedelta(minutes=30))

    incidents = reviews.WorkerPoolIncidents(world.agent, _settings(recurring_incident_count=3))
    decision = SimpleNamespace(at_capacity=True, reason="the pool is at its size")
    await incidents.observe_type(_observation(), decision)
    await incidents.settle()
    assert world.opened[-1]["kind"] == INCIDENT_CAPACITY
    assert world.opened[-1]["recurring"] is True
    (findings,) = world.told
    assert [finding.reason for finding in findings] == ["worker_pool_capacity"]
    assert "came back 3 times within 24 hours" in findings[0].message.text


# -- what TeamArchitect and administrators read about a start_failed problem ---------

FAILED_DETAILS = {
    "pool": {"failed_starts_in_row": 2, "last_start_failure": CRASH},
    "start_refused_because": CRASH,
}
UNCOUNTED = "launch_policy_revoked_before_readiness"
LIMIT_DETAILS = {
    "pool": {"failed_starts_in_row": 0, "starts_ended_not_counted": 4, "last_start_end_not_counted": UNCOUNTED},
    "start_refused_because": "worker_launch_rate_limit",
    "hourly_start_limit_reached": True,
}


async def _review_instructions(monkeypatch, details: dict) -> str:
    """The text TeamArchitect's review task starts with, from the real open_review, before its evidence."""

    from storage.worker_pool_repository import WorkerPoolIncidentV1

    monkeypatch.setattr(
        "custom_agents.task_context_runtime.sign_for_maintenance_owner", lambda _agent, meta, **_kw: meta
    )
    captured: dict = {}

    async def admit(*, task_request, msg_header, msg_meta) -> None:
        captured["task"] = task_request

    agent = SimpleNamespace(
        id="lead",
        name="lead",
        team_id="team",
        handle_task_request=admit,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    now = datetime.now(timezone.utc)
    incident = WorkerPoolIncidentV1(
        incident_id="i", team_id="team", agent_type=WORKER_TYPE, kind=INCIDENT_START_FAILED,
        opened_at_utc=now, last_seen_at_utc=now, details=details,
    )
    assert await REAL_OPEN_REVIEW(agent, incident, recurrences=1, recurring=False, settings=_settings())
    instructions, _, evidence = captured["task"].problem_statement.partition("\n\nEvidence:\n")
    assert evidence  # the evidence still follows
    return instructions


def _notice_text(world, details: dict) -> str:
    worker_pool_repository(world.agent).record_incident(
        team_id="team", agent_type=WORKER_TYPE, kind=INCIDENT_START_FAILED, details=details,
    )
    (finding,) = reviews.RecurringPoolProblems(world.agent, _settings()).findings(datetime.now(timezone.utc))
    return finding.message.text


@pytest.mark.asyncio
async def test_a_problem_of_failed_starts_ends_with_the_first_ready_worker(world):
    """The control for C24: failed starts in its evidence, so a ready worker ends it at once."""

    settings = _settings()
    failing = reviews.WorkerPoolIncidents(world.agent, settings)
    _report_start_history(_observation(failed_starts_in_row=2, last_start_failure=CRASH), failing)
    await failing.settle()
    recovered = reviews.WorkerPoolIncidents(world.agent, settings)
    _report_start_history(_observation(waiting=0, start_recovered=True), recovered)
    await recovered.settle()
    assert worker_pool_repository(world.agent).list_open_incidents("team") == ()


class _Queues:
    """Protocol 1 pool consumer reads observe() makes; one type's queue cannot be read this pass."""

    def __init__(self, unreadable: str) -> None:
        self.unreadable = unreadable

    async def protocol1_pool_queue_state(self, agent_type: str):
        if agent_type == self.unreadable:
            return None
        return SimpleNamespace(waiting=2, asking=0, unacknowledged=0)


# -- round 3: advice by the kind of failure, and a queue that cannot be created ----


def _nats_crash(wrapped: bool = False) -> str:
    from nats.js.errors import BadRequestError

    from custom_agents.agent_instantiation_service import start_failure_reason

    refusal = BadRequestError(code=400, err_code=10026, description="maximum consumers limit reached")
    if not wrapped:
        return start_failure_reason(refusal)
    try:
        try:
            raise refusal
        except BadRequestError:
            raise RuntimeError("cleanup failed")
    except RuntimeError as error:
        return start_failure_reason(error)


class _QueueAdapter:
    """observe()'s protocol 1 pool consumer reads; one type fails with ``error`` until ``error`` is None."""

    def __init__(self, failing: str, error) -> None:
        self.failing, self.error = failing, error

    async def protocol1_pool_queue_state(self, agent_type: str):
        if agent_type == self.failing and self.error is not None:
            raise self.error
        return SimpleNamespace(waiting=0, asking=0, unacknowledged=0)


def _queue_world(world, monkeypatch, error):
    from custom_agents.worker_pool_controller import WorkerPoolController
    from runtime_settings.schedule_workers import ScheduleWorkersConfig

    settings = _settings()
    monkeypatch.setattr("custom_agents.worker_pool_settings.current_worker_pool_settings", lambda _agent: settings)
    monkeypatch.setattr("custom_agents.agent_instantiation_service.current_worker_limits",
                        lambda _agent: ScheduleWorkersConfig())
    world.agent.protocol1.local_team_runtime = SimpleNamespace(agent_types=lambda: (WORKER_TYPE, "Queueless"),
                                                      local_workers=lambda _team: ())
    world.agent.worker_pool_state.snapshot = {}
    adapter = _QueueAdapter("Queueless", error)
    world.agent.ensure_nats_transport_adapter = lambda: adapter
    return adapter, lambda: WorkerPoolController(world.agent).reconcile()


@pytest.mark.asyncio
async def test_a_queue_nats_refuses_to_create_is_reported_from_the_second_pass(world, monkeypatch):
    """Review finding GEN-3 (round 3): a NATS refusal inspecting the pool consumer reaches TeamArchitect and administrators."""

    from nats.js.errors import BadRequestError

    adapter, reconcile = _queue_world(
        world, monkeypatch, BadRequestError(code=400, err_code=10026, description="maximum consumers limit reached")
    )
    await reconcile()
    view = world.agent.worker_pool_state.snapshot["pools"]["Queueless"]
    assert view == {"agent_type": "Queueless", "queue_unavailable":
                    "worker_queue_unavailable: BadRequestError (NATS 10026: maximum consumers limit reached)"}
    assert world.opened == []  # one pass: nothing opens

    await reconcile()
    ((opened),) = world.opened
    assert (opened["kind"], opened["scope"]) == (INCIDENT_START_FAILED, "Queueless")
    now = datetime.now(timezone.utc)
    from storage.worker_pool_repository import WorkerPoolIncidentV1

    incident = WorkerPoolIncidentV1(incident_id="i", team_id="team", agent_type="Queueless", kind=INCIDENT_START_FAILED,
                                    opened_at_utc=now, last_seen_at_utc=now, details=opened["details"])
    instructions = reviews._instructions(incident, recurring=False, recurrences=1, settings=_settings())
    (finding,) = [f for f in world.told[-1] if f.subject_id == f"Queueless:{INCIDENT_START_FAILED}"]
    for shown in (instructions, finding.message.text):
        assert "cannot be read or is not provisioned" in shown and "NATS 10026" in shown
        assert "no worker of this type can take tasks until its queue exists" in shown
        assert "check the NATS server" in shown
        assert "launcher refuses" not in shown
        # Critique C09: the log line written for it, not the start events.
        assert "event=worker_pool_queue_inspect_failed" in shown and "event=worker_start_failed" not in shown

    adapter.error = None  # the queue can be inspected again: the row ends
    await reconcile()
    assert "Queueless" not in world.agent.worker_pool_state.refusals_in_row
    assert "queue_unavailable" not in world.agent.worker_pool_state.snapshot["pools"]["Queueless"]

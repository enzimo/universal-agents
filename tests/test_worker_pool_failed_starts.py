"""Failed worker starts: counted from start records, waited out, and named in reviews.

Incident (2026-11-19): every new worker of one type crashed at start (the work
stream had reached its NATS consumer limit). The pool controller counted each
accepted start as a success, started another worker every pass, made 60 starts
in six minutes and then hit the hourly start limit. TeamArchitect only saw the
limit refusal. A start now counts as successful only once its worker is ready,
a worker that ends before that fails its record with the reason, and the
controller waits longer before each next start of the type.

Pure decisions use built records; the exit recording uses the real start-record
store with the scheduled-worker test lead. The controller against a real NATS
queue is in ``tests/test_live_worker_pools.py``.
"""
# ruff: noqa: F811 -- imported pytest fixture is injected by name

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from nats.js.errors import BadRequestError
from pydantic import BaseModel, ValidationError

from custom_agents.agent_instantiation_service import (
    CRASHED_BEFORE_READY,
    DEFINITION_CHANGED_BEFORE_START,
    LAUNCH_POLICY_REVOKED,
    LAUNCHER_RECONCILIATION,
    PROCESS_HOST_ID,
    STARTUP_TIMED_OUT,
    STOPPED_BY_RUNTIME,
    AgentInstantiationService,
    counts_as_failed_start,
    record_worker_exit,
    start_failure_reason,
)
from custom_agents.agent_runtime_state import AgentWorkerPoolState
from runtime_settings.schedule_repair_guidance import SCHEDULE_LAUNCH_INTENT_CHANGED
from custom_agents.schedule_worker_controller import ScheduleWorkerController
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.worker_pool_controller import (
    HUNG_START_MARGIN,
    START_FAILURES_BEFORE_REVIEW,
    PoolObservation,
    StartHistory,
    WorkerPoolController,
    _report_start_history,
    decide,
    start_history,
    start_retry_in,
    start_retry_seconds,
)
from custom_agents.worker_pool_limits import PoolLimit
from custom_messages.contracts.schedule_worker_v1 import (
    AgentLaunchState,
    utc_now,
)
from runtime_settings.worker_pools import WorkerPoolsConfig
from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity
from tests.test_schedule_worker_service import lead  # noqa: F401
from tests.test_schedule_worker_transactions import make_launch

NOW = datetime(2026, 11, 19, 11, 15, tzinfo=timezone.utc)
TYPE = "ResearchComparisonAgent"
CRASH = "crashed_before_ready: BadRequestError"


def _record(minutes_ago: float, state: AgentLaunchState, *, ready: bool = False, reason=None, agent_type=TYPE):
    at = NOW - timedelta(minutes=minutes_ago)
    return make_launch(
        named_agent_type=agent_type,
        state=state,
        created_at_utc=at,
        updated_at_utc=at + timedelta(seconds=1),
        ready_at_utc=at if ready else None,
        reason=reason,
    )


# -- start history --------------------------------------------------------------


def test_failed_starts_are_counted_back_to_the_last_worker_that_became_ready() -> None:
    history = start_history(
        [
            _record(1, AgentLaunchState.FAILED, reason="crashed_before_ready: BadRequestError"),
            _record(2, AgentLaunchState.STARTING),  # still starting: neither
            _record(3, AgentLaunchState.FAILED, reason=STARTUP_TIMED_OUT),
            _record(4, AgentLaunchState.FAILED, agent_type="OtherAgent"),
            _record(5, AgentLaunchState.RETIRED, ready=True),
            _record(6, AgentLaunchState.FAILED, reason=CRASH),  # before the last good worker
        ],
        TYPE,
    )
    assert history == StartHistory(
        failures_in_row=2,
        last_failure_at=NOW - timedelta(minutes=1) + timedelta(seconds=1),
        last_failure_reason="crashed_before_ready: BadRequestError",
        recovered=False,
        starts_in_progress=1,
    )


def test_failures_older_than_the_start_limit_window_no_longer_count() -> None:
    launches = [_record(30, AgentLaunchState.FAILED, reason=CRASH), _record(90, AgentLaunchState.FAILED, reason=CRASH)]
    assert start_history(launches, TYPE, since=NOW - timedelta(hours=1)).failures_in_row == 1
    assert start_history(launches, TYPE, since=NOW - timedelta(minutes=10)) == StartHistory()


def test_ends_that_say_nothing_about_the_type_are_not_counted_but_shown() -> None:
    """Restart cleanup, a runtime stop, an edit during the start and an old reasonless record hold nothing back."""

    uncounted = [LAUNCHER_RECONCILIATION, STOPPED_BY_RUNTIME, SCHEDULE_LAUNCH_INTENT_CHANGED,
                 LAUNCH_POLICY_REVOKED, DEFINITION_CHANGED_BEFORE_START, None]
    launches = [_record(index + 1, AgentLaunchState.FAILED, reason=reason) for index, reason in enumerate(uncounted)]
    history = start_history(launches, TYPE)
    assert (history.failures_in_row, history.last_failure_at) == (0, None)
    assert (history.uncounted_ends, history.last_uncounted_reason) == (6, LAUNCHER_RECONCILIATION)
    assert not any(counts_as_failed_start(reason) for reason in uncounted)


def _unfinished(state: AgentLaunchState, *, unchanged_for: timedelta, ready: bool = False, reason=None):
    at = NOW - unchanged_for
    return make_launch(named_agent_type=TYPE, state=state, created_at_utc=at - timedelta(minutes=3),
                       updated_at_utc=at, ready_at_utc=at - timedelta(minutes=2) if ready else None, reason=reason)


def test_an_unknown_start_unchanged_past_the_margin_is_hung_and_holds_nothing() -> None:
    """Review finding RC-1: a stopped start whose thread never ends no longer holds the type for an hour."""

    cutoff = NOW - HUNG_START_MARGIN
    hung = _unfinished(AgentLaunchState.UNKNOWN, unchanged_for=HUNG_START_MARGIN + timedelta(minutes=1), reason=STARTUP_TIMED_OUT)
    history = start_history(_three_failures_the_last_50_seconds_ago() + [hung], TYPE,
                            since=NOW - timedelta(hours=1), hung_before=cutoff)
    assert (history.starts_in_progress, history.hung_starts) == (0, 1)
    observation = _observed(_three_failures_the_last_50_seconds_ago(), waiting=6, oldest_wait_seconds=600.0,
                            unknown=1, starts_in_progress=history.starts_in_progress, hung_starts=history.hung_starts)
    assert decide(observation, team_active=1, team_limit_value=20, settings=WorkerPoolsConfig()).starts == 1
    assert observation.as_dict()["starts_hung"] == 1


def _start_record(name: str, created: timedelta, state: AgentLaunchState, ended: timedelta, *,
           ready: timedelta | None = None, reason=None):
    """A start of TYPE made ``created`` before NOW and last changed ``ended`` before NOW."""

    return make_launch(named_agent_type=TYPE, agent_id=f"agent_{name}", state=state, reason=reason,
                       created_at_utc=NOW - created, updated_at_utc=NOW - ended,
                       ready_at_utc=None if ready is None else NOW - ready)


def test_the_wait_doubles_with_each_failure_in_a_row_up_to_the_maximum() -> None:
    defaults = WorkerPoolsConfig()
    waits = [
        start_retry_seconds(
            n,
            initial_seconds=defaults.start_failure_backoff_seconds,
            max_seconds=defaults.start_failure_max_backoff_seconds,
        )
        for n in range(0, 9)
    ]
    assert waits == [0.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 600.0, 600.0]
    assert (
        start_retry_seconds(
            10_000,
            initial_seconds=defaults.start_failure_backoff_seconds,
            max_seconds=defaults.start_failure_max_backoff_seconds,
        )
        == 600.0
    )
    # 11 tries in the first hour instead of the hourly limit of 60.
    elapsed, tries = 0.0, 1
    while True:
        elapsed += start_retry_seconds(
            tries,
            initial_seconds=defaults.start_failure_backoff_seconds,
            max_seconds=defaults.start_failure_max_backoff_seconds,
        )
        if elapsed > 3600:
            break
        tries += 1
    assert tries == 11


def test_custom_start_failure_backoff_settings_and_bounds() -> None:
    custom = WorkerPoolsConfig(
        start_failure_backoff_seconds=20.0,
        start_failure_max_backoff_seconds=900.0,
    )
    assert (
        start_retry_seconds(
            1,
            initial_seconds=custom.start_failure_backoff_seconds,
            max_seconds=custom.start_failure_max_backoff_seconds,
        )
        == 20.0
    )
    assert (
        start_retry_seconds(
            10,
            initial_seconds=custom.start_failure_backoff_seconds,
            max_seconds=custom.start_failure_max_backoff_seconds,
        )
        == 900.0
    )
    with pytest.raises(ValueError):
        WorkerPoolsConfig(start_failure_backoff_seconds=0.0)
    with pytest.raises(ValueError):
        WorkerPoolsConfig(start_failure_backoff_seconds=3601.0, start_failure_max_backoff_seconds=3601.0)
    with pytest.raises(ValueError):
        WorkerPoolsConfig(start_failure_backoff_seconds=60.0, start_failure_max_backoff_seconds=30.0)


# -- decisions ------------------------------------------------------------------


def _observation(**overrides) -> PoolObservation:
    values = dict(
        agent_type=TYPE, waiting=1, asking=0, unacknowledged=0, oldest_wait_seconds=5.0,
        running=0, starting=0, unknown=0, draining=0, cooling_down=0,
        limit=PoolLimit(scope=TYPE, effective=4, default=4, ceiling=16), observed_at=NOW,
    )
    values.update(overrides)
    return PoolObservation(**values)


def test_no_worker_starts_while_the_wait_after_a_failure_runs() -> None:
    decision = decide(
        _observation(failed_starts_in_row=3, last_start_failure="crashed_before_ready: X", start_retry_in_seconds=12.3),
        team_active=0, team_limit_value=32, settings=WorkerPoolsConfig(),
    )
    assert decision.starts == 0
    assert decision.reason == (
        "the last 3 start(s) of this type failed (crashed_before_ready: X); the next start waits 13 s"
    )


def test_one_worker_is_tried_again_once_the_wait_ran_out() -> None:
    decision = decide(
        _observation(failed_starts_in_row=3, start_retry_in_seconds=0.0),
        team_active=0, team_limit_value=32, settings=WorkerPoolsConfig(),
    )
    assert decision.starts == 1


def _observed(launches, **overrides) -> PoolObservation:
    """The observation the controller builds from start records (as in WorkerPoolController.observe)."""

    history = start_history(launches, TYPE, since=NOW - timedelta(hours=1))
    values = dict(
        failed_starts_in_row=history.failures_in_row,
        last_start_failure=history.last_failure_reason,
        start_retry_in_seconds=start_retry_in(history, NOW, settings=WorkerPoolsConfig()),
        start_recovered=history.recovered,
        starts_in_progress=history.starts_in_progress,
        uncounted_start_ends=history.uncounted_ends,
        last_uncounted_start_end=history.last_uncounted_reason,
    )
    values.update(overrides)
    return _observation(**values)


def _three_failures_the_last_50_seconds_ago():
    # The wait after a third failure is 40 s, so it is over.
    return [
        make_launch(named_agent_type=TYPE, state=AgentLaunchState.FAILED, reason=CRASH,
                    created_at_utc=NOW - timedelta(seconds=100 - index * 20),
                    updated_at_utc=NOW - timedelta(seconds=90 - index * 20))
        for index in range(3)
    ]


def test_no_more_starts_while_the_retry_after_failures_is_still_starting() -> None:
    """Review probe probe_backoff_inflight: the retry made 6 s ago is still starting; 8f13f6af started 4 more."""

    launches = _three_failures_the_last_50_seconds_ago() + [
        make_launch(named_agent_type=TYPE, state=AgentLaunchState.STARTING,
                    created_at_utc=NOW - timedelta(seconds=6), updated_at_utc=NOW - timedelta(seconds=6)),
    ]
    observation = _observed(
        launches, waiting=6, oldest_wait_seconds=600.0, starting=1,
        limit=PoolLimit(scope=TYPE, effective=5, default=5, ceiling=10),
    )
    assert observation.start_retry_in_seconds == 0.0
    decision = decide(observation, team_active=1, team_limit_value=20, settings=WorkerPoolsConfig())
    assert decision.starts == 0
    assert "one more start is in progress" in decision.reason


class _Incidents:
    def __init__(self) -> None:
        self.failed: list[tuple[str, dict]] = []
        self.succeeded: list[str] = []

    def start_failed(self, observation, reason, **flags) -> None:
        self.failed.append((reason, flags))

    def start_succeeded(self, agent_type) -> None:
        self.succeeded.append(agent_type)


def test_one_failure_opens_no_review_and_two_in_a_row_do() -> None:
    """The lead's decision on CRIT-2: a single passing failure only holds the next start."""

    assert START_FAILURES_BEFORE_REVIEW == 2
    one, two = _Incidents(), _Incidents()
    _report_start_history(_observation(failed_starts_in_row=1, last_start_failure=CRASH, start_retry_in_seconds=9.0), one)
    _report_start_history(_observation(failed_starts_in_row=2, last_start_failure=CRASH, start_retry_in_seconds=0.0), two)
    assert one.failed == []
    assert two.failed == [(CRASH, {})]  # also in the pass that retries (no wait left)


def _controller(results: list) -> WorkerPoolController:
    # The real lane, which copies arguments and results, and an agent that cannot be copied.
    agent = SimpleNamespace(team_id="team", task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime()),
                            worker_pool_state=AgentWorkerPoolState(
                                rate_limited_types=set(),
                                refusals_in_row={},
                            ), _uncopyable=threading.Lock())
    controller = WorkerPoolController(agent)
    controller._launch = lambda _agent_type: results.pop(0)
    return controller


# -- the start record when a worker ends ----------------------------------------


# -- only known codes, and only reasons this release writes (second review round) ----


def _raised_codes(module) -> dict[str, int]:
    """Code-shaped texts raised as PermissionError, ValueError or LaunchConflict in ``module``, with their lines."""

    import ast
    import inspect
    import re

    from custom_agents import agent_instantiation_service
    from runtime_settings import schedule_repair_guidance

    namespaces = (module, agent_instantiation_service, schedule_repair_guidance)
    found: dict[str, int] = {}
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if not (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call) and node.exc.args):
            continue
        if not (isinstance(node.exc.func, ast.Name) and node.exc.func.id in {"PermissionError", "ValueError", "LaunchConflict"}):
            continue
        argument = node.exc.args[0]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            text = argument.value
        elif isinstance(argument, ast.Name):
            if not argument.id.isupper():
                continue  # a local value (a computed problem text), not a fixed code
            values = [getattr(space, argument.id) for space in namespaces if hasattr(space, argument.id)]
            assert values, f"cannot resolve {argument.id} raised in {module.__name__}:{node.lineno}"
            text = values[0]
        else:
            continue  # computed text: the rule-limit form, checked on its own
        if re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+", text):
            found[text] = node.lineno
    return found


class _Rules(BaseModel):
    startup_timeout_seconds: int


@pytest.mark.parametrize("make_error", ["path", "validation"])
def test_a_launcher_refusal_stores_only_a_code_or_the_error_type(lead, caplog, make_error) -> None:
    """Refusal text reaches administrators' notices; a path or a validation error's input never does."""

    if make_error == "path":
        error: Exception = ValueError("cannot read /srv/team/private/agent.yaml")
    else:
        try:
            _Rules(startup_timeout_seconds="/srv/team/private")
        except ValidationError as exc:
            error = exc

    def refuse(*_args, **_kwargs):
        raise error

    lead.protocol1.local_team_runtime.spawn_agent = refuse
    with caplog.at_level(logging.WARNING, logger="custom_agents.agent_instantiation_service"):
        result = AgentInstantiationService(lead).launch(agent_type="Worker", owner_id="owner", request_id="refused")
    expected = f"launcher_refused: {type(error).__name__}"
    stored = AgentLaunchRepository(lead.task_manager.storage_settings).get(result.launch_id, "team")
    assert (result.status, result.reason, stored.state, stored.reason) == (
        "denied", expected, AgentLaunchState.FAILED, expected
    )
    assert "/srv/team/private" not in result.reason
    # The failed start is logged once where it happened, with the full error for operators.
    (line,) = [r.getMessage() for r in caplog.records if "event=worker_start_failed" in r.getMessage()]
    assert f"reason={expected}" in line and "counted=True" in line and "/srv/team/private" in line


class _Worker:
    def __init__(self, lead, record, *, ready: bool) -> None:
        from custom_agents.agent_runtime_state import AgentProtocol1Collaborators

        self.id = record.agent_id
        self.team_id = record.team_id
        self.task_manager = lead.task_manager
        self.protocol1 = AgentProtocol1Collaborators(
            worker_launch=record,
            worker_ready=ready,
        )


def _starting(lead):
    repository = AgentLaunchRepository(lead.task_manager.storage_settings)
    record, _ = repository.reserve(
        make_launch(team_id="team", host_id=PROCESS_HOST_ID, source="pool"), LaunchCapacity.defaults(), join=False
    )
    return repository, repository.update(record, state=AgentLaunchState.STARTING)


def test_a_worker_that_crashes_before_it_is_ready_fails_its_record_with_the_reason(lead) -> None:
    repository, record = _starting(lead)
    crash = BadRequestError(code=400, err_code=10026, description="maximum consumers limit reached")
    record_worker_exit(_Worker(lead, record, ready=False), crash)
    stored = repository.get(record.launch_id, "team")
    assert stored.state == AgentLaunchState.FAILED
    assert stored.reason == start_failure_reason(crash)
    assert start_history([stored], stored.named_agent_type).failures_in_row == 1


def test_a_worker_that_was_ready_retires_without_a_failure(lead) -> None:
    repository, record = _starting(lead)
    ready = repository.update(record, state=AgentLaunchState.READY, ready_at_utc=datetime.now(timezone.utc))
    record_worker_exit(_Worker(lead, ready, ready=True), RuntimeError("after work"))
    stored = repository.get(record.launch_id, "team")
    assert (stored.state, stored.reason) == (AgentLaunchState.RETIRED, None)
    assert start_history([stored], stored.named_agent_type).recovered


# -- the real worker thread (strands_team.instantiate_agent_type) -----------------

THREAD_TYPE = "Worker"
THREAD_DEFINITION = {"named_agent_type": THREAD_TYPE, "role": "worker", "goal": "Read report", "tools": []}


class _ThreadWorker:
    """Stands in for a UniversalAgent inside the real worker thread; ``connect`` is the test's."""

    def __init__(self, lead, connect) -> None:
        from custom_agents.agent_runtime_state import AgentProtocol1Collaborators

        self.name = "worker"
        self.task_manager = lead.task_manager
        self.protocol1 = AgentProtocol1Collaborators(worker_ready=False, worker_launch=None)
        self._exit = asyncio.Event()
        self._connect = connect
        self.transport_closed_handler = None

    def set_transport_closed_handler(self, handler) -> None:
        self.transport_closed_handler = handler

    def get_exit_event(self) -> asyncio.Event:
        return self._exit

    def set_exit_flag(self) -> None:
        self._exit.set()

    async def exit_agent(self) -> None:
        self._exit.set()

    async def connect(self) -> None:
        await self._connect(self)


async def _wait_for_exit(worker) -> None:
    await worker.get_exit_event().wait()


def _spawn(lead, monkeypatch, connect):
    """Start a worker through the real instantiate_agent_type and its thread body."""

    from config_loader import Config
    from custom_agents import strands_team
    from runtime_settings.schedule_definition_rules import launch_definition_digest

    worker = _ThreadWorker(lead, connect)

    def build(config):
        worker.id, worker.team_id = config["id"], config["team_id"]
        return worker

    monkeypatch.setattr(strands_team, "load_agent_type_map", lambda: {THREAD_TYPE: THREAD_DEFINITION})
    monkeypatch.setattr(strands_team, "create_strands_agent", build)
    repository = AgentLaunchRepository(lead.task_manager.storage_settings)
    record, _ = repository.reserve(
        make_launch(team_id="team", host_id=PROCESS_HOST_ID, source="pool", named_agent_type=THREAD_TYPE,
                    definition_digest=launch_definition_digest(THREAD_DEFINITION)),
        LaunchCapacity.defaults(), join=False,
    )
    record = repository.update(record, state=AgentLaunchState.STARTING)
    assert strands_team.instantiate_agent_type(THREAD_TYPE, "team", launch=record, runtime_config=Config({})).accepted
    return repository, record, worker


def _ended(repository, record, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        stored = repository.get(record.launch_id, "team")
        if stored.state != AgentLaunchState.STARTING:
            return stored
        time.sleep(0.02)
    raise AssertionError("the worker thread did not end its start record")


def _running_loop(record, timeout: float = 10.0) -> None:
    from custom_agents import strands_team

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with strands_team._SPAWNED_AGENT_LOCK:
            handle = strands_team._SPAWNED_AGENTS.get(record.agent_id)
        if handle is not None and handle.runtime_loop is not None:
            return
        time.sleep(0.02)
    raise AssertionError("the worker thread did not start its loop")


def test_a_worker_stopped_for_its_startup_timeout_records_that(lead, monkeypatch) -> None:
    """Fast join: the worker's own exit record carries the reason the launcher stopped it for."""

    from custom_agents import strands_team

    repository, record, _ = _spawn(lead, monkeypatch, _wait_for_exit)
    _running_loop(record)
    assert strands_team.stop_worker_launch(record, reason=STARTUP_TIMED_OUT)
    stored = _ended(repository, record)
    assert (stored.state, stored.reason) == (AgentLaunchState.FAILED, STARTUP_TIMED_OUT)
    assert counts_as_failed_start(stored.reason)


def test_a_workers_nats_connection_closed_for_good_ends_its_thread_and_records_the_crash(lead, monkeypatch, caplog) -> None:
    """The worker stops and its end is recorded; the lead's process keeps running (strands_main exits it only
    when the lead's own connection closes)."""

    from custom_agents import strands_team

    monkeypatch.setattr(strands_team, "DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS", 0.0)

    async def closes(worker) -> None:
        worker.transport_closed_handler(RuntimeError("nats: 'Authorization Violation'"))
        await worker.get_exit_event().wait()

    repository, record, _ = _spawn(lead, monkeypatch, closes)
    stored = _ended(repository, record)
    assert (stored.state, stored.reason) == (AgentLaunchState.FAILED, f"{CRASHED_BEFORE_READY}: RuntimeError")
    assert "event=worker_nats_close " in caplog.text


def test_a_worker_cleanup_stuck_after_its_nats_connection_closed_is_cancelled_after_the_grace(
    lead, monkeypatch, caplog
) -> None:
    """The watchdog cancels the worker's run on its own loop instead of exiting the lead's process, and the
    start record still names the closed connection (RuntimeError), not a bare cancellation."""

    from custom_agents import strands_team

    monkeypatch.setattr(strands_team, "DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS", 0.2)

    async def stuck(worker) -> None:
        worker.transport_closed_handler(RuntimeError("nats: 'Authorization Violation'"))
        await asyncio.Event().wait()  # a cleanup that never returns on the dead connection

    repository, record, _ = _spawn(lead, monkeypatch, stuck)
    stored = _ended(repository, record)
    assert (stored.state, stored.reason) == (AgentLaunchState.FAILED, f"{CRASHED_BEFORE_READY}: RuntimeError")
    assert "event=worker_nats_close_run_cancelled " in caplog.text


# -- the launcher's reconciliation of starts still in progress --------------------


def _starting_record(lead, *, source: str = "pool", **changes):
    # reserve() stamps the store's current time; tests pass a later "now" to age it.
    repository = AgentLaunchRepository(lead.task_manager.storage_settings)
    record, _ = repository.reserve(
        make_launch(team_id="team", host_id=PROCESS_HOST_ID, source=source, **changes),
        LaunchCapacity.defaults(), join=False,
    )
    return repository, repository.update(record, state=AgentLaunchState.STARTING)


def _launcher_stops(lead, *, stopped: bool) -> list[str]:
    reasons: list[str] = []

    def stop(record, *, reason):
        reasons.append(reason)
        return stopped

    lead.protocol1.local_team_runtime.stop_launch = stop
    return reasons


async def _reconcile(lead, now=None) -> None:
    from custom_agents.agent_instantiation_service import current_worker_limits

    await ScheduleWorkerController(lead)._reconcile_launches(now or utc_now(), current_worker_limits(lead))


def _use_config(monkeypatch, data: dict) -> None:
    from config_loader import Config

    monkeypatch.setattr("config_loader._config", Config(data))


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["pool", "schedule"])
async def test_a_start_whose_type_rules_are_refused_counts_as_a_failed_start(lead, monkeypatch, source) -> None:
    """A type rule above an operator maximum stops every start of the type until it is fixed (critique C01)."""

    _use_config(monkeypatch, {
        "agent": {"schedule_workers": {"max_startup_timeout_seconds": 300}},
        "agent_types": {"Worker": {"agent": {"schedule_worker_rules": {"startup_timeout_seconds": 600}}}},
    })
    refused = "schedule_worker_rule_exceeds_operator_limit:startup_timeout_seconds"
    repository, record = _starting_record(lead, source=source)
    reasons = _launcher_stops(lead, stopped=True)
    await _reconcile(lead)
    stored = repository.get(record.launch_id, "team")
    assert reasons == [refused]
    assert (stored.state, stored.reason) == (AgentLaunchState.FAILED, refused)
    assert start_history([stored], stored.named_agent_type).failures_in_row == 1


@pytest.mark.asyncio
async def test_a_schedules_own_rule_above_a_maximum_does_not_count_against_the_type(lead, monkeypatch) -> None:
    """The operator lowered a maximum under one schedule's own override (critique C12): about that schedule only."""

    repository, record = _configured_schedule_start(lead, monkeypatch, rules={"startup_timeout_seconds": 600}, config={
        "agent": {"schedule_workers": {"eligible_agent_types": ["Worker"], "max_startup_timeout_seconds": 300}},
    })
    reasons = _launcher_stops(lead, stopped=True)
    await _reconcile(lead)
    stored = repository.get(record.launch_id, "team")
    assert reasons == [LAUNCH_POLICY_REVOKED]
    assert start_history([stored], stored.named_agent_type).failures_in_row == 0


def _configured_schedule_start(lead, monkeypatch, *, rules: dict, config: dict):
    """A scheduled start of the test lead's schedule "job", saved with ``rules``, then ``config`` in force."""

    from runtime_settings.schedule_definition_rules import launch_definition_digest
    from custom_messages.contracts.schedule_worker_v1 import ScheduleWorkerPolicySpecV1
    from tests.test_schedule_worker_service import configure

    _use_config(monkeypatch, {"agent": {"schedule_workers": {"eligible_agent_types": ["Worker"]}}})
    configure(lead, policy=ScheduleWorkerPolicySpecV1(rules=rules))
    binding = lead.stores.schedule_store.worker_records.get_binding("job", team_id="team")
    _use_config(monkeypatch, config)
    return _starting_record(
        lead, source="schedule", schedule_id="job", policy_revision=binding.revision,
        definition_digest=launch_definition_digest(lead.definitions["Worker"]),
    )


# -- how a worker thread's end is logged when its own record write fails -------------


def _thread_gone(record, timeout: float = 10.0) -> None:
    from custom_agents import strands_team

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with strands_team._SPAWNED_AGENT_LOCK:
            if record.agent_id not in strands_team._SPAWNED_AGENTS:
                return
        time.sleep(0.02)
    raise AssertionError("the worker thread did not end")


def _exit_lines(caplog) -> tuple[list[logging.LogRecord], list[logging.LogRecord]]:
    recorded = [r for r in caplog.records if "event=worker_exit_recorded_by_launcher" in r.getMessage()]
    errors = [r for r in caplog.records if r.getMessage() == "Could not record worker exit"]
    return recorded, errors


def _move_record_to_unknown(worker) -> None:
    """What the launcher does to a start whose lease ran out: a write that advances the fence."""

    repository = AgentLaunchRepository(worker.task_manager.storage_settings)
    current = repository.get(worker.protocol1.worker_launch.launch_id, "team")
    repository.update(current, state=AgentLaunchState.UNKNOWN, reason=LAUNCHER_RECONCILIATION)


# -- a schedule's blocked reason keeps only known codes (round 3) ------------------

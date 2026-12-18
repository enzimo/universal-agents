"""Checkpoint 5 (A4): WorkerPoolController on protocol 1 UA1_POOL_WORK_<team> consumers."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from nats.js.errors import BadRequestError, NotFoundError, ServiceUnavailableError

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentWorkerPoolState,
)
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.worker_pool_controller import (
    MISSING_CONSUMER_PASSES_BEFORE_UNAVAILABLE,
    WorkerPoolController,
    protocol1_pool_queue_state,
)
from custom_agents.worker_pool_limits import set_pool_limit
from custom_messages.contracts.schedule_worker_v1 import (
    WORKER_LAUNCH_RATE_LIMIT,
    AgentLaunchResultV1,
    AgentLaunchState,
)
from custom_transport.nats_adapter import ConsumerQueueState
from runtime_settings.schedule_workers import ScheduleWorkersConfig
from runtime_settings.worker_pools import WorkerPoolsConfig
from storage import resolve_storage_settings
from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.worker_pool_repository import INCIDENT_START_FAILED, POOL_QUEUE_UNAVAILABLE
from tests.test_schedule_worker_transactions import make_launch

TEAM = "team_p1pool"
WORKER_TYPE = "Researcher"
SPECIALIST_TYPE = "MarketScan"


class _StrictConsumerInfoJS:
    """Fake JetStream allowing ONLY ``consumer_info`` (forbids ``add_consumer`` and ``get_msg``)."""

    def __init__(self, responses: dict[tuple[str, str], Any]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str]] = []

    async def consumer_info(self, stream: str, consumer: str) -> Any:
        self.calls.append((stream, consumer))
        key = (stream, consumer)
        if key not in self.responses:
            raise NotFoundError(code=404, err_code=10014, description="consumer not found")
        value = self.responses[key]
        if isinstance(value, BaseException):
            raise value
        return value

    async def add_consumer(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - forbidden
        raise AssertionError("WorkerPoolController must never call add_consumer on UA1_POOL_WORK")

    async def get_msg(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - forbidden
        raise AssertionError("WorkerPoolController must never call STREAM.MSG.GET on UA1_POOL_WORK")


class _FakeNC:
    def __init__(self, js: _StrictConsumerInfoJS) -> None:
        self._js = js

    def jetstream(self) -> _StrictConsumerInfoJS:
        return self._js


class _FakeProcessHost:
    def __init__(
        self,
        *,
        team: str,
        js: Optional[_StrictConsumerInfoJS],
        certified_types: tuple[str, ...] = (WORKER_TYPE,),
        rejoin_grants: Optional[set[str]] = None,
        on_rejoin: Optional[Any] = None,
    ) -> None:
        self.team = team
        self.loop = None
        self.rejoin_calls: list[str] = []
        self._rejoin_grants = set(rejoin_grants or ())
        self._on_rejoin = on_rejoin
        self._certified = list(certified_types)
        if js is None:
            self.host = None
        else:
            self.host = SimpleNamespace(
                nc=_FakeNC(js),
                identity=SimpleNamespace(
                    certificate=SimpleNamespace(agent_types=tuple(self._certified)),
                ),
            )
        self.marshaled_calls = 0

    async def run_on_host_loop(self, coro: Any) -> Any:
        self.marshaled_calls += 1
        return await coro

    async def ensure_pool_type_granted(self, agent_type: str) -> bool:
        self.rejoin_calls.append(agent_type)
        if agent_type in self._rejoin_grants:
            self._certified.append(agent_type)
            if self.host is not None:
                self.host.identity.certificate = SimpleNamespace(agent_types=tuple(self._certified))
            if self._on_rejoin is not None:
                self._on_rejoin(agent_type)
            return True
        return False


def _make_agent(
    tmp_path: Path,
    *,
    types: tuple[str, ...] = (WORKER_TYPE, "TeamArchitect"),
    workers: Optional[list[Any]] = None,
    host: Any = None,
    adapter: Any = None,
) -> SimpleNamespace:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "pool.db")}})
    worker_list = list(workers or [])
    drained: list[str] = []
    local_runtime = SimpleNamespace(
        types=list(types),
        workers=worker_list,
        drained=drained,
        agent_types=lambda: tuple(local_runtime.types),
        local_workers=lambda _team: tuple(local_runtime.workers),
        drain_worker=lambda agent_id: (drained.append(agent_id), True)[1],
    )

    def _forbidden_adapter() -> Any:
        if adapter is None:
            raise AssertionError("Adapter should not be called when protocol 1 host is active")
        return adapter

    return SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=SimpleNamespace(storage_settings=storage, operations_runtime=TaskOperationRuntime()),
        protocol1=AgentProtocol1Collaborators(agent_host=host, local_team_runtime=local_runtime),
        worker_pool_state=AgentWorkerPoolState(
            rate_limited_types=set(),
            refusals_in_row={},
            wait_started_at={},
            missing_consumers_in_row={},
            snapshot={},
        ),
        logger=logging.getLogger("test-p1-pool-ctl"),
        ensure_nats_transport_adapter=_forbidden_adapter,
    )


@pytest.mark.asyncio
async def test_protocol1_pool_queue_state_uses_consumer_info_only() -> None:
    """protocol1_pool_queue_state calls only consumer_info on UA1_POOL_WORK_<team>/pool~<team>~<type>."""

    js = _StrictConsumerInfoJS(
        {
            (f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~{WORKER_TYPE}"): SimpleNamespace(
                num_pending=4, num_waiting=2, num_ack_pending=1
            ),
            (f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~BadPool"): BadRequestError(
                code=400, err_code=10026, description="maximum consumers limit reached"
            ),
            (f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~TempPool"): ServiceUnavailableError(
                code=503, err_code=10008, description="JetStream temporarily unavailable"
            ),
        }
    )

    state = await protocol1_pool_queue_state(js, TEAM, WORKER_TYPE)
    assert state == ConsumerQueueState(waiting=4, asking=2, unacknowledged=1)
    assert js.calls == [(f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~{WORKER_TYPE}")]

    assert await protocol1_pool_queue_state(js, TEAM, "MissingPool") is None

    with pytest.raises(BadRequestError):
        await protocol1_pool_queue_state(js, TEAM, "BadPool")

    with pytest.raises(ServiceUnavailableError):
        await protocol1_pool_queue_state(js, TEAM, "TempPool")


@pytest.mark.asyncio
async def test_observe_reads_protocol1_host_js_and_tracks_wait_age_without_get_msg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C05: wait age persists across partial queue drains, merges queued DB records, clears on empty, and prunes."""

    key = (f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~{WORKER_TYPE}")
    js = _StrictConsumerInfoJS({key: SimpleNamespace(num_pending=3, num_waiting=0, num_ack_pending=0)})
    host = _FakeProcessHost(team=TEAM, js=js, certified_types=(WORKER_TYPE,))
    agent = _make_agent(tmp_path, host=host)

    t0 = datetime(2026, 12, 2, 10, 0, 0, tzinfo=timezone.utc)
    clock = {"now": t0}

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return clock["now"]

    monkeypatch.setattr("custom_agents.worker_pool_controller.datetime", _FrozenDatetime)
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.current_worker_limits",
        lambda _agent: ScheduleWorkersConfig(),
    )

    settings = WorkerPoolsConfig(scale_up_wait_seconds=15)
    controller = WorkerPoolController(agent)

    # Pass 1: 3 tasks waiting; first seen at t0 -> wait is 0s.
    obs1, _, _ = await controller.observe(settings)
    assert len(obs1) == 1
    assert (obs1[0].waiting, obs1[0].asking, obs1[0].unacknowledged) == (3, 0, 0)
    assert obs1[0].oldest_wait_seconds == 0.0
    assert agent.worker_pool_state.wait_started_at[WORKER_TYPE] == t0

    # Pass 2 (+20s): 1 of 3 tasks finished (num_pending drops 3 -> 2). Wait age MUST NOT reset (C05)!
    clock["now"] = t0 + timedelta(seconds=20)
    js.responses[key] = SimpleNamespace(num_pending=2, num_waiting=0, num_ack_pending=0)
    obs2, _, _ = await controller.observe(settings)
    assert obs2[0].oldest_wait_seconds == 20.0
    assert agent.worker_pool_state.wait_started_at[WORKER_TYPE] == t0

    # Pass 3 (+25s): Add a DelegatedTaskRepository queued pool task published BEFORE t0 (simulating restart)
    # and an even older direct named-agent task (which must be ignored for pool wait age).
    repo = DelegatedTaskRepository(agent.task_manager.storage_settings)
    monkeypatch.setattr("storage.delegated_task_repository._now", lambda: t0 - timedelta(seconds=40))
    repo.record_published(
        team_id=TEAM,
        task_id="sub_pool_old",
        parent_task_id="root_1",
        root_task_id="root_1",
        requester_agent_id="lead_1",
        named_agent_type=WORKER_TYPE,
        target_agent_name=None,
        publish_sequence=None,
    )
    monkeypatch.setattr("storage.delegated_task_repository._now", lambda: t0 - timedelta(seconds=300))
    repo.record_published(
        team_id=TEAM,
        task_id="sub_direct_older",
        parent_task_id="root_1",
        root_task_id="root_1",
        requester_agent_id="lead_1",
        named_agent_type=WORKER_TYPE,
        target_agent_name="Researcher-1",
        publish_sequence=None,
    )
    clock["now"] = t0 + timedelta(seconds=25)
    obs3, _, _ = await controller.observe(settings)
    assert obs3[0].oldest_wait_seconds == 65.0  # (t0 + 25s) - (t0 - 40s), ignoring the 300s direct task

    # Pass 4 (+30s): Queue empties -> wait tracking resets cleanly.
    clock["now"] = t0 + timedelta(seconds=30)
    js.responses[key] = SimpleNamespace(num_pending=0, num_waiting=1, num_ack_pending=0)
    obs4, _, _ = await controller.observe(settings)
    assert obs4[0].oldest_wait_seconds is None
    assert WORKER_TYPE not in agent.worker_pool_state.wait_started_at

    # Unregistered types have both wait tracking and missing-consumer counts pruned.
    agent.worker_pool_state.wait_started_at["RemovedType"] = t0
    agent.worker_pool_state.missing_consumers_in_row["RemovedType"] = 2
    controller._forget_unregistered()
    assert "RemovedType" not in agent.worker_pool_state.wait_started_at
    assert "RemovedType" not in agent.worker_pool_state.missing_consumers_in_row


@pytest.mark.asyncio
async def test_observe_defers_cleanly_while_protocol1_host_has_not_joined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before host.join completes, observe() defers without calling adapter or recording queue failures."""

    host = _FakeProcessHost(team=TEAM, js=None)
    agent = _make_agent(tmp_path, host=host)
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.current_worker_limits",
        lambda _agent: ScheduleWorkersConfig(),
    )
    controller = WorkerPoolController(agent)
    observations, team_active, _ = await controller.observe(WorkerPoolsConfig())
    assert observations == []
    assert team_active == 0
    assert controller.registered_types == {WORKER_TYPE}
    assert controller.queue_failures == {}
    assert agent.worker_pool_state.missing_consumers_in_row == {}


@pytest.mark.asyncio
async def test_observe_and_rejoin_defer_on_unjoined_agent_process_host_with_nc_and_asserting_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C36: an AgentProcessHost whose MessageHost(nc) exists before join completes must defer cleanly without invoking MessageHost.identity."""

    from custom_agents.agent_host import AgentProcessHost
    from custom_transport.protocol1.host_runtime import HostProfile
    from ua_kernel.instance_layout import InstanceLayout

    class _AssertingMessageHost:
        def __init__(self, nc: Any) -> None:
            self.nc = nc
            self.live: Any = None

        @property
        def identity(self) -> Any:
            assert self.live is not None, "start() first"
            return self.live.identity

    js = _StrictConsumerInfoJS({})
    msg_host = _AssertingMessageHost(_FakeNC(js))
    unjoined_event = asyncio.Event()

    class _UnjoinedAgentHost:
        team = TEAM
        joined_event = unjoined_event
        host = msg_host
        rejoin_calls: list[str] = []

        async def run_on_host_loop(self, coro: Any) -> Any:
            return await coro

        async def ensure_pool_type_granted(self, agent_type: str) -> bool:
            self.rejoin_calls.append(agent_type)
            return False

    host_stub = _UnjoinedAgentHost()
    agent = _make_agent(tmp_path, host=host_stub)
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.current_worker_limits",
        lambda _agent: ScheduleWorkersConfig(),
    )
    controller = WorkerPoolController(agent)

    # Case 1: _joined unset AND live is None (right after ensure_started(nc)).
    observations, team_active, _ = await controller.observe(WorkerPoolsConfig())
    assert observations == []
    assert team_active == 0
    assert js.calls == []
    assert host_stub.rejoin_calls == []
    assert controller.queue_failures == {}
    assert agent.worker_pool_state.missing_consumers_in_row == {}
    assert await controller._rejoin_if_uncertified_pool_type(host_stub, WORKER_TYPE) is False
    assert await controller._inspect_pool_queue(host_stub, WORKER_TYPE) is None
    assert js.calls == []

    # Case 2: live is populated right before _joined.set() — still unjoined, must still defer.
    msg_host.live = SimpleNamespace(
        identity=SimpleNamespace(certificate=SimpleNamespace(agent_types=(WORKER_TYPE,)))
    )
    observations2, _, _ = await controller.observe(WorkerPoolsConfig())
    assert observations2 == []
    assert js.calls == []
    assert controller.queue_failures == {}
    assert agent.worker_pool_state.missing_consumers_in_row == {}

    # Case 3: real AgentProcessHost.ensure_pool_type_granted returns False without triggering MessageHost.identity assertion.
    real_host = AgentProcessHost(
        layout=InstanceLayout(tmp_path / "inst"),
        profile=HostProfile(runtime="lead_rt", teams=(TEAM,), roles=("lead_host",), agent_types=(WORKER_TYPE,)),
        team=TEAM,
    )
    real_host.loop = asyncio.get_running_loop()
    real_host.joined_event = asyncio.Event()
    real_host.host = _AssertingMessageHost(_FakeNC(js))  # type: ignore[assignment]
    assert await real_host.ensure_pool_type_granted(SPECIALIST_TYPE) is False

    # Once _joined is set AND live is populated, observation runs normally.
    unjoined_event.set()
    js.responses[(f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~{WORKER_TYPE}")] = SimpleNamespace(
        num_pending=1, num_waiting=0, num_ack_pending=0
    )
    observations3, _, _ = await controller.observe(WorkerPoolsConfig())
    assert len(observations3) == 1
    assert observations3[0].waiting == 1


@pytest.mark.asyncio
async def test_observe_triggers_c10_proactive_rejoin_on_missing_uncertified_specialist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C10: NotFoundError for an uncertified catalog specialist triggers rejoin once and immediately observes it."""

    spec_key = (f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~{SPECIALIST_TYPE}")
    js = _StrictConsumerInfoJS({})

    def _provision_on_rejoin(agent_type: str) -> None:
        if agent_type == SPECIALIST_TYPE:
            js.responses[spec_key] = SimpleNamespace(num_pending=2, num_waiting=0, num_ack_pending=0)

    host = _FakeProcessHost(
        team=TEAM,
        js=js,
        certified_types=(WORKER_TYPE,),
        rejoin_grants={SPECIALIST_TYPE},
        on_rejoin=_provision_on_rejoin,
    )
    agent = _make_agent(tmp_path, types=(WORKER_TYPE, SPECIALIST_TYPE, "TeamArchitect"), host=host)
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.current_worker_limits",
        lambda _agent: ScheduleWorkersConfig(),
    )

    controller = WorkerPoolController(agent)
    observations, _, _ = await controller.observe(WorkerPoolsConfig())

    # WORKER_TYPE was already certified -> missing consumer did NOT trigger rejoin.
    # SPECIALIST_TYPE was uncertified -> rejoin ran once, provisioned pool~team~MarketScan, and observed waiting=2.
    assert host.rejoin_calls == [SPECIALIST_TYPE]
    assert [obs.agent_type for obs in observations] == [SPECIALIST_TYPE]
    assert observations[0].waiting == 2
    assert agent.worker_pool_state.missing_consumers_in_row == {WORKER_TYPE: 1}


@pytest.mark.asyncio
async def test_consecutive_missing_pool_consumer_alerts_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing pool consumer is skipped on pass 1, flagged unavailable on pass 2, alerts on pass 3, and clears on recovery."""

    key = (f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~{WORKER_TYPE}")
    js = _StrictConsumerInfoJS({})
    host = _FakeProcessHost(team=TEAM, js=js, certified_types=(WORKER_TYPE,))
    agent = _make_agent(tmp_path, host=host)
    settings = WorkerPoolsConfig()
    monkeypatch.setattr("custom_agents.worker_pool_settings.current_worker_pool_settings", lambda _a: settings)
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.current_worker_limits",
        lambda _a: ScheduleWorkersConfig(),
    )
    reviews_opened: list[tuple[str, str, dict[str, Any]]] = []

    async def _record_review(_agent: Any, incident: Any, **_kwargs: Any) -> str:
        reviews_opened.append((incident.agent_type, incident.kind, incident.details))
        return f"review_{len(reviews_opened)}"

    monkeypatch.setattr("custom_agents.worker_pool_reviews.open_review", _record_review)

    # Pass 1: transient single miss -> no queue_unavailable, no incident.
    assert MISSING_CONSUMER_PASSES_BEFORE_UNAVAILABLE == 2
    await WorkerPoolController(agent).reconcile()
    assert WORKER_TYPE not in agent.worker_pool_state.snapshot["pools"]
    assert reviews_opened == []

    # Pass 2: consecutive miss #2 -> shown as queue_unavailable in snapshot, 1 refusal counted, no incident yet.
    await WorkerPoolController(agent).reconcile()
    pool_view = agent.worker_pool_state.snapshot["pools"][WORKER_TYPE]
    assert POOL_QUEUE_UNAVAILABLE in pool_view
    assert f"pool~{TEAM}~{WORKER_TYPE}" in pool_view[POOL_QUEUE_UNAVAILABLE]
    assert f"UA1_POOL_WORK_{TEAM}" in pool_view[POOL_QUEUE_UNAVAILABLE]
    assert reviews_opened == []

    # Pass 3: consecutive miss #3 -> 2nd unavailable pass opens start_failed incident for TeamArchitect.
    await WorkerPoolController(agent).reconcile()
    assert len(reviews_opened) == 1
    assert reviews_opened[0][:2] == (WORKER_TYPE, INCIDENT_START_FAILED)
    assert POOL_QUEUE_UNAVAILABLE in reviews_opened[0][2]["pool"]

    # Pass 4: InstallationAuthority provisions the consumer -> counters clear and pool is observed again.
    js.responses[key] = SimpleNamespace(num_pending=0, num_waiting=1, num_ack_pending=0)
    await WorkerPoolController(agent).reconcile()
    assert WORKER_TYPE not in agent.worker_pool_state.missing_consumers_in_row
    assert WORKER_TYPE not in agent.worker_pool_state.refusals_in_row
    assert POOL_QUEUE_UNAVAILABLE not in agent.worker_pool_state.snapshot["pools"][WORKER_TYPE]
    assert agent.worker_pool_state.snapshot["pools"][WORKER_TYPE]["idle_workers_asking"] == 1


@pytest.mark.asyncio
async def test_reconcile_preserves_scaling_backoff_rate_limit_draining_and_incidents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Scaling, crash-before-ready backoff, hourly rate-limit logging, draining, and reviews stay intact on protocol 1."""

    key = (f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~{WORKER_TYPE}")
    js = _StrictConsumerInfoJS({key: SimpleNamespace(num_pending=3, num_waiting=0, num_ack_pending=0)})
    host = _FakeProcessHost(team=TEAM, js=js, certified_types=(WORKER_TYPE,))
    agent = _make_agent(tmp_path, host=host)
    settings = WorkerPoolsConfig(scale_up_wait_seconds=0, start_failure_backoff_seconds=10.0)
    monkeypatch.setattr("custom_agents.worker_pool_settings.current_worker_pool_settings", lambda _a: settings)
    monkeypatch.setattr(
        "custom_agents.agent_instantiation_service.current_worker_limits",
        lambda _a: ScheduleWorkersConfig(),
    )

    t0 = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
    clock = {"now": t0}

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return clock["now"]

    monkeypatch.setattr("custom_agents.worker_pool_controller.datetime", _FrozenDatetime)

    reviews_opened: list[tuple[str, str]] = []

    async def _record_review(_agent: Any, incident: Any, **_kwargs: Any) -> str:
        reviews_opened.append((incident.agent_type, incident.kind))
        return f"review_{len(reviews_opened)}"

    monkeypatch.setattr("custom_agents.worker_pool_reviews.open_review", _record_review)

    launch_repo = AgentLaunchRepository(agent.task_manager.storage_settings)
    mode = {"next": "crash"}
    launched: list[str] = []

    def _fake_launch(self: WorkerPoolController, agent_type: str) -> AgentLaunchResultV1:
        if mode["next"] == "rate_limited":
            return AgentLaunchResultV1(status="denied", reason=WORKER_LAUNCH_RATE_LIMIT)
        record, _ = launch_repo.reserve(
            make_launch(
                team_id=TEAM,
                named_agent_type=agent_type,
                source="pool",
                host_id="lead",
                agent_id=f"w_{len(launched) + 1}",
                created_at_utc=clock["now"],
                updated_at_utc=clock["now"],
            ),
            LaunchCapacity.defaults(),
            join=False,
        )
        record = launch_repo.update(record, state=AgentLaunchState.STARTING, now=clock["now"])
        if mode["next"] == "crash":
            launch_repo.update(
                record,
                state=AgentLaunchState.FAILED,
                reason="crashed_before_ready: RuntimeError (boom)",
                now=clock["now"],
            )
        else:
            launch_repo.update(
                record,
                state=AgentLaunchState.READY,
                ready_at_utc=clock["now"],
                now=clock["now"],
            )
        launched.append(record.agent_id)
        return AgentLaunchResultV1(
            status="starting", agent_id=record.agent_id, launch_id=record.launch_id, created=True
        )

    monkeypatch.setattr(WorkerPoolController, "_launch", _fake_launch)

    # 1st pass: 0 workers, 3 waiting -> starts 1, which crashes; 2nd pass within 10s backoff starts 0.
    await WorkerPoolController(agent).reconcile()
    assert len(launched) == 1
    assert reviews_opened == []
    clock["now"] = t0 + timedelta(seconds=5)
    await WorkerPoolController(agent).reconcile()
    assert len(launched) == 1  # held by 10s backoff

    # After 11s backoff: 2nd try crashes -> opens start_failed review for TeamArchitect.
    clock["now"] = t0 + timedelta(seconds=11)
    await WorkerPoolController(agent).reconcile()
    assert len(launched) == 2
    clock["now"] = t0 + timedelta(seconds=12)
    await WorkerPoolController(agent).reconcile()
    assert (WORKER_TYPE, INCIDENT_START_FAILED) in reviews_opened

    # After 20s doubled backoff: hourly rate limit refuses -> logs once until resolved.
    clock["now"] = t0 + timedelta(seconds=35)
    mode["next"] = "rate_limited"
    with caplog.at_level(logging.INFO, logger="custom_agents.worker_pool_controller"):
        await WorkerPoolController(agent).reconcile()
        await WorkerPoolController(agent).reconcile()
    assert caplog.text.count("event=worker_pool_start_rate_limited ") == 1

    # Rate limit clears -> worker starts and becomes ready -> logs rate_limit_ended.
    mode["next"] = "ready"
    with caplog.at_level(logging.INFO, logger="custom_agents.worker_pool_controller"):
        await WorkerPoolController(agent).reconcile()
    assert "event=worker_pool_start_rate_limit_ended" in caplog.text
    assert len(launched) == 3

    # Lower pool limit to 1 while 2 workers run -> idle worker drains first.
    set_pool_limit(
        agent,
        scope=WORKER_TYPE,
        max_workers=1,
        until_utc=None,
        reason="shrink",
        settings=settings,
        set_by="test",
    )
    js.responses[key] = SimpleNamespace(num_pending=0, num_waiting=1, num_ack_pending=0)
    agent.protocol1.local_team_runtime.workers = [
        SimpleNamespace(
            self_id="w_3", named_agent_type=WORKER_TYPE, draining=False, cooling_down=False, launched=True, idle=False
        ),
        SimpleNamespace(
            self_id="idle_w", named_agent_type=WORKER_TYPE, draining=False, cooling_down=False, launched=True, idle=True
        ),
    ]
    await WorkerPoolController(agent).reconcile()
    assert agent.protocol1.local_team_runtime.drained == ["idle_w"]


def _saved_p1_pool_agent(
    tmp_path: Path,
    *,
    backoff_seconds: float,
    max_backoff_seconds: float,
) -> tuple[SimpleNamespace, AgentLaunchRepository, Any]:
    """Protocol 1 team-lead stub backed by a real saved instance_config.yaml."""
    from runtime_settings.instance_config import GatewayInstanceConfig
    from storage.worker_pool_repository import WorkerPoolRepository

    instance_root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="pool-backoff",
        instance_root=str(instance_root),
        team_id=TEAM,
        timezone="UTC",
    )
    config.agent.worker_pools.start_failure_backoff_seconds = backoff_seconds
    config.agent.worker_pools.start_failure_max_backoff_seconds = max_backoff_seconds
    config_path = instance_root / "instance_config.yaml"
    config.save(config_path)

    storage = config.resolve_manager_storage_settings()
    launch_repo = AgentLaunchRepository(storage)
    pool_repo = WorkerPoolRepository(storage)
    key = (f"UA1_POOL_WORK_{TEAM}", f"pool~{TEAM}~{WORKER_TYPE}")
    js = _StrictConsumerInfoJS({key: SimpleNamespace(num_pending=2, num_waiting=0, num_ack_pending=0)})
    host = _FakeProcessHost(team=TEAM, js=js, certified_types=(WORKER_TYPE,))
    agent = _make_agent(tmp_path, host=host)
    agent.instance_config_path = config_path
    agent.task_manager = SimpleNamespace(storage_settings=storage, operations_runtime=TaskOperationRuntime())
    return agent, launch_repo, pool_repo


def _seed_failed_launch(repo: AgentLaunchRepository, *, failed_at: datetime) -> None:
    started_at = failed_at - timedelta(seconds=10)
    record, _ = repo.reserve(
        make_launch(
            team_id=TEAM,
            named_agent_type=WORKER_TYPE,
            source="pool",
            host_id="lead",
            agent_id=f"w_fail_{int(failed_at.timestamp())}",
            created_at_utc=started_at,
            updated_at_utc=started_at,
        ),
        LaunchCapacity.defaults(),
        join=False,
    )
    record = repo.update(record, state=AgentLaunchState.STARTING, now=started_at)
    repo.update(
        record,
        state=AgentLaunchState.FAILED,
        reason="crashed_before_ready: RuntimeError (boom)",
        now=failed_at,
    )


@pytest.mark.asyncio
async def test_start_failure_memory_widens_for_high_backoff_and_keeps_consecutive_failures_for_incidents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High tuned backoff up to 3600s widens start_history lookback so Failure 1 stays counted for start_failed."""
    from custom_agents.worker_pool_controller import (
        HUNG_START_MARGIN,
        start_failure_memory,
    )
    from custom_agents.worker_pool_reviews import WorkerPoolIncidents
    from custom_agents.worker_pool_settings import current_worker_pool_settings
    from runtime_settings.worker_pools import START_FAILURE_MEMORY

    defaults = WorkerPoolsConfig()
    assert start_failure_memory(defaults, lease_seconds=120.0) == START_FAILURE_MEMORY

    hourly = WorkerPoolsConfig(
        start_failure_backoff_seconds=3600.0,
        start_failure_max_backoff_seconds=3600.0,
    )
    assert start_failure_memory(hourly, lease_seconds=120.0) == timedelta(seconds=7200.0) + HUNG_START_MARGIN

    agent, launch_repo, pool_repo = _saved_p1_pool_agent(
        tmp_path,
        backoff_seconds=3600.0,
        max_backoff_seconds=3600.0,
    )
    now = datetime.now(timezone.utc)
    _seed_failed_launch(launch_repo, failed_at=now - timedelta(seconds=3660))
    _seed_failed_launch(launch_repo, failed_at=now - timedelta(seconds=5))

    opened: list[tuple[str, str]] = []

    async def _noop_review(self: Any, incident: Any, *, created: bool) -> None:
        opened.append((incident.kind, incident.agent_type))

    monkeypatch.setattr(WorkerPoolIncidents, "_maybe_review", _noop_review)

    controller = WorkerPoolController(agent)
    launches_attempted: list[str] = []
    controller._launch = lambda agent_type: launches_attempted.append(agent_type)  # type: ignore[assignment]

    observations, _, _ = await controller.observe(current_worker_pool_settings(agent))
    assert len(observations) == 1
    assert observations[0].failed_starts_in_row == 2
    assert observations[0].start_retry_in_seconds > 3500.0

    await controller.reconcile()

    pool_view = agent.worker_pool_state.snapshot["pools"][WORKER_TYPE]
    assert pool_view["failed_starts_in_row"] == 2
    assert launches_attempted == []
    incidents = pool_repo.list_open_incidents(TEAM)
    assert any(inc.kind == INCIDENT_START_FAILED and inc.agent_type == WORKER_TYPE for inc in incidents)


@pytest.mark.asyncio
async def test_worker_pool_controller_observe_and_reconcile_apply_custom_backoff_from_saved_config(
    tmp_path: Path,
) -> None:
    """WorkerPoolController.observe()/reconcile() read and apply non-default backoff saved in instance_config.yaml."""
    from custom_agents.worker_pool_settings import current_worker_pool_settings

    agent, launch_repo, _pool_repo = _saved_p1_pool_agent(
        tmp_path,
        backoff_seconds=45.0,
        max_backoff_seconds=180.0,
    )
    now = datetime.now(timezone.utc)
    # With default 10s backoff, a failure 15s ago would already retry; saved 45s backoff must hold ~30s.
    _seed_failed_launch(launch_repo, failed_at=now - timedelta(seconds=15))

    controller = WorkerPoolController(agent)
    launches_attempted: list[str] = []
    controller._launch = lambda agent_type: launches_attempted.append(agent_type)  # type: ignore[assignment]

    observations, _, _ = await controller.observe(current_worker_pool_settings(agent))
    assert len(observations) == 1
    assert observations[0].failed_starts_in_row == 1
    assert 20.0 <= observations[0].start_retry_in_seconds <= 35.0

    await controller.reconcile()

    pool_view = agent.worker_pool_state.snapshot["pools"][WORKER_TYPE]
    assert pool_view["failed_starts_in_row"] == 1
    assert launches_attempted == []
    assert pool_view["decision"]["starts"] == 0
    assert "failed" in pool_view["decision"]["reason"]


def test_worker_pool_controller_resolves_host_pre_bridge_and_post_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C06: WorkerPoolController resolves host via agent.protocol1.agent_host post-bridge and process_host() pre-bridge."""

    pre_host = SimpleNamespace(team=TEAM, name="process_host")
    post_host = SimpleNamespace(team=TEAM, name="attached_host")
    other_team_host = SimpleNamespace(team="other_team", name="wrong_team")

    # Pre-bridge (agent.protocol1.agent_host is None): falls back to matching process_host().
    agent = _make_agent(tmp_path, host=None)
    controller = WorkerPoolController(agent)
    monkeypatch.setattr("custom_agents.agent_requests.process_host", lambda: other_team_host)
    assert controller._protocol1_host() is None
    monkeypatch.setattr("custom_agents.agent_requests.process_host", lambda: pre_host)
    assert controller._protocol1_host() is pre_host

    # Post-bridge (agent.protocol1.agent_host attached): prefers attached host over process_host().
    agent.protocol1.agent_host = post_host
    assert controller._protocol1_host() is post_host

"""Worker-pool start failure backoff is configured through runtime_settings.worker_pools."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from assistant_gateway.config import GatewayInstanceConfig
from custom_agents import worker_pool_controller
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.worker_pool_controller import (
    HUNG_START_MARGIN,
    StartHistory,
    WorkerPoolController,
    start_failure_memory,
    start_retry_in,
    start_retry_seconds,
)
from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState
from runtime_settings.worker_pools import (
    START_FAILURE_MEMORY,
    START_FAILURE_MEMORY_SECONDS,
    WorkerPoolsConfig,
)
from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity
from storage.worker_pool_repository import INCIDENT_START_FAILED, WorkerPoolRepository
from tests.test_schedule_worker_transactions import make_launch

NOW = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_backoff_defaults_preserve_10s_initial_and_600s_max_and_match_example_config(tmp_path: Path) -> None:
    defaults = WorkerPoolsConfig()
    assert defaults.start_failure_backoff_seconds == 10.0
    assert defaults.start_failure_max_backoff_seconds == 600.0
    assert START_FAILURE_MEMORY_SECONDS == 3600.0
    assert START_FAILURE_MEMORY == timedelta(hours=1)
    assert not hasattr(worker_pool_controller, "FAILED_START_RETRY_SECONDS")
    assert not hasattr(worker_pool_controller, "FAILED_START_MAX_RETRY_SECONDS")

    instance = GatewayInstanceConfig.create(
        instance_name="alpha",
        instance_root=str(tmp_path / "alpha"),
        team_id="team_alpha",
        timezone="UTC",
    )
    assert instance.agent.worker_pools.start_failure_backoff_seconds == 10.0
    assert instance.agent.worker_pools.start_failure_max_backoff_seconds == 600.0

    example = yaml.safe_load((REPO_ROOT / "config.example.yaml").read_text(encoding="utf-8"))
    pools = example["agent"]["worker_pools"]
    assert pools["start_failure_backoff_seconds"] == 10
    assert pools["start_failure_max_backoff_seconds"] == 600


def test_backoff_settings_enforce_bounds_and_one_hour_failure_memory_cap() -> None:
    at_cap = WorkerPoolsConfig(
        start_failure_backoff_seconds=3600.0,
        start_failure_max_backoff_seconds=3600.0,
    )
    assert at_cap.start_failure_max_backoff_seconds == 3600.0

    with pytest.raises(ValidationError):
        WorkerPoolsConfig(start_failure_backoff_seconds=0.0)
    with pytest.raises(ValidationError):
        WorkerPoolsConfig(start_failure_max_backoff_seconds=3601.0)
    with pytest.raises(ValidationError):
        WorkerPoolsConfig(start_failure_backoff_seconds=3601.0, start_failure_max_backoff_seconds=3601.0)
    with pytest.raises(ValidationError, match="start_failure_max_backoff_seconds must be >="):
        WorkerPoolsConfig(start_failure_backoff_seconds=60.0, start_failure_max_backoff_seconds=30.0)


def test_configured_backoff_controls_retry_schedule_including_one_hour_cap() -> None:
    custom = WorkerPoolsConfig(
        start_failure_backoff_seconds=5.0,
        start_failure_max_backoff_seconds=30.0,
    )
    waits = [
        start_retry_seconds(
            failures,
            initial_seconds=custom.start_failure_backoff_seconds,
            max_seconds=custom.start_failure_max_backoff_seconds,
        )
        for failures in range(0, 6)
    ]
    assert waits == [0.0, 5.0, 10.0, 20.0, 30.0, 30.0]

    history = StartHistory(failures_in_row=2, last_failure_at=NOW - timedelta(seconds=3))
    assert start_retry_in(history, NOW, settings=custom) == 7.0

    # At the one-hour failure-memory ceiling, a failure 59 minutes ago still waits 60 seconds.
    hourly = WorkerPoolsConfig(
        start_failure_backoff_seconds=60.0,
        start_failure_max_backoff_seconds=3600.0,
    )
    nearly_an_hour_ago = StartHistory(
        failures_in_row=10,
        last_failure_at=NOW - timedelta(minutes=59),
    )
    assert start_retry_in(nearly_an_hour_ago, NOW, settings=hourly) == 60.0


def test_backoff_helpers_require_explicit_settings_with_no_silent_fallback() -> None:
    history = StartHistory(failures_in_row=1, last_failure_at=NOW)
    with pytest.raises(TypeError):
        start_retry_seconds(1)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        start_retry_in(history, NOW)  # type: ignore[call-arg]


def _seed_failed_launch(
    repo: AgentLaunchRepository,
    *,
    team_id: str,
    agent_type: str,
    failed_at: datetime,
    reason: str = "crashed_before_ready: RuntimeError",
) -> None:
    launch = make_launch(
        team_id=team_id,
        named_agent_type=agent_type,
        state=AgentLaunchState.RESERVED,
        created_at_utc=failed_at - timedelta(seconds=5),
        updated_at_utc=failed_at - timedelta(seconds=5),
    )
    reserved, _ = repo.reserve(launch, LaunchCapacity.defaults(), join=False)
    failed = reserved.model_copy(
        update={
            "state": AgentLaunchState.FAILED,
            "fence": reserved.fence + 1,
            "created_at_utc": failed_at - timedelta(seconds=5),
            "updated_at_utc": failed_at,
            "reason": reason,
        }
    )
    repo.transition(failed, expected_fence=reserved.fence, expected_state=AgentLaunchState.RESERVED)


class _WaitingQueueAdapter:
    def __init__(self, *, waiting: int = 1, oldest_at: datetime | None = None) -> None:
        self.waiting = waiting
        self.oldest_at = oldest_at

    async def ensure_worker_queue(self, _agent_type: str) -> None:
        return None

    async def worker_queue_state(self, _agent_type: str) -> SimpleNamespace:
        return SimpleNamespace(waiting=self.waiting, asking=0, unacknowledged=0)

    async def oldest_worker_queue_message_at(self, _agent_type: str) -> datetime | None:
        return self.oldest_at


def _saved_pool_agent(
    tmp_path: Path,
    *,
    backoff_seconds: float,
    max_backoff_seconds: float,
    agent_type: str = "ResearchAgent",
) -> tuple[SimpleNamespace, Path, AgentLaunchRepository, WorkerPoolRepository]:
    root = tmp_path / "inst"
    config = GatewayInstanceConfig.create(
        instance_name="alpha",
        instance_root=str(root),
        team_id="team_alpha",
        timezone="UTC",
    )
    config.agent.worker_pools.start_failure_backoff_seconds = backoff_seconds
    config.agent.worker_pools.start_failure_max_backoff_seconds = max_backoff_seconds
    config_path = root / "instance_config.yaml"
    config.save(config_path)

    storage_settings = config.manager_storage_settings
    launch_repo = AgentLaunchRepository(storage_settings)
    pool_repo = WorkerPoolRepository(storage_settings)
    adapter = _WaitingQueueAdapter(waiting=2, oldest_at=datetime.now(timezone.utc) - timedelta(seconds=60))
    agent = SimpleNamespace(
        team_id=config.manager.team_id,
        instance_config_path=config_path,
        _logger=logging.getLogger("test_worker_pool_controller_backoff"),
        task_manager=SimpleNamespace(
            storage_settings=storage_settings,
            operations_runtime=TaskOperationRuntime(),
        ),
        _local_team_runtime=SimpleNamespace(
            agent_types=lambda: (agent_type,),
            local_workers=lambda _team: (),
        ),
        _ensured_worker_queues=set(),
        _worker_pool_snapshot={},
        _pool_rate_limited_types=set(),
        _pool_refusals_in_row={},
        _ensure_nats_transport_adapter=lambda: adapter,
    )
    return agent, config_path, launch_repo, pool_repo


@pytest.mark.asyncio
async def test_start_failure_memory_widens_for_high_backoff_and_keeps_consecutive_failures_for_incidents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F3: high backoff up to 3600s must not expire Failure 1 before Failure 2 opens a start_failed incident."""
    defaults = WorkerPoolsConfig()
    assert start_failure_memory(defaults, lease_seconds=120.0) == START_FAILURE_MEMORY

    hourly = WorkerPoolsConfig(
        start_failure_backoff_seconds=3600.0,
        start_failure_max_backoff_seconds=3600.0,
    )
    assert start_failure_memory(hourly, lease_seconds=120.0) == timedelta(seconds=7200.0) + HUNG_START_MARGIN

    agent, _config_path, launch_repo, pool_repo = _saved_pool_agent(
        tmp_path,
        backoff_seconds=3600.0,
        max_backoff_seconds=3600.0,
    )
    now = datetime.now(timezone.utc)
    # Failure 1 happened 61 minutes ago (outside the fixed 1-hour window);
    # Failure 2 happened 5 seconds ago after waiting out the 3600s backoff plus startup time.
    _seed_failed_launch(launch_repo, team_id=agent.team_id, agent_type="ResearchAgent", failed_at=now - timedelta(seconds=3660))
    _seed_failed_launch(launch_repo, team_id=agent.team_id, agent_type="ResearchAgent", failed_at=now - timedelta(seconds=5))

    opened: list[tuple[str, str]] = []
    from custom_agents.worker_pool_reviews import WorkerPoolIncidents
    from custom_agents.worker_pool_settings import current_worker_pool_settings

    async def _noop_review(self, incident, *, created: bool) -> None:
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

    pool_view = agent._worker_pool_snapshot["pools"]["ResearchAgent"]
    assert pool_view["failed_starts_in_row"] == 2
    assert launches_attempted == []
    incidents = pool_repo.list_open_incidents(agent.team_id)
    assert any(inc.kind == INCIDENT_START_FAILED and inc.agent_type == "ResearchAgent" for inc in incidents)


@pytest.mark.asyncio
async def test_worker_pool_controller_observe_and_reconcile_apply_custom_backoff_from_saved_config(
    tmp_path: Path,
) -> None:
    """F7: WorkerPoolController.observe()/reconcile() apply non-default backoff saved in instance_config.yaml."""
    from custom_agents.worker_pool_settings import current_worker_pool_settings

    agent, _config_path, launch_repo, _pool_repo = _saved_pool_agent(
        tmp_path,
        backoff_seconds=45.0,
        max_backoff_seconds=180.0,
    )
    now = datetime.now(timezone.utc)
    # With default 10s backoff, a single failure 15s ago would already allow a retry (0s wait).
    # With the saved 45s initial backoff, observe()/reconcile() must hold the retry for ~30s and launch nothing.
    _seed_failed_launch(launch_repo, team_id=agent.team_id, agent_type="ResearchAgent", failed_at=now - timedelta(seconds=15))

    controller = WorkerPoolController(agent)
    launches_attempted: list[str] = []
    controller._launch = lambda agent_type: launches_attempted.append(agent_type)  # type: ignore[assignment]

    observations, _, _ = await controller.observe(current_worker_pool_settings(agent))
    assert len(observations) == 1
    assert observations[0].failed_starts_in_row == 1
    assert 20.0 <= observations[0].start_retry_in_seconds <= 35.0

    await controller.reconcile()

    pool_view = agent._worker_pool_snapshot["pools"]["ResearchAgent"]
    assert pool_view["failed_starts_in_row"] == 1
    assert launches_attempted == []
    assert pool_view["decision"]["starts"] == 0
    assert "backoff" in pool_view["decision"]["reason"] or "failed" in pool_view["decision"]["reason"]

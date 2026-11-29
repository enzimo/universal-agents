"""Worker-pool start failure backoff is configured through runtime_settings.worker_pools."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from assistant_gateway.config import GatewayInstanceConfig
from custom_agents import worker_pool_controller
from custom_agents.worker_pool_controller import StartHistory, start_retry_in, start_retry_seconds
from runtime_settings.worker_pools import (
    START_FAILURE_MEMORY,
    START_FAILURE_MEMORY_SECONDS,
    WorkerPoolsConfig,
)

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

"""Tests for UAModelRetryStrategy (jitter, Retry-After honoring, and quota abort)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.hooks.events import AfterInvocationEvent, AfterModelCallEvent
from strands.types.exceptions import ModelNetworkException, ModelThrottledException

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
)
from custom_agents.model_retry_strategy import (
    UAModelRetryStrategy,
    extract_retry_after_seconds,
    is_quota_exhausted_error,
)
from custom_agents.strands_agent_builder import build_strands_parts
from custom_agents.task_manager import TaskManager
from storage.config import resolve_storage_settings


class _HttpError(Exception):
    def __init__(
        self,
        message: str = "rate limited",
        *,
        headers: dict[str, str] | None = None,
        response_headers: dict[str, str] | None = None,
        response: Any = None,
        status_code: int | None = None,
        code: str | None = None,
        body: Any = None,
    ) -> None:
        super().__init__(message)
        if headers is not None:
            self.headers = headers
        if response_headers is not None:
            self.response_headers = response_headers
        if response is not None:
            self.response = response
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        if body is not None:
            self.body = body


def _after_model_event(exception: Exception | None) -> AfterModelCallEvent:
    return AfterModelCallEvent(
        agent=SimpleNamespace(),  # type: ignore[arg-type]
        invocation_state={},
        exception=exception,
    )


@pytest.mark.asyncio
async def test_exponential_backoff_applies_jitter_and_caps_at_max_delay() -> None:
    low_strategy = UAModelRetryStrategy(
        max_attempts=5,
        initial_delay=4,
        max_delay=10,
        jitter_ratio=0.15,
        uniform_fn=lambda low, _high: low,
    )
    high_strategy = UAModelRetryStrategy(
        max_attempts=5,
        initial_delay=4,
        max_delay=10,
        jitter_ratio=0.15,
        uniform_fn=lambda _low, high: high,
    )
    err = ModelThrottledException("rate limit exceeded")

    low_waits: list[float] = []
    high_waits: list[float] = []
    for _ in range(4):
        d_low = await low_strategy.compute_retry_decision(_after_model_event(err))
        d_high = await high_strategy.compute_retry_decision(_after_model_event(err))
        assert d_low.retry is True and d_low.wait is not None
        assert d_high.retry is True and d_high.wait is not None
        low_waits.append(d_low.wait)
        high_waits.append(d_high.wait)

    # Attempt 1 raw=4 -> [3.4, 4.6]; attempt 2 raw=8 -> [6.8, 9.2]; attempts 3-4 raw=10 -> [8.5, 10.0].
    assert low_waits == pytest.approx([3.4, 6.8, 8.5, 8.5])
    assert high_waits == pytest.approx([4.6, 9.2, 10.0, 10.0])

    # 5th failure hits max_attempts=5 and stops retrying.
    exhausted = await low_strategy.compute_retry_decision(_after_model_event(err))
    assert exhausted.retry is False

    # AfterInvocationEvent resets the attempt counter for the next invocation.
    await low_strategy._handle_after_invocation(
        AfterInvocationEvent(agent=SimpleNamespace())  # type: ignore[arg-type]
    )
    reset_decision = await low_strategy.compute_retry_decision(_after_model_event(err))
    assert reset_decision.retry is True
    assert reset_decision.wait == pytest.approx(3.4)


@pytest.mark.asyncio
async def test_default_rng_produces_bounded_jittered_delays() -> None:
    err = ModelNetworkException("temporary connection reset")
    observed: list[float] = []
    for _ in range(25):
        strategy = UAModelRetryStrategy(max_attempts=3, initial_delay=4, max_delay=10)
        decision = await strategy.compute_retry_decision(_after_model_event(err))
        assert decision.retry is True and decision.wait is not None
        assert 4 * 0.85 <= decision.wait <= 4 * 1.15
        observed.append(decision.wait)
    assert len(set(observed)) > 1, "jitter should spread delays instead of producing lockstep values"


def test_extract_retry_after_supports_ms_numeric_http_date_and_nested_causes() -> None:
    fixed_now = datetime(2027, 1, 2, 12, 0, 0, tzinfo=timezone.utc)
    now_fn = lambda: fixed_now  # noqa: E731

    # retry-after-ms takes priority over Retry-After.
    ms_err = ModelThrottledException("429")
    ms_err.__cause__ = _HttpError(
        response=SimpleNamespace(headers={"Retry-After": "9", "retry-after-ms": "1750"})
    )
    assert extract_retry_after_seconds(ms_err, now_fn=now_fn) == pytest.approx(1.75)

    # Numeric float seconds on direct headers attribute.
    float_err = ModelThrottledException("429")
    float_err.__cause__ = _HttpError(headers={"Retry-After": "2.5"})
    assert extract_retry_after_seconds(float_err, now_fn=now_fn) == pytest.approx(2.5)

    # IMF-fixdate HTTP-date in the future.
    future_date = format_datetime(fixed_now + timedelta(seconds=12), usegmt=True)
    date_err = ModelThrottledException("429")
    date_err.__cause__ = _HttpError(response_headers={"retry-after": future_date})
    assert extract_retry_after_seconds(date_err, now_fn=now_fn) == pytest.approx(12.0)

    # Past HTTP-date clamps to 0.0 seconds.
    past_date = format_datetime(fixed_now - timedelta(seconds=30), usegmt=True)
    past_err = ModelThrottledException("429")
    past_err.__cause__ = _HttpError(headers={"Retry-After": past_date})
    assert extract_retry_after_seconds(past_err, now_fn=now_fn) == 0.0

    # Botocore-style ResponseMetadata.HTTPHeaders dict.
    boto_err = ModelThrottledException("throttled")
    boto_err.__cause__ = _HttpError(
        response={"ResponseMetadata": {"HTTPHeaders": {"Retry-After": "4"}}}
    )
    assert extract_retry_after_seconds(boto_err, now_fn=now_fn) == pytest.approx(4.0)

    # Malformed retry-after-ms falls through to valid Retry-After.
    fallback_err = ModelThrottledException("429")
    fallback_err.__cause__ = _HttpError(
        headers={"retry-after-ms": "not-a-number", "Retry-After": "3"}
    )
    assert extract_retry_after_seconds(fallback_err, now_fn=now_fn) == pytest.approx(3.0)

    # Negative, NaN, inf, and garbage values are ignored.
    for bad_value in ("-5", "NaN", "inf", "soon", ""):
        bad_err = ModelThrottledException("429")
        bad_err.__cause__ = _HttpError(headers={"Retry-After": bad_value})
        assert extract_retry_after_seconds(bad_err, now_fn=now_fn) is None


@pytest.mark.asyncio
async def test_retry_after_within_max_delay_is_honored_and_above_max_delay_aborts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    strategy = UAModelRetryStrategy(
        max_attempts=4,
        initial_delay=2,
        max_delay=10,
        uniform_fn=lambda low, high: (low + high) / 2.0,
    )

    within = ModelThrottledException("429")
    within.__cause__ = _HttpError(headers={"Retry-After": "6"})
    decision = await strategy.compute_retry_decision(_after_model_event(within))
    assert decision.retry is True and decision.wait is not None
    assert 6.0 <= decision.wait <= 6.5

    # Retry-After > max_delay aborts immediately without clamping or burning attempts.
    too_long = ModelThrottledException("429")
    too_long.__cause__ = _HttpError(headers={"Retry-After": "60"})
    with caplog.at_level(logging.WARNING):
        aborted = await strategy.compute_retry_decision(_after_model_event(too_long))
    assert aborted.retry is False
    assert "event=model_retry_aborted_retry_after_exceeds_max_delay" in caplog.text

    # Malformed Retry-After falls back to jittered exponential backoff.
    malformed = ModelThrottledException("429")
    malformed.__cause__ = _HttpError(headers={"Retry-After": "not-a-date"})
    fallback_decision = await strategy.compute_retry_decision(_after_model_event(malformed))
    assert fallback_decision.retry is True and fallback_decision.wait is not None
    assert 4.0 * 0.85 <= fallback_decision.wait <= 4.0 * 1.15


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ModelThrottledException("Error code: 429 - insufficient_quota"),
        ModelThrottledException("Your credit balance is too low to access the Anthropic API."),
        ModelThrottledException("billing_hard_limit_reached for organization"),
        ModelThrottledException("You exceeded your current quota, please check your plan and billing details."),
        ModelThrottledException("Payment required"),
    ],
)
async def test_quota_exhausted_errors_abort_immediately_even_when_throttled(
    error: Exception,
    caplog: pytest.LogCaptureFixture,
) -> None:
    strategy = UAModelRetryStrategy(max_attempts=6, initial_delay=1, max_delay=10)
    assert is_quota_exhausted_error(error) is True
    assert strategy.is_retryable(error) is False
    with caplog.at_level(logging.WARNING):
        decision = await strategy.compute_retry_decision(_after_model_event(error))
    assert decision.retry is False
    assert "event=model_retry_aborted_quota_exhausted" in caplog.text


@pytest.mark.asyncio
async def test_quota_exhausted_nested_code_and_402_abort_while_transient_rpm_retries() -> None:
    strategy = UAModelRetryStrategy(max_attempts=4, initial_delay=2, max_delay=10)

    nested_code = ModelThrottledException("throttled")
    nested_code.__cause__ = _HttpError(
        "429", body={"error": {"code": "insufficient_quota"}}
    )
    assert (await strategy.compute_retry_decision(_after_model_event(nested_code))).retry is False

    status_402 = ModelThrottledException("provider refused")
    status_402.__cause__ = _HttpError("account limit", status_code=402)
    assert (await strategy.compute_retry_decision(_after_model_event(status_402))).retry is False

    # Transient per-minute rate limit remains retryable.
    transient = ModelThrottledException(
        "Quota exceeded for quota metric 'Generate Content API requests per minute'"
    )
    assert is_quota_exhausted_error(transient) is False
    decision = await strategy.compute_retry_decision(_after_model_event(transient))
    assert decision.retry is True


def test_build_strands_parts_uses_ua_model_retry_strategy_with_and_without_failover(
    tmp_path: Path,
) -> None:
    captured: list[dict[str, Any]] = []

    class _CapturingStrandsAgent:
        def __init__(
            self,
            *,
            system_prompt: str,
            tools: list[Any],
            model: Any,
            conversation_manager: Any,
            callback_handler: Any,
            hooks: list[Any],
            tool_executor: Any,
            retry_strategy: Any = None,
            sort_tools: bool = False,
            plugins: list[Any] | None = None,
        ) -> None:
            captured.append({"retry_strategy": retry_strategy, "sort_tools": sort_tools})

    tm = TaskManager(
        storage_settings=resolve_storage_settings(
            None, sqlite_fallback_path=str(tmp_path / "builder_retry.db")
        )
    )
    agent = SimpleNamespace(
        id="worker-retry-1",
        name="Worker-1",
        named_agent_type="Researcher",
        team_id="team-retry",
        is_team_lead=False,
        system_prompt="Instructions.",
        tools=[],
        plugins=[],
        llm_failover={"enabled": False},
        strands_runtime=AgentStrandsRuntimeState(
            strands_model=object(),
            strands_generation=1,
            context_engine=None,
            context_debug_dump_plugin=None,
        ),
        turn_execution=AgentTurnExecutionState(),
        configure_model=lambda: object(),
        refresh_skills_plugins=lambda: None,
        structured_output_failure_threshold=3,
        max_tool_calls_per_task=10,
        max_tool_result_tokens_per_call=2000,
        logger=logging.getLogger("test.builder.retry"),
        task_manager=tm,
        stores=SimpleNamespace(artifact_repository=None),
        instance_root=str(tmp_path / "inst"),
        workspace_dir=str(tmp_path / "inst" / "workspaces"),
        protocol1=AgentProtocol1Collaborators(work_bridge=None),
        allowed_topologies=("hub_and_spoke",),
    )

    build_strands_parts(agent, agent_class=_CapturingStrandsAgent)
    default_strategy = captured[-1]["retry_strategy"]
    assert isinstance(default_strategy, UAModelRetryStrategy)
    assert default_strategy._max_attempts == 6
    assert default_strategy._initial_delay == 4
    assert default_strategy._max_delay == 240

    agent.llm_failover = {
        "enabled": True,
        "same_provider_retry": {
            "max_attempts": 3,
            "initial_delay_seconds": 1,
            "max_delay_seconds": 7,
        },
        "fallbacks": [{"provider": "openai", "model_id": "gpt-fallback"}],
    }
    build_strands_parts(agent, agent_class=_CapturingStrandsAgent)
    failover_strategy = captured[-1]["retry_strategy"]
    assert isinstance(failover_strategy, UAModelRetryStrategy)
    assert failover_strategy._max_attempts == 3
    assert failover_strategy._initial_delay == 1
    assert failover_strategy._max_delay == 7

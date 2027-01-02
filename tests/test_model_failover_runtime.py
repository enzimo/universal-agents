from __future__ import annotations

import pytest
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from custom_agents import model_failover_runtime
from tests.task_work_support import bind_turn
from custom_messages.enums import ProgressState
from ua_kernel.instance_layout import InstanceLayout


class FakeTaskManager:
    def __init__(self, task_id: str = "task_1") -> None:
        from custom_agents.task_operation_runtime import TaskOperationRuntime

        self.operations_runtime = TaskOperationRuntime()
        self.task_id = task_id
        self.info = SimpleNamespace(
            state=ProgressState.IN_PROGRESS,
            task=SimpleNamespace(task_id=task_id),
        )
        self.history: list[dict[str, Any]] = []
        self.directives: list[tuple[str, str]] = []
        self.state_updates: list[tuple[str, ProgressState, str]] = []
        self.enqueued: list[tuple[str, bool]] = []

    def append_history_entry(self, task_id: str, message: str, **kwargs: Any) -> None:
        self.history.append({"task_id": task_id, "message": message, **kwargs})

    def get_task_info(self, task_id: Optional[str]) -> Any:
        if task_id == self.task_id:
            return self.info
        return None

    def is_terminal_state(self, state: ProgressState) -> bool:
        return state in {
            ProgressState.COMPLETED,
            ProgressState.FAILED,
            ProgressState.CANCELLED,
        }

    def append_runtime_resume_directive(self, task_id: str, directive: str) -> None:
        self.directives.append((task_id, directive))

    def update_main_task_state(
        self, task_id: str, state: ProgressState, updated_at: str
    ) -> bool:
        self.info.state = state
        self.state_updates.append((task_id, state, updated_at))
        return True

    def enqueue_task(self, task_id: str, *, front: bool = False) -> None:
        self.enqueued.append((task_id, front))


@dataclass
class FakeAgent:
    # Failover state and LLM overrides are found through the instance layout.
    instance_root: Path
    llm_failover: dict[str, Any]
    task_manager: Optional[FakeTaskManager] = None
    model_provider: str = "litellm"
    model_id: str = "primary/model"
    team_id: str = "team_test"
    named_agent_type: str = "TeamArchitect"
    id: str = "agent_id_test"
    name: str = "manager"
    llm_override_path: Optional[str] = None
    reasoning_effort: Optional[str] = None
    reasoning_summary: Optional[str] = None
    litellm_api_mode: str = "chat_completions"
    context_window_tokens: Optional[int] = None
    supports_image_input: Optional[bool] = None
    supports_audio_input: Optional[bool] = None
    supports_file_input: Optional[bool] = None
    model_capabilities: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from custom_agents.agent_runtime_state import AgentStrandsRuntimeState

        self.strands_runtime = AgentStrandsRuntimeState(
            configured_model_provider=self.model_provider,
            configured_model_id=self.model_id,
        )
        self.logger = logging.getLogger(f"FakeAgent.{self.id}")
        self.applied: list[tuple[str, str, str]] = []
        self.persistent_refreshes = 0
        self.activity_events: list[dict[str, Any]] = []

    def refresh_persistent_llm_override(self) -> None:
        self.persistent_refreshes += 1

    def apply_runtime_llm_override(
        self,
        provider: str,
        model_id: str,
        *,
        reasoning_effort: Any = None,
        reasoning_summary: Any = None,
        litellm_api_mode: Any = "chat_completions",
        context_window_tokens: Any = None,
        supports_image_input: Any = None,
        supports_audio_input: Any = None,
        supports_file_input: Any = None,
        source: str,
    ) -> None:
        self.model_provider = provider
        self.model_id = model_id
        self.applied.append((provider, model_id, source))
        self.reasoning_effort = reasoning_effort
        self.reasoning_summary = reasoning_summary
        self.litellm_api_mode = litellm_api_mode
        self.context_window_tokens = context_window_tokens
        self.supports_image_input = supports_image_input
        self.supports_audio_input = supports_audio_input
        self.supports_file_input = supports_file_input

    def emit_activity_event(self, **kwargs: Any) -> None:
        self.activity_events.append(kwargs)


def _failover_config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "enabled": True,
        "same_provider_retry": {
            "max_attempts": 2,
            "initial_delay_seconds": 1,
            "max_delay_seconds": 3,
        },
        "switch_for": {"min_turns": 2, "min_seconds": 60},
        "demotion": {
            "failure_threshold": 3,
            "failure_window_seconds": 3600,
            "demotion_seconds": 86400,
        },
        "notify_user": True,
        "fallbacks": [
            {"provider": "openai", "model_id": "fallback/model"},
            {"provider": "anthropic", "model_id": "second/model"},
        ],
    }
    config.update(overrides)
    return config


def _state_file(agent: FakeAgent) -> Path:
    """Failover state is a runtime record in state/model_failover."""
    return (
        InstanceLayout.at(agent.instance_root).model_failover_dir
        / f"{agent.team_id}_{agent.named_agent_type}.json"
    )


def _read_state(agent: FakeAgent) -> dict[str, Any]:
    return json.loads(_state_file(agent).read_text(encoding="utf-8"))


def _override_path(tmp_path: Path) -> Path:
    """LLM_OVERRIDES.yaml lives in the instance's control/ folder."""
    layout = InstanceLayout.at(tmp_path)
    layout.control_dir.mkdir(parents=True, exist_ok=True)
    return layout.llm_overrides_path


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_calls_started", [False, True])
async def test_credential_failure_does_not_switch_retry_requeue_or_demote(tmp_path, tool_calls_started):
    from custom_agents.model_keys import ModelKeyUnavailableError
    from model_providers.endpoints import openai_compatible_endpoint
    from strands.types.exceptions import ModelThrottledException

    tasks = FakeTaskManager()
    agent = FakeAgent(instance_root=tmp_path, llm_failover=_failover_config(tmp_path), task_manager=tasks)
    error = ModelThrottledException("Error code: 503: service unavailable")
    error.__cause__ = ModelKeyUnavailableError(openai_compatible_endpoint("https://model.example"), "broker HTTP 503 credential store failure")

    outcome = await model_failover_runtime.handle_provider_failure(
        agent, error=error, task_id=tasks.task_id, tool_calls_started=tool_calls_started,
    )

    assert outcome is None
    assert not agent.applied and not agent.activity_events
    assert not tasks.history and not tasks.enqueued and not tasks.state_updates
    assert not _state_file(agent).exists()


@pytest.mark.asyncio
async def test_handle_provider_failure_switches_and_retries_inline_before_tool_activity(
    tmp_path: Path,
) -> None:
    task_manager = FakeTaskManager()
    agent = FakeAgent(
        instance_root=tmp_path,
        llm_failover=_failover_config(tmp_path),
        task_manager=task_manager,
    )

    outcome = await model_failover_runtime.handle_provider_failure(
        agent,
        error=RuntimeError("rate limit from primary provider"),
        task_id=task_manager.task_id,
        tool_calls_started=False,
    )

    assert outcome is not None
    assert outcome.retry_inline is True
    assert outcome.requeue_required is False
    assert outcome.from_candidate.key == "litellm/primary/model"
    assert outcome.to_candidate.key == "openai/fallback/model"
    assert agent.model_provider == "openai"
    assert agent.model_id == "fallback/model"
    assert agent.applied[-1] == (
        "openai",
        "fallback/model",
        "model_failover_after_provider_error",
    )
    assert task_manager.history
    assert "Switching to openai/fallback/model" in task_manager.history[-1]["message"]
    assert agent.activity_events
    assert agent.activity_events[-1]["user_visible"] is True
    state = _read_state(agent)
    assert state["active_lease"]["provider"] == "openai"
    assert state["providers"]["litellm/primary/model"]["failures"]


@pytest.mark.asyncio
async def test_provider_failure_after_tool_activity_requeues_partial_task(
    tmp_path: Path,
) -> None:
    task_manager = FakeTaskManager()
    agent = FakeAgent(
        instance_root=tmp_path,
        llm_failover=_failover_config(tmp_path),
        task_manager=task_manager,
    )
    error = RuntimeError("provider is busy after a tool call")

    outcome = await model_failover_runtime.handle_provider_failure(
        agent,
        error=error,
        task_id=task_manager.task_id,
        tool_calls_started=True,
    )

    assert outcome is not None
    assert outcome.retry_inline is False
    assert outcome.requeue_required is True
    assert await model_failover_runtime.requeue_task_after_failover(
        agent,
        task_id=task_manager.task_id,
        outcome=outcome,
        error=error,
    )
    assert task_manager.info.state == ProgressState.PARTIAL
    assert task_manager.enqueued == [(task_manager.task_id, True)]
    assert task_manager.directives
    directive = task_manager.directives[-1][1]
    assert "Do not repeat completed side effects" in directive
    assert "Current provider is openai/fallback/model" in directive


@pytest.mark.asyncio
async def test_demoted_primary_is_skipped_after_failover_window_expires(
    tmp_path: Path,
) -> None:
    agent = FakeAgent(
        instance_root=tmp_path,
        llm_failover=_failover_config(
            tmp_path,
            switch_for={"min_turns": 1, "min_seconds": 0},
            demotion={
                "failure_threshold": 1,
                "failure_window_seconds": 3600,
                "demotion_seconds": 86400,
            },
        ),
    )

    outcome = await model_failover_runtime.handle_provider_failure(
        agent,
        error=RuntimeError("rate limit"),
        task_id=None,
        tool_calls_started=False,
    )
    assert outcome is not None
    assert agent.model_provider == "openai"

    model_failover_runtime.record_model_success(agent, task_id=None)
    model_failover_runtime.refresh_runtime_llm_selection(agent)

    assert agent.model_provider == "openai"
    assert agent.applied[-1] == ("openai", "fallback/model", "model_failover_selection")
    state = _read_state(agent)
    assert state["providers"]["litellm/primary/model"]["demoted_until"]


@pytest.mark.asyncio
async def test_disabling_failover_clears_existing_active_lease(
    tmp_path: Path, caplog
) -> None:
    agent = FakeAgent(
        instance_root=tmp_path,
        llm_failover=_failover_config(tmp_path),
    )
    outcome = await model_failover_runtime.handle_provider_failure(
        agent,
        error=RuntimeError("rate limit"),
        task_id=None,
        tool_calls_started=False,
    )
    assert outcome is not None
    assert "active_lease" in _read_state(agent)

    agent.llm_failover = {**agent.llm_failover, "enabled": False}
    caplog.set_level(logging.WARNING)
    model_failover_runtime.refresh_runtime_llm_selection(agent)

    assert agent.persistent_refreshes == 1
    assert "active_lease" not in _read_state(agent)
    assert "reason=failover_disabled" in caplog.text


@pytest.mark.asyncio
async def test_two_turns_failing_on_one_outage_switch_the_model_once(tmp_path: Path) -> None:
    """Regression (PR #57 review): turns run at once in parallel lanes. The second turn's
    failure on the old model was charged to the fallback the first one switched to, which
    could switch again, even back to the failing model."""

    task_manager = FakeTaskManager()
    agent = FakeAgent(instance_root=tmp_path, llm_failover=_failover_config(tmp_path), task_manager=task_manager)
    agent.strands_runtime.strands_generation = 1
    apply = agent.apply_runtime_llm_override

    def apply_and_rebuild(*args: Any, **kwargs: Any) -> None:
        apply(*args, **kwargs)
        agent.strands_runtime.strands_generation += 1  # the real agent rebuilds its model

    agent.apply_runtime_llm_override = apply_and_rebuild  # type: ignore[method-assign]
    error = RuntimeError("rate limit from primary provider")

    # Both turns' Strands agents were built on the primary model.
    bind_turn("task_1").strands.generation = 1
    first = await model_failover_runtime.handle_provider_failure(
        agent, error=error, task_id="task_1", tool_calls_started=False
    )
    bind_turn("task_2").strands.generation = 1
    second = await model_failover_runtime.handle_provider_failure(
        agent, error=error, task_id="task_2", tool_calls_started=False
    )

    assert first is not None and first.to_candidate.key == "openai/fallback/model"
    assert second is not None and second.retry_inline
    assert (second.from_candidate.key, second.to_candidate.key) == ("litellm/primary/model", "openai/fallback/model")
    assert not model_failover_runtime.is_provider_failover_outcome(second), "no second notice"
    assert [applied[:2] for applied in agent.applied] == [("openai", "fallback/model")]
    state = _read_state(agent)
    assert not state["providers"].get("openai/fallback/model", {}).get("failures"), "the fallback did not fail"

    # A success on the old model does not count for the fallback's lease.
    turns_left = state["active_lease"]["turns_remaining"]
    model_failover_runtime.record_model_success(agent, task_id="task_2")
    assert _read_state(agent)["active_lease"]["turns_remaining"] == turns_left


@pytest.mark.asyncio
async def test_handle_provider_failure_tries_each_candidate_at_most_once_even_when_all_demoted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    agent = FakeAgent(
        instance_root=tmp_path,
        llm_failover=_failover_config(
            tmp_path,
            demotion={
                "failure_threshold": 1,
                "failure_window_seconds": 3600,
                "demotion_seconds": 86400,
            },
            fallbacks=[{"provider": "openai", "model_id": "fallback/model"}],
        ),
        task_manager=FakeTaskManager(),
    )
    tried: set[str] = set()

    # Primary fails -> demoted, switches to fallback.
    tried.add(f"{agent.model_provider}/{agent.model_id}")
    first = await model_failover_runtime.handle_provider_failure(
        agent,
        error=RuntimeError("rate limit on primary"),
        task_id="task_1",
        tool_calls_started=False,
        tried_candidates=frozenset(tried),
    )
    assert first is not None
    assert first.to_candidate.key == "openai/fallback/model"

    # Fallback fails -> now both candidates are demoted AND tried; must stop (return None).
    tried.add(f"{agent.model_provider}/{agent.model_id}")
    with caplog.at_level(logging.WARNING):
        second = await model_failover_runtime.handle_provider_failure(
            agent,
            error=RuntimeError("rate limit on fallback"),
            task_id="task_1",
            tool_calls_started=False,
            tried_candidates=frozenset(tried),
        )
    assert second is None
    assert "event=model_failover_candidates_exhausted" in caplog.text
    assert [applied[:2] for applied in agent.applied] == [("openai", "fallback/model")]


@pytest.mark.asyncio
async def test_invoke_model_terminates_after_exhausting_failover_candidates_and_caps_loop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from collections import deque
    from dataclasses import replace

    from custom_agents.sdk.strands.turn import MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from tests.test_runtime_owner_boundaries import build_turn_owner

    agent = FakeAgent(
        instance_root=tmp_path,
        llm_failover=_failover_config(
            tmp_path,
            demotion={
                "failure_threshold": 1,
                "failure_window_seconds": 3600,
                "demotion_seconds": 86400,
            },
            fallbacks=[{"provider": "openai", "model_id": "fallback/model"}],
        ),
        task_manager=FakeTaskManager(),
    )
    invoked_models: list[str] = []

    async def always_rate_limited(prompt, **kwargs):
        _ = (prompt, kwargs)
        invoked_models.append(f"{agent.model_provider}/{agent.model_id}")
        raise RuntimeError("rate limit from provider")

    executor, _ = build_turn_owner(
        invoke=always_rate_limited,
        guidance=deque([""]),
        committed=[],
        cleared=[],
    )
    base_settings = executor.read_settings()
    executor.read_settings = lambda: replace(
        base_settings,
        model_provider=agent.model_provider,
        model_id=agent.model_id,
    )
    executor.effects = replace(
        executor.effects,
        should_notify_user=lambda: False,
        handle_provider_failure=lambda **kwargs: model_failover_runtime.handle_provider_failure(
            agent, **kwargs
        ),
    )
    executor.tasks = replace(
        executor.tasks,
        get_task_info=lambda _task_id: None,
    )
    task = Task(
        task_id="task_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Run bounded failover",
    )

    with pytest.raises(RuntimeError, match="rate limit from provider"):
        await executor.process_llm_interaction(task, MessageHeader(), MessageMeta())

    # Each candidate (primary + fallback) was tried exactly once, then the error propagated.
    assert invoked_models == ["litellm/primary/model", "openai/fallback/model"]

    # Defensive upper bound stops even an unbounded mocked failover handler.
    loop_calls = 0

    async def always_fail(prompt, **kwargs):
        nonlocal loop_calls
        _ = (prompt, kwargs)
        loop_calls += 1
        raise RuntimeError("persistent provider outage")

    infinite_outcome = model_failover_runtime.ModelFailoverOutcome(
        from_candidate=model_failover_runtime.ModelCandidate("litellm", "primary/model"),
        to_candidate=model_failover_runtime.ModelCandidate("openai", "fallback/model"),
        notice="Switching",
        retry_inline=True,
        requeue_required=False,
    )

    async def unbounded_failover(**_kwargs: Any):
        return infinite_outcome

    bounded_executor, _ = build_turn_owner(
        invoke=always_fail,
        guidance=deque([""]),
        committed=[],
        cleared=[],
    )
    bounded_executor.effects = replace(
        bounded_executor.effects,
        should_notify_user=lambda: False,
        handle_provider_failure=unbounded_failover,
    )
    bounded_executor.tasks = replace(
        bounded_executor.tasks,
        get_task_info=lambda _task_id: None,
    )

    with caplog.at_level(logging.WARNING), pytest.raises(
        RuntimeError, match="persistent provider outage"
    ):
        await bounded_executor.process_llm_interaction(task, MessageHeader(), MessageMeta())

    assert loop_calls == MAX_STRANDS_INVOCATION_ATTEMPTS_PER_TURN
    assert "event=strands_invocation_attempt_limit_reached" in caplog.text


@pytest.mark.asyncio
async def test_requeue_task_after_failover_caps_requeues_and_resets_after_completed_turn(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from custom_agents.turn_work_notes import ENDED_BY_WAIT, TURN_WORK_EVENT, note_details
    from custom_messages.contracts.task_v1 import BUBBLED_ENTRY_ID_KEY, TaskHistoryEntry
    from custom_messages.enums import TaskHistoryType

    task_manager = FakeTaskManager()
    history_entries: list[TaskHistoryEntry] = []
    task_manager.info.task.execution_history = history_entries

    orig_append = task_manager.append_history_entry

    def append_and_record(task_id: str, message: str, **kwargs: Any) -> None:
        orig_append(task_id, message, **kwargs)
        history_entries.append(
            TaskHistoryEntry(
                summary=message,
                entry_type=kwargs.get("entry_type", TaskHistoryType.ERROR_EVENT),
                details=kwargs.get("details"),
            )
        )

    task_manager.append_history_entry = append_and_record  # type: ignore[method-assign]

    # Two configured candidates (primary + 1 fallback) => requeue budget of 2.
    agent = FakeAgent(
        instance_root=tmp_path,
        llm_failover=_failover_config(
            tmp_path,
            fallbacks=[{"provider": "openai", "model_id": "fallback/model"}],
        ),
        task_manager=task_manager,
    )
    outcome = model_failover_runtime.ModelFailoverOutcome(
        from_candidate=model_failover_runtime.ModelCandidate("litellm", "primary/model"),
        to_candidate=model_failover_runtime.ModelCandidate("openai", "fallback/model"),
        notice="Switching",
        retry_inline=False,
        requeue_required=True,
    )
    error = RuntimeError("provider overloaded after tool call")

    # A bubbled subtask requeue event must NOT count toward this task's budget.
    history_entries.append(
        TaskHistoryEntry(
            summary="child requeue",
            entry_type=TaskHistoryType.SUBTASK_EVENT,
            details={
                "event": "model_provider_failover_requeue",
                BUBBLED_ENTRY_ID_KEY: "child_1",
            },
        )
    )

    assert await model_failover_runtime.requeue_task_after_failover(
        agent, task_id="task_1", outcome=outcome, error=error
    )
    assert await model_failover_runtime.requeue_task_after_failover(
        agent, task_id="task_1", outcome=outcome, error=error
    )

    # Third consecutive requeue exceeds len(candidates)=2 and stops requeuing.
    with caplog.at_level(logging.WARNING):
        allowed = await model_failover_runtime.requeue_task_after_failover(
            agent, task_id="task_1", outcome=outcome, error=error
        )
    assert allowed is False
    assert len(task_manager.enqueued) == 2
    assert "event=model_failover_requeue_budget_exhausted" in caplog.text

    # After a normal completed turn that waited, a new outage gets a fresh requeue budget.
    history_entries.append(
        TaskHistoryEntry(
            summary="completed turn",
            entry_type=TaskHistoryType.TASK_EVENT,
            details={
                **note_details(
                    tool_calls=[],
                    sent=["delegated subtask"],
                    started_wait=True,
                    ended_by=ENDED_BY_WAIT,
                ),
                "event": TURN_WORK_EVENT,
            },
        )
    )
    assert await model_failover_runtime.requeue_task_after_failover(
        agent, task_id="task_1", outcome=outcome, error=error
    )
    assert len(task_manager.enqueued) == 3

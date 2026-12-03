import logging
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from strands.types.exceptions import EventLoopException, MaxTokensReachedException

from custom_agents.provider_error_runtime import (
    PROVIDER_TIMEOUT_USER_MESSAGE,
    ProviderTimeoutError,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _task_error_response_errors
from custom_agents.turn_failure_runtime import (
    INTERNAL_FAULT_MESSAGE,
    INTERNAL_FAULT_MESSAGE_WITH_TASK,
    fail_task_after_turn_error,
    task_runtime_error_message,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType


def test_max_tokens_error_is_safe_and_actionable() -> None:
    error = MaxTokensReachedException(
        "Partial message was retained. See https://strandsagents.com/internal-details"
    )

    rendered = task_runtime_error_message(error)

    assert "output limit" in rendered
    assert "split it into steps" in rendered
    assert "strandsagents.com" not in rendered
    assert "Partial message was retained" not in rendered


def test_provider_timeout_error_is_safe_and_retryable() -> None:
    rendered = task_runtime_error_message(ProviderTimeoutError())

    assert rendered == PROVIDER_TIMEOUT_USER_MESSAGE
    assert "Please try again" in rendered
    assert "Runtime error:" not in rendered


def test_error_response_replaces_timestamped_terminal_duplicate() -> None:
    rendered = _task_error_response_errors(
        [
            "Earlier task warning.",
            "2026-08-22T03:56:02.379021+00:00: "
            + PROVIDER_TIMEOUT_USER_MESSAGE,
        ],
        PROVIDER_TIMEOUT_USER_MESSAGE,
    )

    assert rendered == ["Earlier task warning.", PROVIDER_TIMEOUT_USER_MESSAGE]


def test_unmapped_exception_returns_plain_message_without_secret_details() -> None:
    secret_path = "/var/lib/ua/private/runtime.db"
    secret_url = "https://api.example.test/v1/items?api_key=sk-secret-999"
    secret_sql = "SELECT token FROM credentials WHERE id = 1"
    error = sqlite3.OperationalError(f"failed opening {secret_path} via {secret_url}: {secret_sql}")

    with_task = task_runtime_error_message(error, task_id="task-42")
    without_task = task_runtime_error_message(error)

    assert with_task == INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="OperationalError",
        task_id="task-42",
    )
    assert without_task == INTERNAL_FAULT_MESSAGE.format(error_type="OperationalError")
    for rendered in (with_task, without_task):
        assert "Runtime error:" not in rendered
        assert secret_path not in rendered
        assert secret_url not in rendered
        assert "sk-secret-999" not in rendered
        assert secret_sql not in rendered


def test_event_loop_wrapper_reports_inner_error_type_without_leaking_text() -> None:
    secret_path = "/var/lib/ua/private/runtime.db"
    secret_sql = "SELECT token FROM credentials WHERE id = 1"
    inner = sqlite3.OperationalError(f"failed opening {secret_path}: {secret_sql}")
    wrapped = EventLoopException(inner)

    rendered = task_runtime_error_message(wrapped, task_id="task-wrap-1")

    assert rendered == INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="OperationalError",
        task_id="task-wrap-1",
    )
    assert "EventLoopException" not in rendered
    assert secret_path not in rendered
    assert secret_sql not in rendered

    # Unrelated __context__ on non-EventLoopException errors is never unwrapped.
    try:
        try:
            raise KeyError("earlier unrelated error")
        except KeyError:
            raise RuntimeError("outer failure text")
    except RuntimeError as contextual:
        contextual_rendered = task_runtime_error_message(contextual, task_id="task-ctx-1")
    assert contextual_rendered == INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="RuntimeError",
        task_id="task-ctx-1",
    )
    assert "KeyError" not in contextual_rendered
    assert "outer failure text" not in contextual_rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("requester_type", [RequesterType.USER_REQUESTER, RequesterType.AGENT_REQUESTER])
async def test_fail_task_after_turn_error_sanitizes_reply_for_user_and_agent_and_keeps_log(
    tmp_path, caplog: pytest.LogCaptureFixture, requester_type: RequesterType
) -> None:
    secret_path = "/var/lib/ua/private/runtime.db"
    secret_url = "https://api.example.test/v1/items?api_key=sk-secret-999"
    secret_sql = "SELECT token FROM credentials WHERE id = 1"
    error = sqlite3.OperationalError(f"failed opening {secret_path} via {secret_url}: {secret_sql}")
    task_id = f"task-err-{requester_type.value}"

    manager = TaskManager(db_path=str(tmp_path / "manager.db"))
    manager.set_owner_identity("agent-1", "TeamLead", "team-1", "TeamArchitect")
    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="run query")
    meta = MessageMeta(
        from_agent_name="caller",
        requester_type=requester_type,
        is_response_requested=True,
        conversation_id="conv-1",
    )
    assert manager.add_task(task, MessageHeader(from_agent_id="caller"), meta, owner_person_id=None)
    assert manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, "2026-12-03T00:00:00+00:00")
    task_info = manager.get_task_info(task_id)
    assert task_info is not None

    send_error = AsyncMock()
    agent = SimpleNamespace(
        id="agent-1",
        team_id="team-1",
        named_agent_type="TeamArchitect",
        task_manager=manager,
        _logger=logging.getLogger("test.turn_failure_sanitization"),
        _conversation_store=None,
        _conversation_compactor=None,
        _conversation_artifact_offloader=None,
        _conversation_summary_generator=None,
        _notify_context_after_turn=AsyncMock(),
        _send_task_error_response=send_error,
        _custody_release=None,
    )

    with caplog.at_level(logging.ERROR):
        await fail_task_after_turn_error(agent, task_id, task_info, error)

    expected = INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="OperationalError",
        task_id=task_id,
    )
    send_error.assert_awaited_once()
    sent_error_text = send_error.await_args.args[3]
    assert sent_error_text == expected
    for leaked in (secret_path, secret_url, "sk-secret-999", secret_sql):
        assert leaked not in sent_error_text
        assert leaked in caplog.text

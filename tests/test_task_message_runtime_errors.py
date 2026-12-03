import logging
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from strands.types.exceptions import EventLoopException, MaxTokensReachedException

from custom_agents.openai_codex_auth import OpenAICodexAuthError
from custom_agents.provider_error_runtime import (
    PROVIDER_TIMEOUT_USER_MESSAGE,
    ProviderConnectivityError,
    ProviderTimeoutError,
)
from custom_agents import strands_agent as strands_agent_module
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import _task_error_response_errors
from custom_agents.turn_failure_runtime import (
    INTERNAL_FAULT_MESSAGE,
    INTERNAL_FAULT_MESSAGE_WITH_TASK,
    fail_task_after_turn_error,
    task_runtime_error_message,
)
from custom_agents.xai_oauth_auth import XAIOAuthError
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


def test_provider_connectivity_error_preserves_documented_message() -> None:
    """F3: ProviderConnectivityError's settings-built setup guidance reaches the person intact."""
    expected = (
        "Model provider connectivity/configuration failure for litellm/some-model: the model request failed "
        "while establishing the provider connection. Check llm.litellm_api_base and any LITELLM_API_BASE override "
        "from inside the UA runtime. The endpoint uses localhost; in Docker, localhost is the UA container itself."
    )
    rendered = task_runtime_error_message(ProviderConnectivityError(expected), task_id="task-conn-1")

    assert rendered == expected
    assert "Check llm.litellm_api_base" in rendered
    assert "internal fault" not in rendered
    assert "Runtime error:" not in rendered

    # OAuth errors can carry host paths or URLs, so they remain sanitized.
    codex_err = OpenAICodexAuthError(
        "No file-based Codex OAuth tokens found at /home/alice/.codex/auth.json.",
        code="openai_codex_import_missing_tokens",
        relogin_required=True,
    )
    xai_err = XAIOAuthError(
        "xAI OAuth token_endpoint must use HTTPS on x.ai; got 'https://evil.invalid/tok'.",
        code="xai_oauth_endpoint_invalid",
    )
    codex_rendered = task_runtime_error_message(codex_err, task_id="task-oauth-1")
    xai_rendered = task_runtime_error_message(xai_err, task_id="task-oauth-2")
    assert codex_rendered == INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="OpenAICodexAuthError", task_id="task-oauth-1"
    )
    assert "/home/alice/.codex/auth.json" not in codex_rendered
    assert xai_rendered == INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="XAIOAuthError", task_id="task-oauth-2"
    )
    assert "evil.invalid" not in xai_rendered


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
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    requester_type: RequesterType,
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

    monkeypatch.setattr(
        strands_agent_module,
        "resolve_outgoing_routing",
        AsyncMock(return_value="caller_route"),
    )
    monkeypatch.setattr(
        strands_agent_module,
        "send_rejection_claim",
        AsyncMock(),
    )
    send_message = AsyncMock()
    agent = SimpleNamespace(
        id="agent-1",
        name="TeamLead",
        team_id="team-1",
        named_agent_type="TeamArchitect",
        task_manager=manager,
        team_comms=SimpleNamespace(send_message=send_message),
        named_agent_type_queue_map={},
        _agent_id_by_name={},
        _record_runtime_repair_anomaly=lambda *_args, **_kwargs: None,
        _extract_team_id_from_routing_value=lambda _routing_key: None,
        _logger=logging.getLogger("test.turn_failure_sanitization"),
        _conversation_store=None,
        _conversation_compactor=None,
        _conversation_artifact_offloader=None,
        _conversation_summary_generator=None,
        _notify_context_after_turn=AsyncMock(),
        _custody_release=None,
    )
    agent._send_task_error_response = strands_agent_module.UniversalAgent._send_task_error_response.__get__(
        agent, SimpleNamespace
    )

    with caplog.at_level(logging.ERROR):
        await fail_task_after_turn_error(agent, task_id, task_info, error)

    expected = INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="OperationalError",
        task_id=task_id,
    )
    # Stored task errors (on the failed task and in the task archive) carry only the plain message.
    assert task_info.task.errors
    assert any(expected in item for item in task_info.task.errors)
    archived = manager.get_task_from_db(task_id)
    assert archived is not None
    archived_errors = list(archived["main_task"].errors or [])
    assert any(expected in item for item in archived_errors)
    stored_errors_text = "\n".join([*task_info.task.errors, *archived_errors])

    # Real _send_task_error_response builds a sanitized Task response envelope.
    send_message.assert_awaited_once()
    reply_task = send_message.await_args.kwargs["message"].msg_content
    assert isinstance(reply_task, Task)
    assert reply_task.answer == expected
    assert reply_task.errors
    assert expected in reply_task.errors
    assert all(expected in item for item in reply_task.errors)
    serialized_reply = reply_task.model_dump_json()

    for leaked in (secret_path, secret_url, "sk-secret-999", secret_sql):
        assert leaked not in stored_errors_text
        assert leaked not in serialized_reply
        assert leaked in caplog.text

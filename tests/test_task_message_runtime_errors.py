import logging
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from custom_agents import strands_agent as strands_agent_module
from custom_agents.task_manager import TaskManager
from custom_agents.turn_failure_runtime import (
    INTERNAL_FAULT_MESSAGE,
    INTERNAL_FAULT_MESSAGE_WITH_TASK,
    fail_task_after_turn_error,
    task_runtime_error_message,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType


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

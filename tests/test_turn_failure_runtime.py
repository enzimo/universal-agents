"""A task never keeps the execution slot after its turn is gone.

Covers ``custom_agents.turn_failure_runtime``: the guard that ends an
IN_PROGRESS task holding the slot with no turn running (the owner's queue
stall of 2026-09-28), the RETRYING state it must leave alone, and a
resume-with-directive turn that raises (it used to keep the slot as well).
The sequence through a real agent is in ``test_live_setup_wait_queue``.
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import pytest
from test_turn_action_outbox import _make_agent, _make_task_manager, _now

from custom_agents.turn_failure_runtime import ORPHANED_SLOT_MESSAGE
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType


def _add(manager, task_id: str) -> Task:
    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=task_id)
    meta = MessageMeta(
        from_agent_name="person",
        requester_type=RequesterType.USER_REQUESTER,
        is_response_requested=True,
        msg_correlation_id=f"corr_{task_id}",
        conversation_id="conv_1",
    )
    assert manager.add_task(task, MessageHeader(from_agent_id="gateway", response_routing_key="chat"), meta, owner_person_id=None)
    return task


def _hold_slot(manager, task_id: str, state: ProgressState) -> None:
    """A task that took the slot for a turn that is no longer running."""

    assert manager.get_next_task_to_process() == task_id
    assert manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, _now())
    if state != ProgressState.IN_PROGRESS:
        assert manager.update_main_task_state(task_id, state, _now())


def _sent_errors(agent) -> dict[str, list[str]]:
    errors = {}
    for call in agent.team_comms.send_message.await_args_list:
        content = call.kwargs["message"].msg_content
        if isinstance(content, Task) and content.task_state[-1][0] == ProgressState.FAILED:
            errors[content.task_id] = list(content.errors or [])
    return errors


@pytest.mark.asyncio
async def test_an_orphaned_in_progress_task_is_ended_and_the_queue_moves(tmp_path, caplog) -> None:
    manager = _make_task_manager(tmp_path)
    _add(manager, "task_orphan")
    _hold_slot(manager, "task_orphan", ProgressState.IN_PROGRESS)
    _add(manager, "task_next")
    agent = _make_agent(tmp_path, task_manager=manager)
    ran = []

    async def answer(msg_content, msg_header, msg_meta):
        ran.append(msg_content.task_id)
        return msg_content.model_copy(update={"task_type": MessageMetaType.RESPONSE, "answer": "done"})

    object.__setattr__(agent, "process_llm_interaction", answer)
    object.__setattr__(agent, "apply_task_processing_result", AsyncMock())
    assert not manager.can_start_new_task(), "the orphan blocks the queue before the guard"

    with caplog.at_level(logging.ERROR):
        assert await agent.check_and_process_next_task() is True

    assert ran == ["task_next"]
    assert manager.get_task_info("task_orphan") is None, "ended and archived"
    assert _sent_errors(agent)["task_orphan"] == [ORPHANED_SLOT_MESSAGE]
    assert any(
        "event=execution_slot_orphaned" in record.getMessage() and "task_orphan" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_a_task_waiting_for_an_outbox_retry_keeps_the_slot(tmp_path, caplog) -> None:
    manager = _make_task_manager(tmp_path)
    _add(manager, "task_retrying")
    _hold_slot(manager, "task_retrying", ProgressState.RETRYING)
    _add(manager, "task_next")
    agent = _make_agent(tmp_path, task_manager=manager)
    object.__setattr__(agent, "process_llm_interaction", AsyncMock())

    assert await agent.check_and_process_next_task() is False

    agent.process_llm_interaction.assert_not_awaited()
    assert manager.get_task_info("task_retrying").state == ProgressState.RETRYING
    assert not any("execution_slot_orphaned" in record.getMessage() for record in caplog.records)


def test_provider_connectivity_error_preserves_documented_message_and_oauth_stays_sanitized() -> None:
    """PR #256: ProviderConnectivityError passes through intact while OAuth errors stay sanitized."""

    from custom_agents.openai_codex_auth import OpenAICodexAuthError
    from custom_agents.provider_error_runtime import ProviderConnectivityError
    from custom_agents.turn_failure_runtime import (
        INTERNAL_FAULT_MESSAGE_WITH_TASK,
        task_runtime_error_message,
    )
    from custom_agents.xai_oauth_auth import XAIOAuthError

    expected = (
        "Model provider connectivity/configuration failure for litellm/some-model: the model request failed "
        "while establishing the provider connection. Check llm.litellm_api_base and any LITELLM_API_BASE override "
        "from inside the UA runtime."
    )
    rendered = task_runtime_error_message(ProviderConnectivityError(expected), task_id="task-conn-1")
    assert rendered == expected
    assert "internal fault" not in rendered
    assert "Runtime error:" not in rendered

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


def test_unmapped_and_event_loop_exceptions_return_plain_message_without_secret_details() -> None:
    """PR #256: unmapped exceptions emit plain messages without paths, URLs, or SQL; EventLoopException unwraps."""

    import sqlite3

    from strands.types.exceptions import EventLoopException

    from custom_agents.turn_failure_runtime import (
        INTERNAL_FAULT_MESSAGE,
        INTERNAL_FAULT_MESSAGE_WITH_TASK,
        task_runtime_error_message,
    )

    secret_path = "/var/lib/ua/private/runtime.db"
    secret_url = "https://api.example.test/v1/items?api_key=sk-secret-999"
    secret_sql = "SELECT token FROM credentials WHERE id = 1"
    error = sqlite3.OperationalError(f"failed opening {secret_path} via {secret_url}: {secret_sql}")

    with_task = task_runtime_error_message(error, task_id="task-42")
    without_task = task_runtime_error_message(error)
    assert with_task == INTERNAL_FAULT_MESSAGE_WITH_TASK.format(error_type="OperationalError", task_id="task-42")
    assert without_task == INTERNAL_FAULT_MESSAGE.format(error_type="OperationalError")
    for rendered in (with_task, without_task):
        assert "Runtime error:" not in rendered
        for secret in (secret_path, secret_url, "sk-secret-999", secret_sql):
            assert secret not in rendered

    wrapped = EventLoopException(error)
    wrapped_rendered = task_runtime_error_message(wrapped, task_id="task-wrap-1")
    assert wrapped_rendered == INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="OperationalError", task_id="task-wrap-1"
    )
    assert "EventLoopException" not in wrapped_rendered
    assert secret_path not in wrapped_rendered

    # Unrelated __context__ on non-EventLoopException errors is never unwrapped.
    try:
        try:
            raise KeyError("earlier unrelated error")
        except KeyError:
            raise RuntimeError("outer failure text")
    except RuntimeError as contextual:
        contextual_rendered = task_runtime_error_message(contextual, task_id="task-ctx-1")
    assert contextual_rendered == INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="RuntimeError", task_id="task-ctx-1"
    )
    assert "KeyError" not in contextual_rendered
    assert "outer failure text" not in contextual_rendered


@pytest.mark.asyncio
async def test_fail_task_after_turn_error_sanitizes_stored_and_sent_errors_while_logging_raw(
    tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    """PR #256: fail_task_after_turn_error sanitizes stored/archived/sent errors while preserving raw server logs."""

    import sqlite3

    from custom_agents.turn_failure_runtime import (
        INTERNAL_FAULT_MESSAGE_WITH_TASK,
        fail_task_after_turn_error,
    )

    secret_path = "/var/lib/ua/private/runtime.db"
    secret_url = "https://api.example.test/v1/items?api_key=sk-secret-999"
    secret_sql = "SELECT token FROM credentials WHERE id = 1"
    error = sqlite3.OperationalError(f"failed opening {secret_path} via {secret_url}: {secret_sql}")

    manager = _make_task_manager(tmp_path)
    _add(manager, "task_secret_err")
    _hold_slot(manager, "task_secret_err", ProgressState.IN_PROGRESS)
    task_info = manager.get_task_info("task_secret_err")
    assert task_info is not None
    agent = _make_agent(tmp_path, task_manager=manager)

    with caplog.at_level(logging.ERROR):
        await fail_task_after_turn_error(agent, "task_secret_err", task_info, error)

    expected = INTERNAL_FAULT_MESSAGE_WITH_TASK.format(
        error_type="OperationalError", task_id="task_secret_err"
    )
    sent = _sent_errors(agent)["task_secret_err"]
    assert sent
    assert expected in sent
    assert all(expected in item for item in sent)
    archived = manager.get_task_from_db("task_secret_err")
    assert archived is not None
    archived_errors = list(archived["main_task"].errors or [])
    assert any(expected in item for item in archived_errors)
    combined_client = "\n".join([*archived_errors, *sent])
    for secret in (secret_path, secret_url, "sk-secret-999", secret_sql):
        assert secret not in combined_client
        assert secret in caplog.text

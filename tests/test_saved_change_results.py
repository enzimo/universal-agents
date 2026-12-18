"""Committed SQLite changes stay successful when a later independent step fails.

The tools run through the actual Strands decorator with gateway-signed task
contexts. Only the operation after the commit is fault-injected; assertions
check the result status, the saved record, the warning, and the log.
"""

from __future__ import annotations

import asyncio
import sqlite3

import pytest

from custom_tools.providers.schedules import create_scheduled_job, update_scheduled_job
from tests.task_work_support import set_agent_ref
from tests.change_approval_support import use_signed_contexts
from tests.test_schedule_tools import _FakeAgent
from tests.tool_result_support import sdk_tool_result, tool_json


@pytest.fixture(autouse=True)
def signed_contexts(monkeypatch):
    use_signed_contexts(monkeypatch)
    yield
    set_agent_ref(None)


def unavailable(*_args, **_kwargs):
    raise sqlite3.OperationalError("database is locked")


def run_tool(agent, tool, inputs):
    async def scenario():
        agent.turn_execution.runtime_loop = asyncio.get_running_loop()
        agent.should_exit = asyncio.Event()
        agent.pending_work.owned_tasks = set()
        try:
            result = await sdk_tool_result(tool, inputs)
            await asyncio.sleep(0)
            return result
        finally:
            agent.turn_execution.runtime_loop = None

    return asyncio.run(scenario())


@pytest.mark.parametrize("step", ["history", "worker", "wake"])
def test_saved_schedule_creation_returns_its_id_and_warning(
    tmp_path, monkeypatch, caplog, step
):
    agent = _FakeAgent(str(tmp_path / "schedules.db"))
    inputs = {"instruction": "Check the build.", "interval_seconds": 60}
    if step == "history":
        monkeypatch.setattr(agent.task_manager, "append_history_entry", unavailable)
    elif step == "worker":
        inputs["worker_policy_json"] = "{}"
        monkeypatch.setattr(
            "custom_agents.system_schedule_changes.configure_worker", unavailable
        )
    else:
        monkeypatch.setattr(
            "custom_tools.providers.schedules.wake_scheduler", unavailable
        )
    set_agent_ref(agent)

    result = run_tool(agent, create_scheduled_job, inputs)

    assert result["status"] == "success", result
    payload = tool_json(result)
    saved = agent.stores.schedule_store.get_scheduled_message(payload["schedule_id"])
    assert saved is not None and saved.payload.problem_statement == "Check the build."
    assert len(agent.stores.schedule_store.get_all()) == 1
    assert saved.enabled is (step != "worker")
    assert payload["schedule_id"] in payload["warnings"][0]
    assert "Do not repeat the change" in payload["warnings"][0]
    assert "event=change_followup_failed" in caplog.text
    assert f"record_id={payload['schedule_id']}" in caplog.text
    if step == "history":
        assert agent.pending_work.scheduler_wake.was_set, (
            "failed history must not skip the scheduler wake"
        )


def test_expiring_a_schedule_is_a_successful_change(tmp_path):
    agent = _FakeAgent(str(tmp_path / "schedules.db"))
    set_agent_ref(agent)
    created = tool_json(
        create_scheduled_job(instruction="Check once.", interval_seconds=60)
    )

    result = run_tool(
        agent,
        update_scheduled_job,
        {
            "schedule_id": created["schedule_id"],
            "expected_record_digest": created["record_digest"],
            "expires_at_utc": "2000-01-01T00:00:00+00:00",
        },
    )

    assert result["status"] == "success", result
    payload = tool_json(result)
    assert payload["updated"] is True and payload["removed_by_expiration"] is True
    assert agent.stores.schedule_store.get_scheduled_message(created["schedule_id"]) is None

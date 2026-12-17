"""A model's schedule action only creates, and schedule edits need the version the model read.

Real SQLite and PostgreSQL schedule stores, the real turn-action outbox of a
TeamArchitect and the real schedule tools. Before this change:

- the model's ``schedule_message`` action accepted a ``schedule_id`` and saved
  over the stored schedule with that id, owner included, so one person's
  request could replace another person's schedule (a worker's model could
  send it too);
- the schedule tools started from the schedule as it was when the call ran,
  so a change a model based on an earlier read silently overwrote a newer
  change another request had made meanwhile.

Now the action always creates a new schedule under an id the runtime assigns,
and never changes a stored one. The schedule tools return each schedule's
``record_digest`` (``schedule_listing_digest``) and update, pause, resume,
disable and remove require it back as ``expected_record_digest``; a schedule
that changed since is refused with ``changed_since_read``. The digest leaves
out what the scheduler changes on its own (a repeating schedule's next run
time, run notes, claims and the remaining count), so runs never make a read
stale.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from custom_agents.conversation_store import ConversationStore
from custom_agents.schedule_store import ScheduleStore, schedule_record_digest
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    ChangeRefusal,
    MessageMetaType,
    ProgressState,
    RequesterType,
    ScheduleManagementClass,
)
from custom_tools.providers.schedules import (
    disable_scheduled_job,
    list_scheduled_jobs,
    pause_scheduled_job,
    remove_scheduled_job,
    resume_scheduled_job,
    update_scheduled_job,
)
from tests.task_work_support import set_agent_ref
from storage.config import resolve_storage_settings
from tests.broker_access_support import signed_task_token
from tests.change_approval_support import use_signed_contexts
from tests.tool_result_support import tool_json
from custom_agents import turn_action_outbox_runtime

TEAM = "team_1"
PERSON_A = "person_a"
PERSON_B = "person_b"
HOUR = timedelta(hours=1)


@pytest.fixture(autouse=True)
def _signed_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    use_signed_contexts(monkeypatch)
    import custom_tools.registry  # noqa: F401  (the trusted tool registry the tools normalize against)


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ]
)
def storage(tmp_path: Path, request: pytest.FixtureRequest):
    """The schedule store's settings: SQLite, or a fresh schema in a disposable PostgreSQL database."""

    if request.param == "sqlite":
        yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "schedules.db")}})
        return
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to a disposable database to run the PostgreSQL schedule edit checks.")
    schema = "schedule_edits_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture
def store(storage) -> ScheduleStore:
    return ScheduleStore(storage_settings=storage, default_cron_timezone="UTC")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _person_schedule(owner: str, instruction: str, **changes: Any) -> ScheduledMessage:
    fields: dict[str, Any] = dict(
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement=instruction),
        payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=owner)),
        interval_ms=3_600_000,
        repeat_count=None,
        next_fire_at=(_now() + HOUR).isoformat(),
        claim_team_id=TEAM,
        claim_named_agent_type="TeamArchitect",
    )
    fields.update(changes)
    return ScheduledMessage(**fields)


# -- the model's schedule_message action only creates ----------------------------------


def _lead(tmp_path: Path, store: ScheduleStore):
    """A TeamArchitect with a real task manager and outbox; its model is never called."""

    from custom_agents.strands_agent import UniversalAgent

    manager = TaskManager(db_path=str(tmp_path / "manager.db"), logger=logging.getLogger("test.schedule_edits"))
    manager.set_owner_identity("agent_lead", agent_name="lead", team_id=TEAM, named_agent_type="TeamArchitect")
    with (
        patch("custom_agents.strands_agent.Agent"),
        patch("custom_agents.strands_agent.UniversalAgent.configure_model", return_value=MagicMock()),
    ):
        agent = UniversalAgent(
            role="Manager",
            tools=[],
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            is_team_lead=True,
            task_manager=manager,
            id="agent_lead",
            instance_root=str(tmp_path / "instance"),
        )
    agent.team_comms = SimpleNamespace(send_message=AsyncMock(return_value=1))
    agent.stores.schedule_store = store
    set_agent_ref(agent)
    return agent


def _persons_running_task(agent: Any, person: str) -> tuple[Task, MessageHeader, MessageMeta]:
    task = Task(task_id=f"task_{person}", task_type=MessageMetaType.REQUEST, problem_statement="Set a reminder.")
    header = MessageHeader(from_agent_id="gateway", response_routing_key="gateway")
    meta = MessageMeta(
        from_agent_name=person,
        requester_type=RequesterType.USER_REQUESTER,
        is_response_requested=True,
        msg_correlation_id=f"corr_{person}",
        conversation_id=f"conv_{person}",
        gateway_context=GatewayContext(
            canonical_user_id=person,
            session_key=f"session_{person}",
            task_context=signed_task_token(person, team_id=TEAM, roles=("owner",)),
        ),
    )
    manager = agent.task_manager
    assert manager.add_task(task, header, meta, owner_person_id=None)
    assert manager.get_next_task_to_process() == task.task_id
    assert manager.update_main_task_state(task.task_id, ProgressState.IN_PROGRESS, _now().isoformat())
    return task, header, meta


def _schedule_action(**scheduled_message: Any) -> dict[str, Any]:
    return {
        "actions": [
            {
                "action_type": "schedule_message",
                "scheduled_message": {
                    "payload": {"problem_statement": "Remind person B to call the bank."},
                    "interval_ms": 60_000,
                    **scheduled_message,
                },
            },
            {"action_type": "task_response", "task": {"answer": "Saved the reminder."}},
        ]
    }


def _owned_by(store: ScheduleStore, person: str) -> list[ScheduledMessage]:
    rows = [row for row in store.get_all() if row.get("owner_canonical_user_id") == person]
    return [store.get_scheduled_message(row["schedule_id"]) for row in rows]


def test_a_schedule_action_never_replaces_a_stored_schedule(tmp_path: Path, store: ScheduleStore, caplog) -> None:
    """Even a runtime action that carries another person's schedule id leaves that schedule as it is.

    The model can no longer give an id, so this action reaches the outbox only
    through the runtime's own decision forms; the outbox still never saves over
    a stored schedule.
    """

    agent = _lead(tmp_path, store)
    schedule_a = _person_schedule(PERSON_A, "Remind person A to water the plants.")
    store.add(schedule_a)
    before = schedule_record_digest(store.get_scheduled_message(schedule_a.schedule_id))
    task, header, meta = _persons_running_task(agent, PERSON_B)
    runtime_form = _schedule_action(schedule_id=schedule_a.schedule_id)
    runtime_form["actions"][0]["scheduled_message"]["payload"]["task_type"] = "request"
    runtime_form["actions"][1]["task"]["task_type"] = "response"
    decision = turn_action_outbox_runtime._turn_decision_from_structured_output(agent, runtime_form)

    with caplog.at_level(logging.WARNING):
        asyncio.run(
            turn_action_outbox_runtime._execute_turn_decision_outbox(
                agent,
                decision=decision, incoming_content=task, incoming_header=header, incoming_meta=meta,
            )
        )

    kept = store.get_scheduled_message(schedule_a.schedule_id)
    assert kept.payload.problem_statement == "Remind person A to water the plants."
    assert store.get_row(schedule_a.schedule_id)["owner_canonical_user_id"] == PERSON_A
    assert schedule_record_digest(kept) == before
    assert _owned_by(store, PERSON_B) == []
    assert "event=schedule_action_id_in_use" in caplog.text


# -- the schedule tools need the version the model read --------------------------------


class _ToolTaskManager:
    def __init__(self, storage_settings: Any, task_info: Any) -> None:
        from custom_agents.task_operation_runtime import TaskOperationRuntime

        self.operations_runtime = TaskOperationRuntime()
        self.storage_settings = storage_settings
        self.current_task_id = "task_current"
        self._task_info = task_info

    def get_task_info(self, task_id: str):
        return self._task_info if task_id == "task_current" else None

    def append_history_entry(self, *args: Any, **kwargs: Any) -> None:
        return None

    @property
    def objective_coordinator(self):
        return SimpleNamespace(get_task_objective_id=lambda _task_id: None)


class _ToolAgent:
    """TeamArchitect working on one person's gateway-signed request (one request of that person)."""

    def __init__(self, tmp_path: Path, store: ScheduleStore, person: str = PERSON_A) -> None:
        from storage.change_ledger import ChangeRequestStore

        token = signed_task_token(person, team_id=TEAM, roles=("owner",), root_task_id="task_current")
        ChangeRequestStore(store._storage_settings).open(
            team_id=TEAM,
            request_id=token.bound_to.request_id,
            person_id=person,
            now=_now(),
        )
        context = GatewayContext(
            canonical_user_id=person,
            user_id=person,
            session_key=f"session_{person}",
            chat_id=f"chat_{person}",
            channel_name="telegram",
            task_context=token,
        )
        task_info = SimpleNamespace(
            header=MessageHeader(from_agent_id="gateway", to_routing_path="agent_lead", response_routing_key="gateway", agent_signature=""),
            meta=MessageMeta(
                from_agent_name=person,
                conversation_id=f"conv_{person}",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=context,
            ),
            task=Task(task_id="task_current", task_type=MessageMetaType.REQUEST, problem_statement="Schedules"),
        )
        self.task_manager = _ToolTaskManager(store._storage_settings, task_info)
        from custom_agents.agent_runtime_state import AgentPendingWorkState, AgentStoreRegistry

        # The tool calls below are this request's own turn.
        self.test_task_id = "task_current"
        self.stores = AgentStoreRegistry(
            schedule_store=store,
            conversation_store=ConversationStore(
                db_path=str(tmp_path / "conversations.db"), artifacts_dir=tmp_path / "conversation_artifacts"
            ),
        )
        self.pending_work = AgentPendingWorkState(scheduler_wake=None)
        self.id = "agent_lead"
        self.name = "lead"
        self.team_id = TEAM
        # TeamArchitect's own changes are not reported to itself.
        self.named_agent_type = "TeamArchitect"
        self.is_team_lead = True
        self.authorization_config = {"enabled": False}
        self.logger = logging.getLogger("test.schedule_edits.tools")


def _call(agent: _ToolAgent, tool: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
    set_agent_ref(agent)
    return tool_json(tool(*args, **kwargs))


def _listed(agent: _ToolAgent, schedule_id: str) -> dict[str, Any]:
    listed = _call(agent, list_scheduled_jobs, schedule_id=schedule_id)
    assert listed["returned"] == 1, listed
    return listed["schedules"][0]


_UNTIL = (_now() + timedelta(days=1)).replace(microsecond=0).isoformat()
CHANGES = {
    "update": (update_scheduled_job, {"repeat_count": 3}, "updated"),
    "pause": (pause_scheduled_job, {"until_iso": _UNTIL}, "paused"),
    "resume": (resume_scheduled_job, {}, "resumed"),
    "disable": (disable_scheduled_job, {}, "disabled"),
    "remove": (remove_scheduled_job, {}, "removed"),
}


@pytest.mark.parametrize("action", sorted(CHANGES))
def test_a_change_based_on_an_old_read_is_refused(tmp_path: Path, store: ScheduleStore, action: str) -> None:
    """Request 1 read the schedule, request 2 changed it, then request 1 sends its change: refused."""

    request_1 = _ToolAgent(tmp_path, store)
    request_2 = _ToolAgent(tmp_path, store)
    schedule = _person_schedule(PERSON_A, "Check the feed hourly.")
    store.add(schedule)
    read_by_request_1 = _listed(request_1, schedule.schedule_id)["record_digest"]

    newer = _call(
        request_2, update_scheduled_job, schedule.schedule_id,
        expected_record_digest=read_by_request_1, instruction="Check the feed hourly and email me.",
    )
    assert newer["updated"] is True, newer

    tool, arguments, flag = CHANGES[action]
    set_agent_ref(request_1)
    raw = tool(schedule.schedule_id, expected_record_digest=read_by_request_1, **arguments)
    refused = tool_json(raw)

    assert raw["status"] == "error"
    assert refused[flag] is False and refused["reason_code"] == ChangeRefusal.CHANGED_SINCE_READ
    assert "list_scheduled_jobs" in refused["error"]
    kept = store.get_scheduled_message(schedule.schedule_id)
    assert kept is not None and kept.payload.problem_statement == "Check the feed hourly and email me."
    assert (kept.enabled, kept.paused_until, kept.repeat_count) == (True, None, None)


def test_another_persons_schedule_stays_not_found_with_its_version(tmp_path: Path, store: ScheduleStore) -> None:
    """Knowing a digest gives no way into another person's schedule."""

    schedule = _person_schedule(PERSON_B, "Person B's reminder.")
    store.add(schedule)
    digest = schedule_record_digest(store.get_scheduled_message(schedule.schedule_id))

    refused = _call(_ToolAgent(tmp_path, store, PERSON_A), remove_scheduled_job, schedule.schedule_id, expected_record_digest=digest)

    assert refused == {"schedule_id": schedule.schedule_id, "removed": False, "error": "schedule not found"}
    assert store.get_scheduled_message(schedule.schedule_id) is not None

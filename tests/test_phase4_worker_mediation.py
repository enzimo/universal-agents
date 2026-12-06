"""Phase 4 Step 4 (A1): delegated notify_user withholding and 12-purpose worker mediation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from access_catalog.catalog import load_catalog
from custom_agents.strands_parts import StrandsParts
from custom_agents.thread_records import (
    DEFAULT_THREAD_TOPOLOGY,
    TaskThreadRecord,
    TaskThreadRecordRow,
)
from custom_agents.tool_calling import CallToolHook
from custom_agents.tool_index import ToolIndexHook, callable_functions
from custom_agents.tool_loading import LoadedTools, shown_names
from custom_agents.tool_presentation import NOTIFY_USER_NAME, topology_withheld_functions, withheld_functions
from custom_agents.tool_sync import GrantToolSync, MCPServerSync, startup_tools
from custom_tools.providers.communication import notify_user
from custom_tools.providers.tool_loading import find_tools
from custom_tools.runtime_context import get_agent_ref, set_agent_ref, task_work


class _AgentRefScope:
    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._prev: Any = None

    def __enter__(self) -> Any:
        self._prev = get_agent_ref()
        set_agent_ref(self._agent)
        return self._agent

    def __exit__(self, *_exc: Any) -> None:
        set_agent_ref(self._prev)


class _FakeToolRegistry:
    def __init__(self, initial: list[Any] | None = None) -> None:
        from custom_tools.provider_contract import tool_name

        self.registry: dict[str, Any] = {}
        self.dynamic_tools: dict[str, Any] = {}
        for item in initial or ():
            self.registry[tool_name(item)] = item

    def register_dynamic_tool(self, tool_obj: Any) -> None:
        from custom_tools.provider_contract import tool_name

        name = tool_name(tool_obj)
        self.dynamic_tools[name] = tool_obj
        self.registry[name] = tool_obj


class _FakeThreadStore:
    def __init__(self, records: dict[str, TaskThreadRecord]) -> None:
        self._records = dict(records)

    def get(self, task_id: str) -> TaskThreadRecord | None:
        return self._records.get(task_id)


def _thread_record(
    *,
    task_id: str,
    origin: str,
    parent_task_id: str | None = None,
    topology: str = DEFAULT_THREAD_TOPOLOGY,
) -> TaskThreadRecord:
    now = datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc).isoformat()
    row = TaskThreadRecordRow(
        team_id="team-1",
        owner_agent_id="worker-1",
        task_id=task_id,
        requester_target="agent" if parent_task_id else "edge",
        requester_id="lead-1" if parent_task_id else "web",
        requester_role="lead" if parent_task_id else "gateway",
        person_ref="person_ref_alice",
        delivery_ref="dr_abcdefghijklmnop",
        delivery_edge="web",
        root_task_id=parent_task_id or task_id,
        parent_task_id=parent_task_id,
        origin=origin,
        authority_token_id=None,
        authority_bound_type=None,
        authority_bound_id=None,
        authority_schedule_id=None,
        topology=topology,
        intent_version=1,
        conversation_id="conv-1",
        status="open",
        created_at=now,
        updated_at=now,
    )
    return TaskThreadRecord(row=row)


def _fake_agent(
    *,
    is_team_lead: bool,
    thread_records: dict[str, TaskThreadRecord],
    tmp_path: Path,
    auth_enabled: bool = False,
    presentation: str = "full_definitions",
) -> SimpleNamespace:
    from storage.config import SqliteStorageSettings, StorageSettings

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "access.db")))
    agent = SimpleNamespace(
        id="lead-1" if is_team_lead else "worker-1",
        name="TeamLead" if is_team_lead else "Researcher",
        team_id="team-1",
        named_agent_type="TeamLead" if is_team_lead else "Researcher",
        is_team_lead=is_team_lead,
        tools=[notify_user],
        default_tools=(),
        tool_filter={"tool_presentation": presentation},
        authorization_config={"enabled": auth_enabled},
        _protocol1_work_bridge=SimpleNamespace(thread_store=_FakeThreadStore(thread_records)),
        task_manager=SimpleNamespace(
            get_task_info=lambda _tid: None,
            storage_settings=storage,
        ),
        _strands_parts=None,
    )
    return agent


@pytest.mark.parametrize(
    ("is_team_lead", "origin", "parent_task_id", "topology", "expect_withheld"),
    [
        (True, "person_request", None, "hub_and_spoke", False),
        (True, "delegation", "root-1", "hub_and_spoke", False),
        (False, "delegation", "root-1", "hub_and_spoke", True),
        (False, "delegation", None, "hub_and_spoke", True),
        (False, "schedule_run", None, "hub_and_spoke", False),
        (False, "system_work", None, "hub_and_spoke", False),
        # Delegated subtask spawned inside a schedule run is still delegated work (C25).
        (False, "schedule_run", "sched-root-1", "hub_and_spoke", True),
    ],
)
def test_notify_user_single_predicate_withholding_matrix(
    tmp_path: Path,
    is_team_lead: bool,
    origin: str,
    parent_task_id: str | None,
    topology: str,
    expect_withheld: bool,
) -> None:
    catalog = load_catalog()
    task_id = "task-active-1"
    rec = _thread_record(
        task_id=task_id,
        origin=origin,
        parent_task_id=parent_task_id,
        topology=topology,
    )
    agent = _fake_agent(is_team_lead=is_team_lead, thread_records={task_id: rec}, tmp_path=tmp_path)

    with task_work(task_id):
        topo_withheld = topology_withheld_functions(agent)
        all_withheld = withheld_functions(agent, catalog)
        shown = shown_names(agent, catalog, [NOTIFY_USER_NAME])

    if expect_withheld:
        assert NOTIFY_USER_NAME in topo_withheld
        assert NOTIFY_USER_NAME in all_withheld
        assert NOTIFY_USER_NAME not in shown
    else:
        assert NOTIFY_USER_NAME not in topo_withheld
        assert NOTIFY_USER_NAME not in all_withheld
        assert NOTIFY_USER_NAME in shown


def test_notify_user_dynamic_sync_switches_between_delegation_and_schedule_auth_off(tmp_path: Path) -> None:
    """With authorization OFF, MCPServerSync removes notify_user on delegation and restores it on schedule_run."""
    catalog = load_catalog()
    records = {
        "task-del": _thread_record(task_id="task-del", origin="delegation", parent_task_id="root-1"),
        "task-sched": _thread_record(task_id="task-sched", origin="schedule_run", parent_task_id=None),
        "task-sys": _thread_record(task_id="task-sys", origin="system_work", parent_task_id=None),
    }
    agent = _fake_agent(
        is_team_lead=False,
        thread_records=records,
        tmp_path=tmp_path,
        auth_enabled=False,
        presentation="full_definitions",
    )
    initial = startup_tools(agent, list(agent.tools))
    parts = StrandsParts(agent=None, loaded=LoadedTools(), sync=None, generation=0)
    sync = MCPServerSync(agent, [NOTIFY_USER_NAME], parts)
    parts.sync = sync
    registry = _FakeToolRegistry(initial)
    parts.agent = SimpleNamespace(tool_registry=registry)
    agent._strands_parts = parts

    assert NOTIFY_USER_NAME in registry.registry

    # Enter delegated task -> notify_user is removed from registry and hidden from find_tools/index/call_tool.
    with _AgentRefScope(agent), task_work("task-del"):
        sync.show_loaded(registry)
        assert NOTIFY_USER_NAME not in registry.registry
        assert NOTIFY_USER_NAME not in callable_functions(agent, catalog, parts)
        found = find_tools("notify")
        assert "notify_user" not in found

    # Switch to direct schedule_run -> notify_user is restored.
    with _AgentRefScope(agent), task_work("task-sched"):
        sync.show_loaded(registry)
        assert NOTIFY_USER_NAME in registry.registry
        assert NOTIFY_USER_NAME in callable_functions(agent, catalog, parts)

    # Switch to system_work -> notify_user stays present.
    with _AgentRefScope(agent), task_work("task-sys"):
        sync.show_loaded(registry)
        assert NOTIFY_USER_NAME in registry.registry


@pytest.mark.asyncio
async def test_notify_user_withheld_from_tool_index_call_tool_and_grant_sync_auth_on(tmp_path: Path) -> None:
    """With authorization ON and index mode, GrantToolSync, ToolIndexHook, and CallToolHook all withhold notify_user."""
    catalog = load_catalog()
    records = {
        "task-del": _thread_record(task_id="task-del", origin="delegation", parent_task_id="root-1"),
        "task-sched": _thread_record(task_id="task-sched", origin="schedule_run", parent_task_id=None),
    }
    agent = _fake_agent(
        is_team_lead=False,
        thread_records=records,
        tmp_path=tmp_path,
        auth_enabled=True,
        presentation="index",
    )
    parts = StrandsParts(agent=None, loaded=LoadedTools(), sync=None, generation=0)
    sync = GrantToolSync(agent, [NOTIFY_USER_NAME], parts)
    parts.sync = sync
    registry = _FakeToolRegistry([notify_user])
    parts.agent = SimpleNamespace(tool_registry=registry, system_prompt="Base prompt")
    agent._strands_parts = parts
    index_hook = ToolIndexHook(agent, parts)
    call_hook = CallToolHook(agent)

    with _AgentRefScope(agent), task_work("task-del"):
        view = sync.desired()
        assert view is not None
        assert NOTIFY_USER_NAME not in view.functions
        sync.functions.apply(registry, view.functions)
        assert NOTIFY_USER_NAME not in registry.registry
        assert NOTIFY_USER_NAME not in index_hook.current_text()

        # Attempting to invoke notify_user via call_tool is refused.
        from custom_tools.providers.tool_loading import call_tool

        event = SimpleNamespace(
            cancel_tool=False,
            selected_tool=call_tool,
            invocation_state={},
            tool_use={"name": "call_tool", "toolUseId": "tu-1", "input": {"name": "notify_user", "inputs": {"message": "hi"}}},
            agent=SimpleNamespace(tool_registry=registry),
        )
        await call_hook.before_tool_call(event)
        assert isinstance(event.cancel_tool, str) and event.cancel_tool

    # Switch to direct schedule_run -> notify_user is offered in index / callable again.
    with _AgentRefScope(agent), task_work("task-sched"):
        view_sched = sync.desired()
        assert view_sched is not None
        assert NOTIFY_USER_NAME in callable_functions(agent, catalog, parts)

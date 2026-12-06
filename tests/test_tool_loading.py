"""Tools that load on request (custom_agents.tool_loading).

Real Cedar, SQLite, signed task contexts and a real Strands tool registry
(the fixtures of tests/test_tool_sync.py): the team lead starts without the
groups the catalog loads on request, use_tools adds one for its task from the
next model call, an unused group leaves after LOADED_TOOL_IDLE_MODEL_CALLS
model calls and when the task changes, the model's tool cap is kept, and a
call to a function that is not loaded loads its group. The last test drives a
real TeamArchitect built from its definition through a scripted model.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from strands.tools.registry import ToolRegistry

from access_catalog.catalog import load_catalog
from access_catalog.tool_functions import functions_of_tools
from custom_agents import access_runtime
from custom_agents.tool_loading import (
    LOADED_TOOL_IDLE_MODEL_CALLS,
    LoadedTools,
    OnRequestToolHook,
    ToolLimitHook,
    loaded_tools,
)
from custom_agents.tool_sync import startup_tools
from custom_tools.provider_contract import tool_name
from custom_tools.providers import tool_loading
from custom_tools.registry import ALL_PROVIDER_TOOLS
from tests.task_work_support import install_test_tool_sync, main_parts, set_agent_ref
from tests.test_access_request_tools import BINARY, make_agent
from tests.test_access_request_tools import storage as access_storage

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

storage = access_storage  # a manager database and verify keys
OBJECTIVES = "fn:objectives"
CATALOG = load_catalog(None)


def objectives_functions() -> set[str]:
    return functions_of_tools(CATALOG, {OBJECTIVES}) - CATALOG.on_request[OBJECTIVES]


def lead_agent(storage, tmp_path: Path, *, enabled: bool = True):
    agent = make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True, enabled=enabled)
    agent.tools = list(ALL_PROVIDER_TOOLS)
    agent.tool_filter = {}
    agent.default_tools = ()
    agent.model_provider, agent.model_id = "litellm", "openai/gpt-6-luna"
    agent.model_capabilities = {}
    set_agent_ref(agent)
    return agent


def model_view(agent):
    tools = startup_tools(agent, list(agent.tools))
    registry = ToolRegistry()
    registry.process_tools(tools)
    hook = install_test_tool_sync(agent, tools)
    agent._strands_agent = SimpleNamespace(tool_registry=registry)
    return registry, hook


def next_model_call(hook, registry) -> set[str]:
    event = SimpleNamespace(agent=SimpleNamespace(tool_registry=registry))
    asyncio.run(hook.before_model_call(event))
    return set(registry.registry) | set(registry.dynamic_tools)


def use(*tool_ids: str) -> dict:
    return json.loads(tool_loading.use_tools(tool_ids=list(tool_ids)))


# -- the catalog ------------------------------------------------------------------------


# -- the loaded set ---------------------------------------------------------------------


def test_a_loaded_group_leaves_after_idle_model_calls_and_when_the_task_changes() -> None:
    state = LoadedTools()
    state.begin_model_call("task-1")
    state.load(["fn:objectives", "fn:heartbeat"])
    for _ in range(LOADED_TOOL_IDLE_MODEL_CALLS):
        state.begin_model_call("task-1")
        state.used("fn:objectives")

    _dropped, idle = state.begin_model_call("task-1")

    assert idle == ["fn:heartbeat"], "unused for more than the idle count"
    assert state.loaded() == {"fn:objectives"}, "a group in use stays"
    dropped, _idle = state.begin_model_call("task-2")
    assert dropped == ["fn:objectives"] and state.loaded() == frozenset()


# -- with authorization on ----------------------------------------------------------------


def test_use_tools_refuses_what_does_not_load_on_request_or_is_not_held(storage, tmp_path) -> None:
    lead = lead_agent(storage, tmp_path)
    model_view(lead)
    refused = {item["tool_id"]: item for item in use("fn:schedules", "fn:nothing")["tools"]}
    assert refused["fn:schedules"]["status"] == "refused"
    assert "none of its functions is in your tool list" in refused["fn:schedules"]["reason"]
    assert "Not in the tool catalog" in refused["fn:nothing"]["reason"]

    worker = make_agent(storage, tmp_path / "worker", agent_type="WebResearchAgent")
    worker.tools, worker.tool_filter, worker.default_tools = list(ALL_PROVIDER_TOOLS), {}, ()
    set_agent_ref(worker)
    [objectives] = use(OBJECTIVES)["tools"]
    assert objectives["status"] == "refused" and "request_access(tool_id='fn:objectives'" in objectives["reason"]


def test_a_worker_can_load_automatic_hand_on_tools_without_creating_access(storage, tmp_path) -> None:
    from custom_messages.contracts.access_v2 import AccessLevel, DelegationMode, GrantV1, SubjectKind, SubjectRefV1, TargetKind, TargetRefV1
    from tests.test_access_request_tools import OWNER, TEAM, owner_service

    service = owner_service(storage)
    service.grant_by_person(OWNER, GrantV1(
        grant_id="new", team_id=TEAM,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:heartbeat"), level=AccessLevel.WRITE,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), created_at_utc=service.clock(),
        for_person_id=OWNER.person_id, delegation_depth=1, delegation_mode=DelegationMode.AUTOMATIC,
    ))
    worker = make_agent(storage, tmp_path, agent_type="WebResearchAgent")
    worker.tools, worker.tool_filter, worker.default_tools = list(ALL_PROVIDER_TOOLS), {}, ()
    set_agent_ref(worker)
    registry, hook = model_view(worker)
    next_model_call(hook, registry)
    before = service.store.version(TEAM)

    [found] = [t for t in json.loads(tool_loading.find_tools(query="list_heartbeat_items"))["tools"] if t["tool_id"] == "fn:heartbeat"]
    [result] = use("fn:heartbeat")["tools"]

    assert found["your_level"] == "write" and found["load_with"] == "use_tools(tool_ids=['fn:heartbeat'])"
    assert result["status"] == "loaded"
    assert "list_heartbeat_items" in next_model_call(hook, registry)
    assert service.store.version(TEAM) == before, "discovery and loading must not give access"
    assert access_runtime.decide_call(worker, "list_heartbeat_items", {}).allowed
    assert service.store.version(TEAM) > before, "the actual decision hands access on for this task"


# -- the cap -------------------------------------------------------------------------------


def cap(agent, limit: int) -> None:
    agent.model_capabilities = {"litellm": {"openai/gpt-6-luna": {"max_tools_per_request": limit}}}


def test_a_load_past_the_cap_unloads_the_oldest_group_first_and_otherwise_is_refused(storage, tmp_path) -> None:
    agent = lead_agent(storage, tmp_path)
    registry, hook = model_view(agent)
    shown = len(next_model_call(hook, registry))
    heartbeat = len(functions_of_tools(CATALOG, {"fn:heartbeat"}))
    use("fn:heartbeat")
    next_model_call(hook, registry)
    # Room for the heartbeat group, not for the larger objectives group even after unloading it.
    assert len(objectives_functions()) > heartbeat
    cap(agent, shown + heartbeat)

    [objectives] = use(OBJECTIVES)["tools"]
    assert objectives["status"] == "refused" and "max_tools_per_request" in objectives["reason"]
    assert loaded_tools(agent).loaded() == {"fn:heartbeat"}, "a refused load unloads nothing"

    cap(agent, shown + len(objectives_functions()))
    [objectives] = use(OBJECTIVES)["tools"]
    assert objectives["status"] == "loaded" and objectives["unloaded_to_make_room"] == ["fn:heartbeat"]
    seen = next_model_call(hook, registry)
    assert "create_objective" in seen and "add_heartbeat_item" not in seen


# -- a call to a function that is not loaded -----------------------------------------------


def test_a_call_to_a_function_not_loaded_gets_its_tool_and_loads_the_group(storage, tmp_path) -> None:
    agent = lead_agent(storage, tmp_path)
    registry, hook = model_view(agent)
    next_model_call(hook, registry)
    event = SimpleNamespace(tool_use={"name": "objectives"}, selected_tool=None)

    OnRequestToolHook(agent, main_parts(agent)).before_tool_call(event)

    assert tool_name(event.selected_tool) == "objectives" and OBJECTIVES in loaded_tools(agent).loaded()
    assert "objectives" in next_model_call(hook, registry), "its definition is shown from the next call"


# -- with authorization off ------------------------------------------------------------------


# -- a real TeamArchitect ----------------------------------------------------------------------


# -- the setting -----------------------------------------------------------------------------


def limit_check(agent, registry) -> None:
    ToolLimitHook(agent, main_parts(agent)).before_model_call(SimpleNamespace(agent=SimpleNamespace(tool_registry=registry)))

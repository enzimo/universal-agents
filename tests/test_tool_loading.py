"""Tools that load on request (custom_agents.tool_loading).

Real Cedar, SQLite, signed task contexts and a real Strands tool registry
(the fixtures of tests/test_tool_sync.py): the team lead starts without the
groups the catalog loads on request, use_tools adds one for its task from the
next model call, loaded groups stay loaded for the active task and leave when
the task changes, the model's tool cap is kept, and a call to a function that
is not loaded loads its group. The last test drives a real TeamArchitect built
from its definition through a scripted model.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from strands.tools.registry import ToolRegistry
from strands.types.tools import ToolContext

from access_catalog.catalog import load_catalog
from access_catalog.tool_functions import functions_of_tools
from custom_agents import access_runtime, tool_loading as tool_loading_mod
from custom_agents.tool_loading import (
    LoadedTools,
    OnRequestToolHook,
    ToolLimitHook,
    loaded_tools,
)
from custom_agents.tool_sync import startup_tools
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from ua_kernel.provider_contract import tool_name
from custom_tools.providers import tool_loading
from custom_tools.registry import ALL_PROVIDER_TOOLS
from tests.task_work_support import bind_task, install_test_tool_sync, main_parts, set_agent_ref
from storage.access_repository import AccessRepository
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
    agent.tool_filter = {"tool_presentation": "full_definitions"}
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
    agent.strands_runtime.strands_agent = SimpleNamespace(tool_registry=registry)
    return registry, hook


def next_model_call(hook, registry) -> set[str]:
    event = SimpleNamespace(agent=SimpleNamespace(tool_registry=registry))
    asyncio.run(hook.before_model_call(event))
    return set(registry.registry) | set(registry.dynamic_tools)


def use(*tool_ids: str) -> dict:
    return json.loads(tool_loading.use_tools(tool_ids=list(tool_ids)))


# -- the catalog ------------------------------------------------------------------------


# -- the loaded set ---------------------------------------------------------------------


def test_a_loaded_group_stays_loaded_for_the_active_task_and_leaves_on_task_change() -> None:
    assert not hasattr(tool_loading_mod, "LOADED_TOOL_IDLE_MODEL_CALLS")
    state = LoadedTools()
    assert state.begin_model_call("task-1") == []
    state.load(["fn:objectives", "fn:heartbeat"])
    for _ in range(15):
        assert state.begin_model_call("task-1") == []
        state.used("fn:objectives")

    assert state.loaded() == {"fn:objectives", "fn:heartbeat"}, (
        "loaded groups stay loaded for the active task rather than unloading on idle count"
    )
    assert state.by_least_recent() == ["fn:heartbeat", "fn:objectives"], (
        "LRU tracking stays intact for max_tools_per_request cap eviction"
    )
    dropped = state.begin_model_call("task-2")
    assert dropped == ["fn:heartbeat", "fn:objectives"] and state.loaded() == frozenset()


def test_build_strands_parts_enables_sort_tools_and_orders_specs_deterministically(
    storage,
    tmp_path: Path,
) -> None:
    from strands import Agent, tool

    from custom_agents.strands_agent_builder import build_strands_parts
    from tests.test_call_tool import ScriptedStepsModel

    captured_kwargs: dict[str, object] = {}

    class CapturingAgent:
        def __init__(
            self,
            *,
            system_prompt: str = "",
            tools: list | None = None,
            model: object = None,
            conversation_manager: object = None,
            callback_handler: object = None,
            hooks: list | None = None,
            tool_executor: object = None,
            plugins: list | None = None,
            sort_tools: bool = False,
        ) -> None:
            captured_kwargs["sort_tools"] = sort_tools

    lead = lead_agent(storage, tmp_path)
    lead.system_prompt = "BASE"
    lead.plugins = []
    lead.structured_output_failure_threshold = 3
    lead.max_tool_calls_per_task = 20
    lead.max_tool_result_tokens_per_call = None
    lead.team_id = "team-sort"
    lead.team_topology = "hub_and_spoke"
    lead.allowed_topologies = ("hub_and_spoke",)
    lead.strands_runtime.strands_model = ScriptedStepsModel([])
    lead.strands_runtime.context_engine = None
    lead.strands_runtime.context_debug_dump_plugin = None
    lead.strands_runtime.strands_generation = 1
    lead.refresh_skills_plugins = lambda: None
    lead.instance_root = str(tmp_path)

    build_strands_parts(lead, agent_class=CapturingAgent)
    assert captured_kwargs.get("sort_tools") is True

    # Real Strands Agent(..., sort_tools=True) emits tool_specs sorted by name regardless of registration order.
    @tool
    def zebra_tool(value: str) -> str:
        """Zebra tool."""
        return value

    @tool
    def alpha_tool(value: str) -> str:
        """Alpha tool."""
        return value

    @tool
    def middle_tool(value: str) -> str:
        """Middle tool."""
        return value

    seen_names: list[list[str]] = []

    class SpecRecordingModel(ScriptedStepsModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            seen_names.append([str(spec["name"]) for spec in (tool_specs or [])])
            async for event in super().stream(
                messages, tool_specs=tool_specs, system_prompt=system_prompt, **kwargs
            ):
                yield event

    agent = Agent(
        model=SpecRecordingModel([]),
        tools=[zebra_tool, middle_tool, alpha_tool],
        callback_handler=None,
        sort_tools=True,
    )
    agent("hello")
    assert seen_names == [["alpha_tool", "middle_tool", "zebra_tool"]]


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


# -- A6 + C03 + C09: direct index calls (cap-free, no group load, concurrent, auth-off, sig hint, interrupt) --


def test_direct_index_call_runs_when_cap_is_full_without_loading_group(storage, tmp_path, caplog) -> None:
    import logging
    from strands import Agent
    from strands.hooks import BeforeToolCallEvent
    from custom_agents.access_runtime import AccessDecisionHook
    from custom_agents.sdk.strands.changes_first import ChangesFirstToolExecutor
    from custom_agents.tool_calling import CallToolHook
    from access_catalog.default_tools import builtin_tool_catalog
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX_AND_SCRIPTS
    from tests.test_call_tool import ScriptedStepsModel, _result_text, _tool_results_by_step

    agent = lead_agent(storage, tmp_path)
    agent.tool_filter = {"tool_presentation": TOOL_PRESENTATION_INDEX_AND_SCRIPTS}
    agent.get_self_status = lambda info_type=None: SimpleNamespace(model_dump_json=lambda **_kw: '{"status": "ready"}')
    registry, sync_hook = model_view(agent)
    shown = next_model_call(sync_hook, registry)
    # Fill max_tools_per_request completely so loading any group would exceed the cap.
    cap(agent, len(shown))
    assert "calculator" not in shown and "get_self_status" not in shown

    decided: list[str] = []
    original = AccessDecisionHook.before_tool_call

    async def spy_access(self: AccessDecisionHook, event: BeforeToolCallEvent) -> None:
        decided.append(str(event.tool_use.get("name")))
        await original(self, event)

    parts = main_parts(agent)
    with patch.object(AccessDecisionHook, "before_tool_call", spy_access):
        inner = Agent(
            model=ScriptedStepsModel(
                [
                    [
                        ("d-calc", "calculator", {"expression": "7*8"}),
                        ("d-status", "get_self_status", {}),
                        ("d-cfg", "get_runtime_configuration_context", {}),
                    ]
                ]
            ),
            tools=[],
            callback_handler=None,
            hooks=[
                CallToolHook(agent),
                OnRequestToolHook(agent, parts),
                AccessDecisionHook(agent),
            ],
            tool_executor=ChangesFirstToolExecutor(builtin_tool_catalog().record_kind),
        )
        parts.agent = inner
        agent.strands_runtime.strands_agent = inner
        with caplog.at_level(logging.INFO, logger="custom_agents.tool_loading"):
            asyncio.run(inner.invoke_async("run directly"))

    [step] = _tool_results_by_step(inner)
    assert step["d-calc"]["status"] == "success" and "56" in _result_text(step["d-calc"])
    assert step["d-status"]["status"] == "success"
    assert step["d-cfg"]["status"] == "success"
    assert set(decided) == {"calculator", "get_self_status", "get_runtime_configuration_context"}
    assert parts.loaded.loaded() == frozenset(), "direct index calls must not load groups or consume cap slots"
    assert "event=index_tool_direct_call" in caplog.text


def test_full_definitions_concurrent_same_group_calls_both_get_selected_tool(storage, tmp_path) -> None:
    # Live-r3 repro: two calls to the same unloaded group in one step before GrantToolSync runs.
    agent = lead_agent(storage, tmp_path)
    registry, hook = model_view(agent)
    next_model_call(hook, registry)
    tool_hook = OnRequestToolHook(agent, main_parts(agent))

    first = SimpleNamespace(tool_use={"toolUseId": "c1", "name": "objectives"}, selected_tool=None, cancel_tool=False)
    second = SimpleNamespace(tool_use={"toolUseId": "c2", "name": "create_objective"}, selected_tool=None, cancel_tool=False)
    tool_hook.before_tool_call(first)
    tool_hook.before_tool_call(second)

    assert tool_name(first.selected_tool) == "objectives"
    assert tool_name(second.selected_tool) == "create_objective"
    assert OBJECTIVES in loaded_tools(agent).loaded()


def test_c03_direct_index_call_auth_off_blocks_non_definition_and_error_appends_signature(storage, tmp_path) -> None:
    from strands import Agent
    from custom_agents.access_runtime import AccessDecisionHook
    from custom_agents.tool_calling import CallToolHook
    from custom_tools.tool_lookup import trusted_tools
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX
    from tests.test_call_tool import ScriptedStepsModel, _result_text, _tool_results_by_step

    agent = lead_agent(storage, tmp_path, enabled=False)
    agent.tool_filter = {"tool_presentation": TOOL_PRESENTATION_INDEX}
    agent.tools = [trusted_tools()["calculator"]]
    parts = main_parts(agent)
    inner = Agent(
        model=ScriptedStepsModel(
            [
                [
                    ("d-bad-args", "calculator", {}),
                    ("d-outside", "list_heartbeat_items", {}),
                ]
            ]
        ),
        tools=[],
        callback_handler=None,
        hooks=[
            CallToolHook(agent),
            OnRequestToolHook(agent, parts),
            AccessDecisionHook(agent),
        ],
    )
    parts.agent = inner
    agent.strands_runtime.strands_agent = inner
    asyncio.run(inner.invoke_async("go"))

    [step] = _tool_results_by_step(inner)
    assert step["d-bad-args"]["status"] == "error"
    assert "Full signature for calculator: calculator(" in _result_text(step["d-bad-args"])
    assert step["d-outside"]["status"] == "error"
    assert "Unknown tool: list_heartbeat_items" in _result_text(step["d-outside"])
    assert parts.loaded.loaded() == frozenset()


def test_c03_direct_index_call_pauses_and_resumes_once_without_loading_group(storage, tmp_path, monkeypatch) -> None:
    from datetime import datetime, timezone
    from strands import Agent, tool
    from access_control.cedar import CedarAccessClient
    from access_control.decisions import AccessService
    from custom_agents.access_runtime import AccessDecisionHook
    from custom_agents.tool_calling import CallToolHook
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        GrantLifetime,
        GrantV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from custom_tools import tool_lookup
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX
    from tests.test_call_tool import OWNER, TEAM, ScriptedStepsModel, _make_ua_agent, _result_text, _tool_results_by_step

    ran: list[str] = []

    @tool(context=True)
    def set_up_tools(tool_context: ToolContext) -> str:
        """Set up a tool once a person approves it."""
        cid = tool_context.tool_use["toolUseId"]
        ran.append(f"set_up_tools:{cid}:start")
        answer = tool_context.interrupt("wait-direct-setup", reason={"why": "approval"})
        ran.append(f"set_up_tools:{cid}:{answer}")
        return "configured"

    service = AccessService(
        store=AccessRepository(storage),
        catalog=CATALOG,
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
    )
    ua = _make_ua_agent(storage, agent_type="WebResearchAgent", lead=False, mode=TOOL_PRESENTATION_INDEX)
    try:
        grant = service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:tool_setup"),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=ua.work_id,
                uses_remaining=1,
                for_person_id=OWNER.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=datetime.now(timezone.utc),
            ),
        )
    finally:
        service.cedar.close()

    patched_tools = {**tool_lookup.trusted_tools(), "set_up_tools": set_up_tools}
    monkeypatch.setattr(tool_lookup, "trusted_tools", lambda: patched_tools)
    parts = SimpleNamespace(loaded=LoadedTools(), sync=None)
    inner = Agent(
        model=ScriptedStepsModel(
            [
                [("d-setup-1", "set_up_tools", {})],
                [("d-setup-2", "set_up_tools", {})],
            ]
        ),
        tools=[],
        callback_handler=None,
        hooks=[
            CallToolHook(ua),
            OnRequestToolHook(ua, parts),
            AccessDecisionHook(ua),
        ],
    )
    parts.agent = inner
    ua.strands_runtime.strands_parts = parts
    ua.strands_runtime.strands_agent = inner

    paused = asyncio.run(inner.invoke_async("configure"))
    assert paused.stop_reason == "interrupt"
    assert AccessRepository(storage).get(grant.grant_id).uses_remaining == 0

    [interrupt] = paused.interrupts
    asyncio.run(inner.invoke_async([{"interruptResponse": {"interruptId": interrupt.id, "response": "approved"}}]))

    assert ran == ["set_up_tools:d-setup-1:start", "set_up_tools:d-setup-1:start", "set_up_tools:d-setup-1:approved"]
    step1, step2 = _tool_results_by_step(inner)
    assert step1["d-setup-1"]["status"] == "success"
    assert step2["d-setup-2"]["status"] == "error"
    assert json.loads(_result_text(step2["d-setup-2"]))["status"] == "access_denied"
    assert parts.loaded.loaded() == frozenset()


def test_c09_direct_index_call_wait_pauses_resumes_once_and_records_wait_in_ledger(
    storage, tmp_path, monkeypatch
) -> None:
    from datetime import datetime, timedelta, timezone
    from strands import Agent
    from runtime_settings import timed_wait_rules as timed_waits_rules
    from custom_agents.access_runtime import AccessDecisionHook
    from custom_agents.task_manager import TaskManager
    from custom_agents.timed_wait_runtime import stage_timed_wait
    from runtime_settings.timed_wait_rules import (
        TIMED_WAIT_KIND,
        TIMED_WAIT_RESPONSE_KIND,
        WAIT_TOOL_NAME,
        WaitLedger,
    )
    from custom_agents.tool_calling import CallToolHook
    from custom_messages.contracts.routing_v1 import GatewayContext
    from runtime_settings.timed_waits import TimedWaitLimits
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX_AND_SCRIPTS
    from tests.broker_access_support import signed_task_token
    from tests.test_call_tool import OWNER, TEAM, ScriptedStepsModel, _make_ua_agent, _result_text, _tool_results_by_step

    base_time = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
    now_box = [base_time]
    monkeypatch.setattr(timed_waits_rules, "utc_now", lambda: now_box[0])

    mgr = TaskManager(storage_settings=storage)
    mgr.set_owner_identity("agent-WebResearchAgent", "WebResearchAgent", TEAM, "WebResearchAgent")
    signed = signed_task_token(OWNER.person_id, team_id=TEAM, roles=OWNER.roles, root_task_id="task-direct-wait-1")
    meta = MessageMeta(conversation_id="conv-direct-wait", gateway_context=GatewayContext(task_context=signed))
    assert mgr.add_task(
        Task(task_id="task-direct-wait-1", task_type=MessageMetaType.REQUEST, problem_statement="wait directly"),
        MessageHeader(from_agent_id="gateway"),
        meta,
        owner_person_id=OWNER.person_id,
    )

    ua = _make_ua_agent(storage, agent_type="WebResearchAgent", lead=False, mode=TOOL_PRESENTATION_INDEX_AND_SCRIPTS)
    ua.task_manager = mgr
    ua.timed_wait_limits = TimedWaitLimits()
    ua.pending_work.scheduler_wake = SimpleNamespace(count=0, set=lambda: None)
    bind_task("task-direct-wait-1")

    parts = SimpleNamespace(loaded=LoadedTools(), sync=None)
    inner = Agent(
        model=ScriptedStepsModel([[("tu-direct-wait", "wait", {"minutes": 4, "reason": "wait for build"})]]),
        tools=[],
        callback_handler=None,
        hooks=[CallToolHook(ua), OnRequestToolHook(ua, parts), AccessDecisionHook(ua)],
    )
    parts.agent = inner
    ua.strands_runtime.strands_parts = parts
    ua.strands_runtime.strands_agent = inner
    assert "wait" not in inner.tool_registry.registry

    paused = asyncio.run(inner.invoke_async("pause for build"))
    assert paused.stop_reason == "interrupt"
    [interrupt] = paused.interrupts
    assert interrupt.name == TIMED_WAIT_KIND
    assert interrupt.reason["tool"] == WAIT_TOOL_NAME
    assert interrupt.reason["tool_use_id"] == "tu-direct-wait"

    decision = asyncio.run(
        stage_timed_wait(
            ua,
            task_id="task-direct-wait-1",
            interrupt_id=interrupt.id,
            reason=dict(interrupt.reason),
            msg_meta=meta,
        )
    )
    assert decision.action == "record"
    ledger = WaitLedger.from_history(mgr.get_task_info("task-direct-wait-1"))
    assert ledger.total_minutes == 4
    entry = ledger.entry_for(interrupt.reason["call_id"])
    assert entry is not None and entry.tool == WAIT_TOOL_NAME

    now_box[0] = base_time + timedelta(minutes=4, seconds=6)
    resumed = asyncio.run(
        inner.invoke_async(
            [
                {
                    "interruptResponse": {
                        "interruptId": interrupt.id,
                        "response": {"kind": TIMED_WAIT_RESPONSE_KIND, "interrupt_id": interrupt.id},
                    }
                }
            ]
        )
    )
    assert resumed.stop_reason == "end_turn"
    [step] = _tool_results_by_step(inner)
    payload = json.loads(_result_text(step["tu-direct-wait"]))
    assert payload["status"] == "waited" and payload["minutes"] == 4
    assert parts.loaded.loaded() == frozenset(), "direct index call to wait must not load fn:wait"

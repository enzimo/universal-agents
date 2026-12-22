"""Tool presentation and the tool index (custom_agents.tool_presentation, custom_agents.tool_index).

Unit checks for the setting, the catalog's always-shown list, index lines,
signatures and which inputs a tool script may use; then real Cedar, SQLite and
a real Strands tool registry (the fixtures of tests/test_tool_loading.py): with
an index the team lead starts with its core only, the index lists the rest
and follows its grants, use_tools and calls by name still load groups,
describe_tools gives exact inputs, and a name that is no tool gets the closest
real names.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from access_catalog.catalog import load_catalog
from access_catalog.tool_functions import functions_of_tools
from custom_agents.tool_index import (
    ScriptInputs,
    MAX_INDEX_SENTENCE_CHARS,
    ToolIndexHook,
    first_sentence,
    group_index_text,
    index_text,
    script_inputs,
    signature,
)
from custom_agents.tool_loading import OnRequestToolHook, loaded_tools
from custom_agents.tool_presentation import on_request_groups, presentation
from ua_kernel.provider_contract import tool_name
from custom_tools.providers import tool_loading
from custom_tools.registry import ALL_PROVIDER_TOOLS
from runtime_settings.agents import AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings
from runtime_settings.tool_presentation_contract import (
    DEFAULT_TOOL_PRESENTATION,
    TOOL_PRESENTATION_INDEX,
    TOOL_PRESENTATION_INDEX_AND_SCRIPTS,
    TOOL_PRESENTATIONS,
)
from tests.task_work_support import main_parts
from tests.test_tool_loading import lead_agent, model_view, next_model_call, use
from tests.test_tool_loading import storage as loading_storage
from tests.cedar_test_support import needs_cedar

storage = loading_storage
CATALOG = load_catalog(None)
TOOLS = {tool_name(tool): tool for tool in ALL_PROVIDER_TOOLS}


def an_agent(mode: str | None = None, **attributes):
    return SimpleNamespace(id="agent-1", named_agent_type="", default_tools=(), tool_filter={"tool_presentation": mode}, **attributes)


# -- the setting -------------------------------------------------------------------------------


@pytest.mark.parametrize("model", [AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings])
def test_the_setting_accepts_the_known_presentations_and_refuses_others(model) -> None:
    for value in TOOL_PRESENTATIONS:
        assert model(tool_presentation=value).tool_presentation == value
    with pytest.raises(ValidationError, match="tool_presentation must be one of"):
        model(tool_presentation="tiny")
    assert AgentRuntimeDefaultsSettings().tool_presentation == DEFAULT_TOOL_PRESENTATION == TOOL_PRESENTATION_INDEX_AND_SCRIPTS
    assert AgentRuntimeOverrideSettings().tool_presentation is None


def test_an_unknown_presentation_on_an_agent_is_logged_and_uses_the_default(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        assert presentation(an_agent("tiny")) == DEFAULT_TOOL_PRESENTATION
    assert "event=tool_presentation_unknown" in caplog.text
    assert presentation(an_agent(None)) == DEFAULT_TOOL_PRESENTATION


# -- the catalog ------------------------------------------------------------------------------


def test_always_shown_names_function_tools_of_every_agent() -> None:
    assert CATALOG.always_shown, "the catalog names the core"
    with_functions = {binding.tool_id for binding in CATALOG.functions.values()}
    assert CATALOG.always_shown <= with_functions
    assert {"fn:tool_loading", "fn:communication", "fn:files"} <= CATALOG.always_shown
    assert {"memory", "get_known_agents", "get_available_agent_types"} <= CATALOG.always_shown_functions


def test_with_an_index_every_function_tool_outside_the_core_loads_on_request() -> None:
    full = on_request_groups(an_agent("full_definitions"), CATALOG)
    index = on_request_groups(an_agent(TOOL_PRESENTATION_INDEX), CATALOG)

    assert full == CATALOG.on_request
    assert "fn:memory" not in full and "fn:agent_management" not in full
    with_functions = {binding.tool_id for binding in CATALOG.functions.values()}
    assert set(index) == with_functions - CATALOG.always_shown
    for tool_id, kept in CATALOG.on_request.items():
        assert kept <= index[tool_id], "kept-shown functions stay shown with an index"
    assert index["fn:memory"] == frozenset({"memory"})
    assert index["fn:agent_management"] == frozenset({"get_known_agents", "get_available_agent_types"})
    assert on_request_groups(an_agent(TOOL_PRESENTATION_INDEX), CATALOG) is index, "built once per catalog"


def test_every_offered_function_has_a_short_first_sentence_for_its_index_line() -> None:
    too_long = {
        name: len(first_sentence(tool.tool_spec.get("description", "")))
        for name, tool in TOOLS.items()
        if not 0 < len(first_sentence(tool.tool_spec.get("description", ""))) <= MAX_INDEX_SENTENCE_CHARS
    }
    assert not too_long, f"shorten the first sentence of: {too_long}"


def test_first_sentence_stops_at_the_first_sentence_end() -> None:
    assert first_sentence("Read a file.  Then more.\n\nDetails.") == "Read a file."
    assert first_sentence("No sentence end here\nstill going\n\nNext paragraph") == "No sentence end here still going"


# -- tool scripts' inputs and signatures ------------------------------------------------------


def test_a_script_may_call_only_operations_the_catalog_rates_read() -> None:
    assert script_inputs(CATALOG, "knowledge_search") == ScriptInputs()
    assert script_inputs(CATALOG, "knowledge_write") is None, "write level"
    memory = script_inputs(CATALOG, "memory")
    assert memory.argument == "action" and "list" in memory.values and "create" not in memory.values, "only read values"
    assert memory.allows({"action": "list"}) and not memory.allows({"action": "create"})
    assert script_inputs(CATALOG, "secure_cli") is None, "dispatchers are not catalog functions"
    assert script_inputs(CATALOG, "find_tools") is None and script_inputs(CATALOG, "use_tools") is None
    assert script_inputs(CATALOG, "load_local_media_for_model_context") is None
    assert script_inputs(CATALOG, "wait") is None, "pauses_task tools cannot pause inside a tool script"
    assert script_inputs(CATALOG, "long_wait") is None
    wait_line = index_text(CATALOG, {"wait"}, TOOLS, scripts=True)
    assert "- wait(" in wait_line and "[script" not in wait_line


def test_a_signature_lists_required_inputs_first_with_types() -> None:
    fake = SimpleNamespace(
        tool_spec={
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "default": 10},
                        "query": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "mode": {"enum": ["a", "b"]},
                        "maybe": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                    "required": ["query"],
                }
            }
        }
    )
    assert signature("lookup", fake) == (
        "lookup(query: str, limit: int = 10, tags: list[str] = None, mode: Literal['a', 'b'] = None, maybe: str | None = None)"
    )
    assert signature("knowledge_search", TOOLS["knowledge_search"]).startswith("knowledge_search(query: str")


def test_compact_signature_inlines_short_enums_and_caps_optional_args() -> None:
    fake = SimpleNamespace(
        tool_spec={
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "create", "delete"]},
                        "big_enum": {"type": "string", "enum": ["a", "b", "c", "d", "e", "f", "g"]},
                        "urls": {"type": "array", "items": {"type": "string"}},
                        "proposal": {"type": "object"},
                        "opt1": {"type": "string"},
                        "opt2": {"type": "integer"},
                        "opt3": {"type": "boolean"},
                        "opt4": {"type": "string"},
                        "opt5": {"type": "string"},
                        "opt6": {"type": "string"},
                    },
                    "required": ["action", "big_enum", "urls", "proposal"],
                }
            }
        }
    )
    assert signature("demo", fake, compact=True) == "demo(action=list|create|delete, big_enum, urls[], proposal{}, +6 optional)"
    assert (
        signature("demo", fake, compact=True, key_inputs=("opt1", "opt2"))
        == "demo(action=list|create|delete, big_enum, urls[], proposal{}, opt1?, opt2?, +4 optional)"
    )
    key_typed = SimpleNamespace(
        tool_spec={
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "space": {"type": "string", "enum": ["team", "personal"]},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "meta": {"type": "object"},
                        "extra": {"type": "string"},
                    },
                    "required": ["id"],
                }
            }
        }
    )
    assert (
        signature("item", key_typed, compact=True, key_inputs=("space", "tags", "meta"))
        == "item(id, space?=team|personal, tags[]?, meta{}?, +1 optional)"
    )
    no_args = SimpleNamespace(tool_spec={"inputSchema": {"json": {"type": "object", "properties": {}}}})
    assert signature("ping", no_args, compact=True) == "ping()"
    assert signature("exa_get_contents", TOOLS["exa_get_contents"], compact=True).startswith("exa_get_contents(urls[],")
    assert signature("topic_tags", TOOLS["topic_tags"], compact=True, key_inputs=CATALOG.functions["topic_tags"].key_inputs) == (
        "topic_tags(action=list|tag_thread|tag_turn|untag|find, conversation_id?, tags[]?, +2 optional)"
    )


# -- the index text -----------------------------------------------------------------------------


def test_the_index_groups_functions_by_the_group_use_tools_loads() -> None:
    text = index_text(CATALOG, {"knowledge_search", "knowledge_write", "topic_tags"}, TOOLS, scripts=False)
    lines = text.splitlines()
    assert lines[0] == "Your other tools:"
    assert "call_tool(name='<function>', inputs={...})" in lines[1]
    assert "already in your tool list are called directly" in lines[1]
    assert "key optional inputs marked '?'" in lines[1]
    assert "fn:knowledge (Knowledge base)" in lines and "fn:memory (Team and personal memory)" in lines
    assert any(
        line.startswith("- knowledge_search(query?, space?, topic_path?, +4 optional): Search the shared knowledge base")
        for line in lines
    )
    assert any(
        line.startswith(
            "- topic_tags(action=list|tag_thread|tag_turn|untag|find, conversation_id?, tags[]?, +2 optional):"
        )
        for line in lines
    )
    assert "script" not in text.split("\n", 2)[2], "no script marks without tool scripts"
    assert index_text(CATALOG, set(), TOOLS, scripts=False) == ""

    group_text = group_index_text(CATALOG, "fn:knowledge", {"knowledge_search", "knowledge_read"}, TOOLS, scripts=True)
    assert group_text.startswith("fn:knowledge (Knowledge base)\n")
    assert "- knowledge_read(page, +1 optional) [script]:" in group_text
    assert "- knowledge_search(query?, space?, topic_path?, +4 optional) [script]:" in group_text
    assert group_index_text(CATALOG, "fn:knowledge", set(), TOOLS, scripts=False) == ""


def test_with_scripts_the_index_marks_what_a_script_may_call() -> None:
    text = index_text(CATALOG, {"knowledge_search", "knowledge_write", "topic_tags"}, TOOLS, scripts=True)
    assert any(line.startswith("- knowledge_search(") and ") [script]:" in line for line in text.splitlines())
    assert any(line.startswith("- knowledge_write(") and "[script" not in line for line in text.splitlines())
    assert any(line.startswith("- topic_tags(") and "[script: action=" in line for line in text.splitlines())
    assert "run_tool_script" in text


# -- a real team lead with an index ----------------------------------------------------------------


def index_lead(storage, tmp_path, mode: str = TOOL_PRESENTATION_INDEX, *, enabled: bool = True):
    agent = lead_agent(storage, tmp_path, enabled=enabled)
    agent.tool_filter = {"tool_presentation": mode}
    return agent


def prompt_after_call(agent, registry, hook) -> str:
    """Run the tool-list sync and the index hook as before a model call; the Strands agent's system prompt."""

    strands = SimpleNamespace(tool_registry=registry, system_prompt="BASE")
    next_model_call(hook, registry)
    ToolIndexHook(agent, main_parts(agent)).before_model_call(SimpleNamespace(agent=strands))
    return strands.system_prompt


@needs_cedar
def test_with_an_index_the_team_lead_starts_with_its_core_and_the_index_lists_the_rest(storage, tmp_path) -> None:
    lead = index_lead(storage, tmp_path)
    registry, hook = model_view(lead)

    shown = next_model_call(hook, registry)
    prompt = prompt_after_call(lead, registry, hook)

    core = functions_of_tools(CATALOG, CATALOG.always_shown) | CATALOG.always_shown_functions
    assert {
        "notify_user",
        "file_read",
        "find_tools",
        "describe_tools",
        "use_tools",
        "call_tool",
        "request_access",
        "memory",
        "get_known_agents",
        "get_available_agent_types",
    } <= shown
    assert "knowledge_search" not in shown and "topic_tags" not in shown and "query_agent_state" not in shown
    assert "plan_runtime_setting_change" in shown, "kept-shown functions stay shown"
    memory_tool = registry.registry.get("memory") or registry.dynamic_tools.get("memory")
    assert memory_tool is not None and "fact_text" in memory_tool.tool_spec["inputSchema"]["json"]["properties"]
    assert prompt.startswith("BASE\n\nYour other tools:")
    assert "- knowledge_search(query?, space?," in prompt and "- topic_tags(action=list|tag_thread|tag_turn|untag|find, conversation_id?, tags[]?," in prompt and "- query_agent_state(" in prompt
    assert not any(f"- {name}(" in prompt for name in core), "the core and always-shown functions are not repeated in the index"


@needs_cedar
def test_loading_a_group_shows_it_without_changing_the_index(storage, tmp_path) -> None:
    lead = index_lead(storage, tmp_path)
    registry, hook = model_view(lead)
    before = prompt_after_call(lead, registry, hook)

    [loaded] = use("fn:knowledge")["tools"]
    after = prompt_after_call(lead, registry, hook)

    assert loaded["status"] == "loaded" and "knowledge_search" in loaded["functions"]
    assert "knowledge_search" in next_model_call(hook, registry)
    assert after == before, "the index lists what the agent holds, loaded or not"


@needs_cedar
def test_a_call_by_name_from_the_index_runs_without_loading_its_group(storage, tmp_path) -> None:
    lead = index_lead(storage, tmp_path)
    registry, hook = model_view(lead)
    next_model_call(hook, registry)
    event = SimpleNamespace(tool_use={"toolUseId": "tu-1", "name": "knowledge_search"}, selected_tool=None)

    OnRequestToolHook(lead, main_parts(lead)).before_tool_call(event)

    assert tool_name(event.selected_tool) == "knowledge_search"
    assert loaded_tools(lead).loaded() == frozenset(), "direct index calls run like call_tool without loading groups"


@needs_cedar
def test_a_name_that_is_no_tool_gets_the_closest_names_and_a_real_tool_keeps_strands_answer(storage, tmp_path) -> None:
    lead = index_lead(storage, tmp_path)
    registry, hook = model_view(lead)
    next_model_call(hook, registry)
    hook_under_test = OnRequestToolHook(lead, main_parts(lead))
    strands = SimpleNamespace(tool_registry=registry)

    typo = SimpleNamespace(tool_use={"name": "knowledge_serch"}, selected_tool=None, cancel_tool=False, agent=strands)
    hook_under_test.before_tool_call(typo)
    real = SimpleNamespace(tool_use={"name": "secure_cli"}, selected_tool=None, cancel_tool=False, agent=strands)
    hook_under_test.before_tool_call(real)

    assert "No tool is named 'knowledge_serch'" in typo.cancel_tool and "knowledge_search" in typo.cancel_tool
    assert real.cancel_tool is False, "a real tool the agent lacks is explained by the access hook and find_tools"


@needs_cedar
def test_describe_tools_gives_exact_inputs_and_whether_the_agent_holds_them(storage, tmp_path) -> None:
    lead = index_lead(storage, tmp_path, TOOL_PRESENTATION_INDEX_AND_SCRIPTS)
    registry, hook = model_view(lead)
    next_model_call(hook, registry)

    answer = json.loads(tool_loading.describe_tools(names=["knowledge_search", "knowledge_write", "knowlege_search"]))
    search, write, typo = answer["tools"]

    assert search["signature"].startswith("knowledge_search(query: str") and search["group"] == "fn:knowledge"
    assert search["you_hold_it"] is True and search["tool_script"] == "script"
    assert write["tool_script"] == "no: call it directly"
    assert typo["error"] and "knowledge_search" in typo["closest"]


@needs_cedar
def test_with_full_definitions_nothing_changes(storage, tmp_path) -> None:
    lead = index_lead(storage, tmp_path, "full_definitions")
    registry, hook = model_view(lead)

    shown = next_model_call(hook, registry)

    assert "knowledge_search" in shown and "memory" in shown
    assert "call_tool" not in shown, "call_tool is withheld in full_definitions mode"
    assert "describe_tools" not in shown, "describe_tools is withheld in full_definitions mode"
    assert "objectives" not in shown, "the catalog's on_request groups still wait"

    # C11 + F9: find_tools and describe_tools leave out functions this setting withholds.
    found = json.loads(tool_loading.find_tools(query="find_tools"))["tools"]
    [loading_group] = [item for item in found if item["tool_id"] == "fn:tool_loading"]
    assert loading_group["in_your_tool_list"] is True
    assert loading_group["functions"] == ["find_tools", "use_tools"]

    described = json.loads(tool_loading.describe_tools(names=["call_tool", "describe_tools", "run_tool_script"]))["tools"]
    assert [entry["name"] for entry in described] == ["call_tool", "describe_tools", "run_tool_script"]
    for entry in described:
        assert entry["error"] == tool_loading.WITHHELD_FUNCTION_ERROR
        assert "you_hold_it" not in entry and "signature" not in entry

    # C16: a group whose every function this setting withholds is not offered at all.
    for query in ("run_tool_script", "tool scripts", "run a script that calls several tools"):
        found = json.loads(tool_loading.find_tools(query=query))["tools"]
        assert "fn:tool_scripts" not in [item["tool_id"] for item in found], query


@needs_cedar
def test_with_full_definitions_and_authorization_off_find_tools_leaves_out_call_tool(storage, tmp_path) -> None:
    lead = index_lead(storage, tmp_path, "full_definitions", enabled=False)
    registry, hook = model_view(lead)
    next_model_call(hook, registry)

    found = json.loads(tool_loading.find_tools(query="find_tools"))["tools"]

    [loading_group] = [item for item in found if item["tool_id"] == "fn:tool_loading"]
    assert loading_group["in_your_tool_list"] is True
    assert "call_tool" not in loading_group["functions"]
    scripts_found = json.loads(tool_loading.find_tools(query="run_tool_script"))["tools"]
    assert "fn:tool_scripts" not in [item["tool_id"] for item in scripts_found]


@needs_cedar
def test_a_call_by_name_gets_a_standard_function_the_definition_does_not_list(storage, tmp_path) -> None:
    # Live (2026-11-26): with an index, a call to get_self_status by name answered "Unknown tool",
    # because only the definition's tools were searched and the role's standard functions are not there.
    lead = index_lead(storage, tmp_path)
    lead.tools = [tool for tool in lead.tools if tool_name(tool) != "get_self_status"]
    registry, hook = model_view(lead)
    next_model_call(hook, registry)
    event = SimpleNamespace(tool_use={"name": "get_self_status"}, selected_tool=None)

    OnRequestToolHook(lead, main_parts(lead)).before_tool_call(event)

    assert tool_name(event.selected_tool) == "get_self_status"


def test_tool_index_hook_preserves_real_skills_menu_on_first_call_and_index_changes(monkeypatch) -> None:
    """F1: ToolIndexHook replaces only its own block so AgentSkills' <available_skills> stays intact."""

    from strands import Agent, Skill

    from custom_agents.sdk.strands.skills import PromptBoundedAgentSkills
    from custom_agents.strands_parts import StrandsParts
    from custom_agents.tool_loading import LoadedTools
    from tests.test_call_tool import ScriptedStepsModel

    seen_prompts: list[str] = []

    class RecordingModel(ScriptedStepsModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            seen_prompts.append(str(system_prompt or ""))
            async for event in super().stream(messages, tool_specs=tool_specs, system_prompt=system_prompt, **kwargs):
                yield event

    monkeypatch.setattr("custom_agents.access_runtime.runtime_access", lambda _a: SimpleNamespace(catalog=CATALOG))
    sync = SimpleNamespace(held_functions=frozenset({"knowledge_search"}))
    parts = StrandsParts(agent=None, loaded=LoadedTools(), sync=sync)
    runtime_agent = SimpleNamespace(
        id="agent-f1",
        named_agent_type="",
        default_tools=(),
        tools=(),
        tool_filter={"tool_presentation": TOOL_PRESENTATION_INDEX},
    )
    plugin = PromptBoundedAgentSkills(
        skills=[Skill(name="team-settings-and-channels", description="Settings skill.", instructions="Stage settings.")]
    )
    model = RecordingModel([])
    strands_agent = Agent(
        system_prompt="BASE PROMPT",
        model=model,
        callback_handler=None,
        hooks=[ToolIndexHook(runtime_agent, parts)],
        plugins=[plugin],
    )

    # 1. First invocation: both skills menu and initial tool index are sent.
    strands_agent("first")
    # 2. Second invocation with unchanged index: both stay, with no duplicates.
    strands_agent("second")
    # 3. Third invocation after held tools change: skills menu stays, old index replaced by new.
    sync.held_functions = frozenset({"calculator"})
    strands_agent("third")
    # 4. Fourth invocation with no indexed tools left: index removed, skills menu still intact.
    sync.held_functions = frozenset()
    strands_agent("fourth")

    assert len(seen_prompts) == 4
    for index, prompt in enumerate(seen_prompts, 1):
        assert prompt.startswith("BASE PROMPT"), f"call {index} lost base prompt"
        assert prompt.count("<available_skills>") == 1, f"call {index} missing or duplicated skills menu"
        assert "<name>team-settings-and-channels</name>" in prompt, f"call {index} missing skill entry"

    assert seen_prompts[0].count("Your other tools:") == 1
    assert "- knowledge_search(" in seen_prompts[0]
    assert seen_prompts[1].count("Your other tools:") == 1
    assert "- knowledge_search(" in seen_prompts[1]
    assert seen_prompts[2].count("Your other tools:") == 1
    assert "- calculator(" in seen_prompts[2] and "- knowledge_search(" not in seen_prompts[2]
    assert "Your other tools:" not in seen_prompts[3]


def test_tool_index_hook_does_not_mutate_system_prompt_mid_turn_and_updates_next_turn(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Mid-turn holding changes are deferred so system_prompt stays byte-identical within one invocation."""

    from strands import Agent, tool

    from custom_agents.strands_parts import StrandsParts
    from custom_agents.tool_loading import LoadedTools
    from tests.test_call_tool import ScriptedStepsModel

    seen_prompts: list[str] = []

    class RecordingModel(ScriptedStepsModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            seen_prompts.append(str(system_prompt or ""))
            async for event in super().stream(
                messages, tool_specs=tool_specs, system_prompt=system_prompt, **kwargs
            ):
                yield event

    monkeypatch.setattr(
        "custom_agents.access_runtime.runtime_access",
        lambda _a: SimpleNamespace(catalog=CATALOG),
    )
    sync = SimpleNamespace(held_functions=frozenset({"knowledge_search"}))
    parts = StrandsParts(agent=None, loaded=LoadedTools(), sync=sync)
    runtime_agent = SimpleNamespace(
        id="agent-mid-turn",
        named_agent_type="",
        default_tools=(),
        tools=(),
        tool_filter={"tool_presentation": TOOL_PRESENTATION_INDEX},
    )

    @tool
    def grant_extra_tool() -> str:
        """Simulate a mid-turn access approval changing held functions."""
        sync.held_functions = frozenset({"knowledge_search", "calculator"})
        return "approved: calculator is now available"

    model = RecordingModel(
        [
            [("tu-1", "grant_extra_tool", {})],
        ]
    )
    strands_agent = Agent(
        system_prompt="BASE PROMPT",
        tools=[grant_extra_tool],
        model=model,
        callback_handler=None,
        hooks=[ToolIndexHook(runtime_agent, parts)],
    )

    caplog.set_level(logging.INFO)
    # Turn 1 has 2 model calls: call 1 triggers grant_extra_tool (changing held_functions),
    # call 2 finishes the turn with the exact same byte-identical system_prompt.
    strands_agent("first turn")
    assert len(seen_prompts) == 2
    assert seen_prompts[0] == seen_prompts[1]
    assert "- knowledge_search(" in seen_prompts[0]
    assert "- calculator(" not in seen_prompts[0]
    assert any(
        "event=tool_index_mid_turn_update_deferred" in rec.getMessage()
        for rec in caplog.records
    )

    # Turn 2 picks up the new held tool in the system prompt at the start of the next invocation.
    strands_agent("second turn")
    assert len(seen_prompts) == 3
    assert "- knowledge_search(" in seen_prompts[2]
    assert "- calculator(" in seen_prompts[2]


def test_tool_index_hook_stays_byte_stable_across_turns_with_real_agent_skills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With AgentSkills active, unchanged turns keep one system prompt and each index change causes one change."""

    from strands import Agent, Skill

    from custom_agents.sdk.strands.skills import PromptBoundedAgentSkills
    from custom_agents.strands_parts import StrandsParts
    from custom_agents.tool_loading import LoadedTools
    from tests.test_call_tool import ScriptedStepsModel

    seen_prompts: list[str] = []
    seen_contents: list[list[dict[str, object]] | None] = []

    class RecordingModel(ScriptedStepsModel):
        async def stream(
            self,
            messages,
            tool_specs=None,
            system_prompt=None,
            system_prompt_content=None,
            **kwargs,
        ):
            seen_prompts.append(str(system_prompt or ""))
            seen_contents.append(
                list(system_prompt_content) if isinstance(system_prompt_content, list) else None
            )
            async for event in super().stream(
                messages,
                tool_specs=tool_specs,
                system_prompt=system_prompt,
                system_prompt_content=system_prompt_content,
                **kwargs,
            ):
                yield event

    monkeypatch.setattr(
        "custom_agents.access_runtime.runtime_access",
        lambda _a: SimpleNamespace(catalog=CATALOG),
    )
    sync = SimpleNamespace(held_functions=frozenset({"knowledge_search"}))
    parts = StrandsParts(agent=None, loaded=LoadedTools(), sync=sync)
    runtime_agent = SimpleNamespace(
        id="agent-skills-stable",
        named_agent_type="",
        default_tools=(),
        tools=(),
        tool_filter={"tool_presentation": TOOL_PRESENTATION_INDEX},
    )
    plugin = PromptBoundedAgentSkills(
        skills=[
            Skill(
                name="team-settings-and-channels",
                description="Settings skill.",
                instructions="Stage settings.",
            )
        ]
    )
    model = RecordingModel([])
    strands_agent = Agent(
        system_prompt="BASE PROMPT",
        model=model,
        callback_handler=None,
        hooks=[ToolIndexHook(runtime_agent, parts)],
        plugins=[plugin],
    )

    # Three unchanged turns must produce one byte-identical system prompt (base -> skills -> index).
    strands_agent("turn 1")
    strands_agent("turn 2")
    strands_agent("turn 3")

    assert len(seen_prompts) == 3
    assert len(set(seen_prompts)) == 1
    assert seen_contents[0] == seen_contents[1] == seen_contents[2]
    assert seen_prompts[0].index("BASE PROMPT") < seen_prompts[0].index("<available_skills>")
    assert seen_prompts[0].index("<available_skills>") < seen_prompts[0].index("Your other tools:")

    # One held-tool change followed by two unchanged turns must produce exactly one new prompt.
    sync.held_functions = frozenset({"knowledge_search", "calculator"})
    strands_agent("turn 4")
    strands_agent("turn 5")
    strands_agent("turn 6")

    assert len(seen_prompts) == 6
    assert len(set(seen_prompts)) == 2
    assert seen_prompts[3] == seen_prompts[4] == seen_prompts[5]
    assert seen_contents[3] == seen_contents[4] == seen_contents[5]
    assert seen_prompts[3].index("<available_skills>") < seen_prompts[3].index("Your other tools:")
    assert "- calculator(" in seen_prompts[3]

    # String-only system_prompt fallback also re-anchors the index at the end when skills move after it.
    string_agent = SimpleNamespace(system_prompt="BASE PROMPT", system_prompt_content=None)
    hook = ToolIndexHook(runtime_agent, parts)
    hook.before_model_call(SimpleNamespace(agent=string_agent))
    first_string = string_agent.system_prompt
    string_agent.system_prompt = f"{first_string}\n\n<available_skills>x</available_skills>"
    hook.before_model_call(SimpleNamespace(agent=string_agent))
    assert string_agent.system_prompt.endswith(hook._injected)
    assert string_agent.system_prompt.index("<available_skills>") < string_agent.system_prompt.index(
        "Your other tools:"
    )


def test_default_tools_stay_indexed_in_index_modes_and_shown_in_full_definitions() -> None:
    from custom_agents.tool_loading import shown_names

    held = functions_of_tools(
        CATALOG,
        {"fn:communication", "fn:tool_loading", "fn:schedules", "fn:publishing", "code:python", "code:shell"},
    )
    index_agent = SimpleNamespace(
        id="lead-index",
        named_agent_type="TeamArchitect",
        default_tools=("fn:schedules", "fn:publishing", "code:python", "code:shell"),
        tool_filter={"tool_presentation": TOOL_PRESENTATION_INDEX_AND_SCRIPTS},
    )
    full_agent = SimpleNamespace(
        id="lead-full",
        named_agent_type="TeamArchitect",
        default_tools=("fn:schedules", "fn:publishing", "code:python", "code:shell"),
        tool_filter={"tool_presentation": "full_definitions"},
    )

    shown_index = shown_names(index_agent, CATALOG, held, at_start=True)
    shown_full = shown_names(full_agent, CATALOG, held, at_start=True)

    assert "notify_user" in shown_index
    for deferred in ("create_scheduled_job", "publish_single_page_site", "python_env", "shell"):
        assert deferred not in shown_index, f"{deferred} should wait in the index under index_and_scripts"
        assert deferred in shown_full, f"{deferred} stays shown under full_definitions"


def test_indexed_mcp_tools_appear_in_prompt_index_with_capped_descriptions() -> None:
    fake_mcp_tool = SimpleNamespace(
        tool_name="crawl4ai_md",
        tool_spec={
            "name": "crawl4ai_md",
            "description": "Fetch a web page and return clean markdown. " + ("Extra prose " * 30),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "required": ["url"],
                    "properties": {
                        "url": {"type": "string"},
                        "fit": {"type": "boolean"},
                    },
                }
            },
        },
    )
    rendered = index_text(
        CATALOG,
        [],
        {},
        scripts=False,
        mcp_tools_by_server={"mcp:crawl4ai": {"crawl4ai_md": fake_mcp_tool}},
    )
    assert "mcp:crawl4ai" in rendered
    assert "- crawl4ai_md(url, +1 optional): Fetch a web page and return clean markdown." in rendered


from __future__ import annotations

from tests.task_work_support import bind_task
from custom_agents.task_operation_runtime import TaskOperationRuntime
import json
from types import SimpleNamespace

from strands.hooks import AfterToolCallEvent

from ua_kernel.instance_layout import InstanceLayout


def _artifact_root(tmp_path):
    """Offloaded tool results live in the instance's state/tool_results."""
    return InstanceLayout.at(tmp_path).tool_results_dir


def _event(result, invocation_state=None, agent=None):
    return AfterToolCallEvent(
        agent=agent or SimpleNamespace(),
        selected_tool=SimpleNamespace(tool_name="large_tool"),
        tool_use={"name": "large_tool", "toolUseId": "tool_large", "input": {}},
        invocation_state=invocation_state
        if invocation_state is not None
        else {"request_state": {}},
        result=result,
    )


class _CountingModel:
    def __init__(self, value: int) -> None:
        self.value = value
        self.calls = []

    async def count_tokens(
        self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None
    ):
        self.calls.append(messages)
        return self.value


def test_tool_result_offloader_replaces_oversized_single_result_with_preview_and_manifest(
    tmp_path,
):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=100,
        model=_CountingModel(value=101),
        artifact_root=_artifact_root(tmp_path),
    )
    invocation_state = {"request_state": {}}
    task_info = SimpleNamespace(meta=SimpleNamespace(conversation_id="conversation-1"))
    task_manager = SimpleNamespace(
        operations_runtime=TaskOperationRuntime(),
        current_task_id="task_budget_test",
        get_task_info=lambda task_id: task_info,
    )
    agent = SimpleNamespace(
        model=_CountingModel(value=101),
        task_manager=task_manager,
        team_id="team-1",
        id="agent-1",
        named_agent_type="CodeWritingAgent",
    )
    event = _event(
        {
            "toolUseId": "tool_large",
            "status": "success",
            "content": [{"text": "x" * 500}],
        },
        invocation_state,
        agent=agent,
    )

    bind_task("task_budget_test")  # the hook runs in the turn of this task (tests.task_work_support)
    offloader._after_tool_call(event)

    assert event.result["status"] == "success"
    assert event.result["toolUseId"] == "tool_large"
    payload = json.loads(event.result["content"][0]["text"])
    assert payload["offloaded_tool_result"] is True
    assert "inspect_tool_result_artifact" in payload["message"]
    assert payload["task_id"] == "task_budget_test"
    assert payload["conversation_id"] == "conversation-1"
    assert payload["artifact_manifest_path"].startswith(str(_artifact_root(tmp_path)))
    assert payload["blocks"][0]["content_type"] == "text/plain"
    manifest = json.loads(
        open(payload["artifact_manifest_path"], encoding="utf-8").read()
    )
    assert manifest["task_id"] == "task_budget_test"
    assert manifest["conversation_id"] == "conversation-1"
    assert manifest["team_id"] == "team-1"
    assert manifest["agent_id"] == "agent-1"
    assert manifest["named_agent_type"] == "CodeWritingAgent"
    assert manifest["tool_name"] == "large_tool"
    assert manifest["tool_use_id"] == "tool_large"
    assert manifest["original_status"] == "success"
    events = invocation_state["request_state"][TaskAwareToolResultOffloader._EVENTS_KEY]
    assert events[0]["artifact_manifest_path"] == payload["artifact_manifest_path"]
    assert events[0]["offload_kind"] == "per_call_limit"


def test_tool_result_offloader_skips_already_offloaded_payload(tmp_path):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    model = _CountingModel(value=101)
    result = {
        "toolUseId": "tool_large",
        "status": "success",
        "content": [
            {
                "text": json.dumps(
                    {"offloaded_tool_result": True, "artifact_manifest_path": "x"}
                )
            }
        ],
    }
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=100, model=model, artifact_root=_artifact_root(tmp_path)
    )
    event = _event(result, {"request_state": {}})

    offloader._after_tool_call(event)

    assert event.result is result
    assert not model.calls


class _ApproxTokenModel:
    async def count_tokens(
        self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None
    ):
        del tool_specs, system_prompt, system_prompt_content
        return max(1, len(json.dumps(messages, ensure_ascii=False, default=str)) // 4)


def _tool_event(tool_name: str, text: str, *, tool_use_id: str = "tool_1", tool_use=None, selected_tool=None):
    return AfterToolCallEvent(
        agent=SimpleNamespace(model=_ApproxTokenModel(), team_id="team-1", id="agent-1", named_agent_type="TeamLead"),
        selected_tool=selected_tool or SimpleNamespace(tool_name=tool_name),
        tool_use=tool_use if tool_use is not None else {"name": tool_name, "toolUseId": tool_use_id, "input": {}},
        invocation_state={"request_state": {}},
        result={
            "toolUseId": tool_use_id,
            "status": "success",
            "content": [{"text": text}],
        },
    )


def _category_sample(category: str) -> str:
    if category == "html_document":
        return "<!DOCTYPE html><html><head><title>Page</title></head><body>" + ("<div>item text</div>" * 200) + "</body></html>"
    if category == "javascript_or_bundle":
        return "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 120) + "];"
    if category == "css_or_style_blob":
        return "<style>" + ("@media (max-width:600px){.box{display:flex;color:#111;margin:4px;padding:4px;font-size:12px;}}" * 40) + "</style>"
    if category == "base64_or_binary_like":
        return "data:image/png;base64," + ("QUJDREVGR0hJSktMTU5PUA==" * 120)
    if category == "minified_or_low_entropy_noise":
        return ("a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6," * 150)
    if category == "xml_or_svg":
        return (
            '<?xml version="1.0"?>\n<urlset>\n'
            + "\n".join(f"  <url><loc>https://example.invalid/page/{i}</loc></url>" for i in range(120))
            + "\n</urlset>"
        )
    if category == "html_boilerplate_text":
        return ("Cookie preferences and privacy policy. Subscribe or sign in for related articles and advertisement choices. " * 90)
    if category == "json_large":
        return json.dumps({"items": [{"id": i, "summary": "row payload text " * 12} for i in range(180)]})
    if category == "log_or_trace":
        return "\n".join(
            f"2026-12-19 12:00:{i % 60:02d} ERROR worker[{i}] Traceback Exception Caused by failure detail " + ("x" * 160)
            for i in range(140)
        )
    if category == "csv_or_table":
        return "\n".join(
            f"col_a_{i},col_b_{i},col_c_{i},col_d_{i}," + ("value_" * 30)
            for i in range(160)
        )
    if category == "agent_transcript":
        return "\n".join(
            f"User: question {i}\nThought: reasoning {i}\nAction: search\nObservation: result {'z' * 120}\nAssistant: answer {i}"
            for i in range(130)
        )
    if category == "code_file":
        return "\n".join(
            f"def generated_handler_{i}(value: int) -> int:\n    return value + {i}  # " + ("comment " * 25)
            for i in range(140)
        )
    raise AssertionError(f"Unknown category: {category}")


import pytest  # noqa: E402


@pytest.mark.parametrize(
    "category",
    [
        "html_document",
        "javascript_or_bundle",
        "css_or_style_blob",
        "base64_or_binary_like",
        "minified_or_low_entropy_noise",
        "xml_or_svg",
        "html_boilerplate_text",
        "json_large",
        "log_or_trace",
        "csv_or_table",
        "agent_transcript",
        "code_file",
    ],
)
def test_ingestion_hygiene_classifies_all_twelve_categories_once(tmp_path, category):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    sample = _category_sample(category)
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    event = _tool_event("web_fetch", sample, tool_use_id=f"call_{category}")
    bind_task("task_hygiene_all")

    offloader._after_tool_call(event)

    payload = json.loads(event.result["content"][0]["text"])
    assert payload["offloaded_tool_result"] is True
    assert payload["filtered_tool_result"] is True
    assert payload["filter"] == category
    assert payload["artifact_only"] is False
    assert payload["head"]
    assert payload["original_chars"] == len(sample)
    manifest = json.loads(open(payload["artifact_manifest_path"], encoding="utf-8").read())
    assert manifest["reason"] == category
    stored_text = open(manifest["blocks"][0]["path"], encoding="utf-8").read()
    assert stored_text == sample
    events = event.invocation_state["request_state"][TaskAwareToolResultOffloader._EVENTS_KEY]
    assert len(events) == 1
    assert events[0]["offload_kind"] == "ingestion_hygiene"
    assert events[0]["filter"] == category


def test_normal_traceback_and_code_read_reach_model_whole_while_bundle_offloads(tmp_path):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_clarity_thresholds")

    # ~2,100-token pytest traceback reaches the model whole
    traceback_text = "\n".join(
        f"2026-12-19 12:00:{i % 60:02d} ERROR Traceback Exception in test_{i}: " + ("detail " * 12)
        for i in range(60)
    )
    assert 1900 <= len(traceback_text) // 4 <= 2500
    tb_event = _tool_event("bash_exec", traceback_text, tool_use_id="tb_1")
    offloader._after_tool_call(tb_event)
    assert tb_event.result["content"][0]["text"] == traceback_text

    # ~5,100-token source file reaches the model whole (both direct and file_read)
    code_text = "\n".join(
        f"def helper_{i}(arg: int) -> int:\n    return arg + {i}  # " + ("note " * 18)
        for i in range(135)
    )
    assert 4800 <= len(code_text) // 4 <= 5600
    code_event = _tool_event("bash_exec", code_text, tool_use_id="code_1")
    offloader._after_tool_call(code_event)
    assert code_event.result["content"][0]["text"] == code_text

    file_read_event = _tool_event("file_read", code_text, tool_use_id="code_2")
    offloader._after_tool_call(file_read_event)
    assert file_read_event.result["content"][0]["text"] == code_text

    # Large minified JS bundle well under max_tokens_per_call offloads once at ingestion
    bundle_text = "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 150) + "];"
    bundle_event = _tool_event("web_fetch", bundle_text, tool_use_id="js_1")
    offloader._after_tool_call(bundle_event)
    payload = json.loads(bundle_event.result["content"][0]["text"])
    assert payload["offloaded_tool_result"] is True
    assert payload["filtered_tool_result"] is True
    assert payload["filter"] == "javascript_or_bundle"
    assert len(bundle_event.invocation_state["request_state"][TaskAwareToolResultOffloader._EVENTS_KEY]) == 1


def test_ingestion_hygiene_exempts_content_readers_tool_scripts_and_structured_outputs(tmp_path):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader
    from custom_tools.tool_script_context import tool_script_call

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_exemptions")
    html = _category_sample("html_document")

    # Direct file_read and call_tool(file_read) are exempt from eager hygiene
    direct_read = _tool_event("file_read", html, tool_use_id="fr_1")
    offloader._after_tool_call(direct_read)
    assert direct_read.result["content"][0]["text"] == html

    wrapped_read = _tool_event(
        "call_tool",
        html,
        tool_use_id="fr_2",
        tool_use={"name": "call_tool", "toolUseId": "fr_2", "input": {"name": "file_read", "inputs": {"path": "a.html"}}},
    )
    offloader._after_tool_call(wrapped_read)
    assert wrapped_read.result["content"][0]["text"] == html

    # inspect_tool_result_artifact is exempt so reading slices never loops
    inspect_event = _tool_event("inspect_tool_result_artifact", html, tool_use_id="insp_1")
    offloader._after_tool_call(inspect_event)
    assert inspect_event.result["content"][0]["text"] == html

    # Structured output tools are exempt
    structured_event = _tool_event(
        "ModelAgentTurnDecision",
        html,
        tool_use_id="so_1",
        selected_tool=SimpleNamespace(tool_name="ModelAgentTurnDecision", tool_type="structured_output"),
    )
    offloader._after_tool_call(structured_event)
    assert structured_event.result["content"][0]["text"] == html

    # Nested tool script calls are exempt
    script_event = _tool_event("web_fetch", html, tool_use_id="ts_1")
    with tool_script_call():
        offloader._after_tool_call(script_event)
    assert script_event.result["content"][0]["text"] == html

    # Disabling inner_loop_context disables ingestion hygiene while keeping per-call limit intact
    disabled_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        inner_loop_context={"enabled": False},
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    disabled_event = _tool_event("web_fetch", html, tool_use_id="dis_1")
    disabled_offloader._after_tool_call(disabled_event)
    assert disabled_event.result["content"][0]["text"] == html


def test_ingestion_hygiene_runs_when_max_tokens_per_call_is_none_and_honors_overrides(tmp_path):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=None,
        inner_loop_context={
            "enabled": True,
            "preserve_head_tokens": 1000,
            "preserve_tail_tokens": 1000,
            "filters": {
                "log_or_trace": {"enabled": True, "trigger_tokens": 2000},
            },
        },
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_no_per_call_limit")

    # Noise still offloads eagerly even when max_tokens_per_call is None, and
    # preview stays strictly smaller than the original despite large preserve_* defaults.
    html = _category_sample("html_document")
    html_event = _tool_event("web_fetch", html, tool_use_id="h_1")
    offloader._after_tool_call(html_event)
    html_payload = json.loads(html_event.result["content"][0]["text"])
    assert html_payload["filter"] == "html_document"
    assert html_payload["retained_tokens"] < html_payload["original_tokens"]

    # Normal 2,100-token traceback still reaches model whole when max_tokens_per_call=None
    traceback_text = "\n".join(
        f"2026-12-19 12:00:{i % 60:02d} ERROR Traceback Exception in test_{i}: " + ("detail " * 12)
        for i in range(60)
    )
    tb_event = _tool_event("bash_exec", traceback_text, tool_use_id="tb_small")
    offloader._after_tool_call(tb_event)
    assert tb_event.result["content"][0]["text"] == traceback_text

    # Giant >6,250-token traceback offloads once at ingestion even with max_tokens_per_call=None
    giant_log = _category_sample("log_or_trace")
    giant_event = _tool_event("bash_exec", giant_log, tool_use_id="tb_giant")
    offloader._after_tool_call(giant_event)
    giant_payload = json.loads(giant_event.result["content"][0]["text"])
    assert giant_payload["filter"] == "log_or_trace"

    # Comms-shaped JSON below comms_json_trigger_tokens stays lenient
    comms_json = json.dumps(
        {"message_class": "TaskResponse", "items": [{"id": i, "body": "message " * 15} for i in range(180)]}
    )
    comms_event = _tool_event("bus_read", comms_json, tool_use_id="comms_1")
    offloader._after_tool_call(comms_event)
    assert comms_event.result["content"][0]["text"] == comms_json

    # Explicit ingestion_trigger_tokens override lowers the semantic threshold
    override_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=None,
        inner_loop_context={"filters": {"log_or_trace": {"ingestion_trigger_tokens": 500}}},
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    override_event = _tool_event("bash_exec", traceback_text, tool_use_id="tb_override")
    override_offloader._after_tool_call(override_event)
    assert json.loads(override_event.result["content"][0]["text"])["filter"] == "log_or_trace"

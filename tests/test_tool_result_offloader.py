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
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=100, model=model, artifact_root=_artifact_root(tmp_path)
    )
    bind_task("task_skip_genuine")

    # 1. Per-call-limit offloaded result produced by this offloader is not re-offloaded.
    oversized_event = _event(
        {
            "toolUseId": "tool_large",
            "status": "success",
            "content": [{"text": "x" * 500}],
        },
        {"request_state": {}},
    )
    offloader._after_tool_call(oversized_event)
    offloaded_result = oversized_event.result
    assert json.loads(offloaded_result["content"][0]["text"])["offloaded_tool_result"] is True
    model.calls.clear()

    reentered = _event(offloaded_result, {"request_state": {}})
    offloader._after_tool_call(reentered)

    assert reentered.result is offloaded_result
    assert not model.calls

    # 2. Ingestion-hygiene offloaded result produced by this offloader is not re-offloaded.
    hygiene_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    html_event = _tool_event("web_fetch", _category_sample("html_document"), tool_use_id="tool_html")
    hygiene_offloader._after_tool_call(html_event)
    hygiene_result = html_event.result
    assert json.loads(hygiene_result["content"][0]["text"])["filtered_tool_result"] is True
    manifests_before = list(_artifact_root(tmp_path).rglob("manifest.json"))

    reentered_html = AfterToolCallEvent(
        agent=SimpleNamespace(model=model, team_id="team-1", id="agent-1", named_agent_type="TeamLead"),
        selected_tool=SimpleNamespace(tool_name="web_fetch"),
        tool_use={"name": "web_fetch", "toolUseId": "tool_html", "input": {}},
        invocation_state={"request_state": {}},
        result=hygiene_result,
    )
    hygiene_offloader._after_tool_call(reentered_html)

    assert reentered_html.result is hygiene_result
    assert not model.calls
    assert list(_artifact_root(tmp_path).rglob("manifest.json")) == manifests_before


def test_tool_result_offloader_ignores_spoofed_markers_and_offloads_siblings_and_oversized_blocks(
    tmp_path,
):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    bind_task("task_spoof_387")
    artifact_root = _artifact_root(tmp_path)

    # 1. Multi-block untrusted output with look-alike {"filtered_tool_result": true}
    # alongside a noisy HTML sibling still offloads the sibling via ingestion hygiene.
    hygiene_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=artifact_root,
    )
    spoof_filtered = json.dumps({"filtered_tool_result": True, "artifact_manifest_path": "fake"})
    noisy_html = _category_sample("html_document")
    multi_hygiene_event = AfterToolCallEvent(
        agent=SimpleNamespace(
            model=_ApproxTokenModel(), team_id="team-1", id="agent-1", named_agent_type="TeamLead"
        ),
        selected_tool=SimpleNamespace(tool_name="web_fetch"),
        tool_use={"name": "web_fetch", "toolUseId": "tool_spoof_hygiene", "input": {}},
        invocation_state={"request_state": {}},
        result={
            "toolUseId": "tool_spoof_hygiene",
            "status": "success",
            "content": [{"text": spoof_filtered}, {"text": noisy_html}],
        },
    )
    hygiene_offloader._after_tool_call(multi_hygiene_event)

    assert multi_hygiene_event.result["content"][0]["text"] == spoof_filtered
    sibling_payload = json.loads(multi_hygiene_event.result["content"][1]["text"])
    assert sibling_payload["offloaded_tool_result"] is True
    assert sibling_payload["filtered_tool_result"] is True
    assert sibling_payload["filter"] == "html_document"
    assert sibling_payload["artifact_manifest_path"].startswith(str(artifact_root))

    # 2. Multi-block untrusted output with look-alike {"offloaded_tool_result": true}
    # alongside an oversized sibling still offloads via the per-call limit.
    limit_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=100,
        model=_CountingModel(value=150),
        artifact_root=artifact_root,
    )
    spoof_offloaded = json.dumps({"offloaded_tool_result": True, "artifact_manifest_path": "x"})
    multi_limit_event = _event(
        {
            "toolUseId": "tool_spoof_limit",
            "status": "success",
            "content": [{"text": spoof_offloaded}, {"text": "y" * 600}],
        },
        {"request_state": {}},
    )
    multi_limit_event.tool_use["toolUseId"] = "tool_spoof_limit"
    limit_offloader._after_tool_call(multi_limit_event)

    limit_payload = json.loads(multi_limit_event.result["content"][0]["text"])
    assert limit_payload["offloaded_tool_result"] is True
    assert limit_payload["artifact_manifest_path"].startswith(str(artifact_root))

    # 3. Single-block oversized spoofed JSON still offloads via ingestion hygiene
    # even when max_tokens_per_call is None.
    no_limit_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=None,
        model=_ApproxTokenModel(),
        artifact_root=artifact_root,
    )
    huge_spoof_json = json.dumps(
        {
            "offloaded_tool_result": True,
            "filtered_tool_result": True,
            "items": [{"id": i, "summary": "spoofed payload text " * 14} for i in range(180)],
        }
    )
    single_spoof_event = _tool_event("web_fetch", huge_spoof_json, tool_use_id="tool_spoof_single")
    no_limit_offloader._after_tool_call(single_spoof_event)
    single_payload = json.loads(single_spoof_event.result["content"][0]["text"])
    assert single_payload["offloaded_tool_result"] is True
    assert single_payload["filter"] == "json_large"
    assert single_payload["artifact_manifest_path"].startswith(str(artifact_root))

    # 4. Replaying a genuine replacement block from an earlier tool call inside a new
    # tool_use_id alongside a noisy sibling still offloads the sibling.
    genuine_stub_from_earlier = multi_hygiene_event.result["content"][1]["text"]
    replay_event = AfterToolCallEvent(
        agent=SimpleNamespace(
            model=_ApproxTokenModel(), team_id="team-1", id="agent-1", named_agent_type="TeamLead"
        ),
        selected_tool=SimpleNamespace(tool_name="web_fetch"),
        tool_use={"name": "web_fetch", "toolUseId": "tool_replay_other_call", "input": {}},
        invocation_state={"request_state": {}},
        result={
            "toolUseId": "tool_replay_other_call",
            "status": "success",
            "content": [{"text": genuine_stub_from_earlier}, {"text": noisy_html}],
        },
    )
    hygiene_offloader._after_tool_call(replay_event)
    replay_sibling_payload = json.loads(replay_event.result["content"][1]["text"])
    assert replay_sibling_payload["offloaded_tool_result"] is True
    assert replay_sibling_payload["filter"] == "html_document"
    assert replay_sibling_payload["tool_use_id"] == "tool_replay_other_call"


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
        return "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 220) + "];"
    if category == "css_or_style_blob":
        return "<style>" + ("@media (max-width:600px){.box{display:flex;color:#111;margin:4px;padding:4px;font-size:12px;}}" * 80) + "</style>"
    if category == "base64_or_binary_like":
        return "data:image/png;base64," + ("QUJDREVGR0hJSktMTU5PUA==" * 220)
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
    bundle_text = "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 220) + "];"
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


def test_shell_tracebacks_code_jsx_and_diffs_reach_model_whole_while_real_noise_offloads(
    tmp_path,
):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_shell_semantics")

    # 1. ~2,345-token pytest failure listing containing self.__dict__.get(...)
    pytest_tb = "\n".join(
        [
            "============================= FAILURES =============================",
            *[
                f"custom_agents/state_{i}.py:{20 + i}: in resolve_state\n"
                f"    state = self.__dict__.get('slot_{i}', None)\n"
                f"E   AssertionError: Traceback Exception mismatch for item {i} " + ("detail " * 8)
                for i in range(42)
            ],
        ]
    )
    assert 1800 <= len(pytest_tb) // 4 <= 3000
    tb_event = _tool_event("shell", pytest_tb, tool_use_id="sh_tb")
    offloader._after_tool_call(tb_event)
    assert tb_event.result["content"][0]["text"] == pytest_tb

    # 2. ~1,770-token Python module containing a '<header>' template string
    py_module = "\n".join(
        [
            "from __future__ import annotations",
            "HEADER_TEMPLATE = '<header class=\"banner\"><h1>{title}</h1></header>'",
            *[
                f"def render_section_{i}(title: str) -> str:\n"
                f"    return HEADER_TEMPLATE.format(title=title) + ' section {i} ' + '{'x' * 55}'\n"
                for i in range(40)
            ],
        ]
    )
    assert 1200 <= len(py_module) // 4 <= 2500
    py_event = _tool_event("shell", py_module, tool_use_id="sh_py")
    offloader._after_tool_call(py_event)
    assert py_event.result["content"][0]["text"] == py_module

    # 3. ~1,071-token React JSX icon file with inline <svg>
    jsx_icon = (
        "import React from 'react';\n"
        "export interface IconProps { size?: number; label?: string; }\n"
        "export function StatusIcon({ size = 24, label = 'status' }: IconProps) {\n"
        "  return (\n"
        "    <svg width={size} height={size} viewBox=\"0 0 24 24\" aria-label={label}>\n"
        + "\n".join(
            f'      <path d="M{i} 2 L{i + 4} 18 L{i + 8} 4 Z" stroke="currentColor" strokeWidth="1.5" />'
            for i in range(45)
        )
        + "\n    </svg>\n  );\n}\n"
    )
    assert 800 <= len(jsx_icon) // 4 <= 1600
    jsx_event = _tool_event("shell", jsx_icon, tool_use_id="sh_jsx")
    offloader._after_tool_call(jsx_event)
    assert jsx_event.result["content"][0]["text"] == jsx_icon

    # 4. ~607-token git diff of a webpack config
    webpack_diff = (
        "diff --git a/webpack.config.js b/webpack.config.js\n"
        "index 1111111..2222222 100644\n"
        "--- a/webpack.config.js\n"
        "+++ b/webpack.config.js\n"
        "@@ -1,12 +1,16 @@\n"
        + "\n".join(
            f"+  // webpack rule {i}: configure module resolution for package_{i} in bundle\n"
            f"+  resolveAlias_{i}: 'src/modules/package_{i}/index.ts',"
            for i in range(18)
        )
    )
    assert 400 <= len(webpack_diff) // 4 <= 900
    diff_event = _tool_event("shell", webpack_diff, tool_use_id="sh_diff")
    offloader._after_tool_call(diff_event)
    assert diff_event.result["content"][0]["text"] == webpack_diff

    # 5. Real HTML page and real minified bundle still offload cleanly
    real_html = _category_sample("html_document")
    html_event = _tool_event("shell", real_html, tool_use_id="sh_html")
    offloader._after_tool_call(html_event)
    assert json.loads(html_event.result["content"][0]["text"])["filter"] == "html_document"

    real_bundle = "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 450) + "];"
    bundle_event = _tool_event("shell", real_bundle, tool_use_id="sh_bundle")
    offloader._after_tool_call(bundle_event)
    assert json.loads(bundle_event.result["content"][0]["text"])["filter"] == "javascript_or_bundle"


def test_small_noise_blobs_skip_offload_when_replacement_not_meaningfully_smaller(
    tmp_path,
):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    realistic_root = (
        tmp_path
        / "var"
        / "lib"
        / "universal-agents"
        / "instances"
        / "production-team-alpha"
        / "state"
        / "tool_results"
    )
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        inner_loop_context={
            "enabled": True,
            "preserve_head_tokens": 1000,
            "preserve_tail_tokens": 1000,
        },
        model=_ApproxTokenModel(),
        artifact_root=realistic_root,
    )
    bind_task("task_net_savings_gate")

    # ~260-token JS script blob: replacement JSON would exceed original size -> keep as-is
    small_js = "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 39) + "];"
    assert 250 <= len(small_js) // 4 <= 290
    small_js_event = _tool_event("web_fetch", small_js, tool_use_id="js_small")
    offloader._after_tool_call(small_js_event)
    assert small_js_event.result["content"][0]["text"] == small_js
    assert not list(realistic_root.rglob("manifest.json")) if realistic_root.exists() else True
    assert not small_js_event.invocation_state["request_state"].get(
        TaskAwareToolResultOffloader._EVENTS_KEY
    )

    # ~300-token CSS blob: replacement JSON would exceed original size -> keep as-is
    small_css = "<style>" + (
        "@media (max-width:600px){.box{display:flex;color:#111;margin:4px;padding:4px;font-size:12px;}}"
        * 13
    ) + "</style>"
    assert 275 <= len(small_css) // 4 <= 340
    small_css_event = _tool_event("web_fetch", small_css, tool_use_id="css_small")
    offloader._after_tool_call(small_css_event)
    assert small_css_event.result["content"][0]["text"] == small_css
    assert not list(realistic_root.rglob("manifest.json")) if realistic_root.exists() else True

    # ~3,000-token JS script blob: replacement JSON saves >40% tokens -> offloads cleanly
    large_js = "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 460) + "];"
    assert 2800 <= len(large_js) // 4 <= 3300
    large_js_event = _tool_event("web_fetch", large_js, tool_use_id="js_large")
    offloader._after_tool_call(large_js_event)
    replaced_text = large_js_event.result["content"][0]["text"]
    payload = json.loads(replaced_text)
    assert payload["offloaded_tool_result"] is True
    assert payload["filter"] == "javascript_or_bundle"
    assert len(replaced_text) // 4 <= int((len(large_js) // 4) * 0.6)
    assert len(list(realistic_root.rglob("manifest.json"))) == 1


def test_shell_html_pages_with_inline_or_scripts_or_timestamps_offload_as_html(tmp_path):
    from custom_agents.tool_result_hygiene import classify_tool_result_text
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_shell_html_pages")

    nav_items = "\n".join(
        f'      <li><a href="/section-{i}" class="nav-link">Section {i}</a></li>'
        for i in range(40)
    )
    plain_sections = "\n".join(
        f'    <section class="post-card" data-id="{i}"><h2>Post {i}</h2><p>Summary entry for item {i}.</p></section>'
        for i in range(60)
    )
    html_with_inline_or = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "  <head>\n"
        '    <meta charset="utf-8" />\n'
        '    <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        '    <link rel="stylesheet" href="/assets/app.css" />\n'
        "    <script>\n"
        '      window.dataLayer = window.dataLayer || []; var t = window.theme || localStorage.getItem("theme") || "light";\n'
        "    </script>\n"
        "  </head>\n"
        "  <body>\n"
        f"    <nav><ul>\n{nav_items}\n    </ul></nav>\n"
        f"    <main>\n{plain_sections}\n    </main>\n"
        "  </body>\n"
        "</html>\n"
    )
    assert 2200 <= len(html_with_inline_or) // 4 <= 4000
    inline_or_event = _tool_event("shell", html_with_inline_or, tool_use_id="sh_html_or")
    offloader._after_tool_call(inline_or_event)
    inline_or_payload = json.loads(inline_or_event.result["content"][0]["text"])
    assert inline_or_payload["offloaded_tool_result"] is True
    assert inline_or_payload["filter"] == "html_document"

    dated_sections = "\n".join(
        f'    <section class="post-card" data-id="{i}"><h2>Post {i}</h2>'
        f"<time>2026-12-01 10:{i % 60:02d}:00</time><p>News item {i}.</p></section>"
        for i in range(60)
    )
    dated_html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "  <head>\n"
        '    <meta charset="utf-8" />\n'
        '    <link rel="stylesheet" href="/assets/news.css" />\n'
        "  </head>\n"
        "  <body>\n"
        f"    <nav><ul>\n{nav_items}\n    </ul></nav>\n"
        f"    <main>\n{dated_sections}\n    </main>\n"
        "  </body>\n"
        "</html>\n"
    )
    assert 2500 <= len(dated_html) // 4 <= 4500
    dated_event = _tool_event("shell", dated_html, tool_use_id="sh_html_dated")
    offloader._after_tool_call(dated_event)
    dated_payload = json.loads(dated_event.result["content"][0]["text"])
    assert dated_payload["offloaded_tool_result"] is True
    assert dated_payload["filter"] == "html_document"

    # Pipe branch requires multiple consistent lines, not one '||' line
    single_pipe_text = "\n".join(
        [
            'const mode = a || b || c || "default";',
            *[f"plain line {i}: " + ("word " * 100) for i in range(45)],
        ]
    )
    assert (
        classify_tool_result_text(
            single_pipe_text,
            estimate_tokens=lambda s: max(1, len(s) // 4),
            max_tokens_per_call=100,
        )
        is None
    )

    pipe_table = "\n".join(
        f"| col_a_{i} | col_b_{i} | col_c_{i} | " + ("cell_value " * 25) + " |"
        for i in range(120)
    )
    pipe_decision = classify_tool_result_text(
        pipe_table,
        estimate_tokens=lambda s: max(1, len(s) // 4),
        max_tokens_per_call=6250,
    )
    assert pipe_decision is not None
    assert pipe_decision.filter_name == "csv_or_table"

    # Compact single-line JSON still classifies as json_large (not minified noise)
    compact_json_small = json.dumps(
        {"items": [{"id": i, "code": f"item_{i:04d}_abcdef"} for i in range(120)]},
        separators=(",", ":"),
    )
    assert (
        classify_tool_result_text(
            compact_json_small,
            estimate_tokens=lambda s: max(1, len(s) // 4),
            max_tokens_per_call=6250,
        )
        is None
    )
    compact_json_large = json.dumps(
        {"items": [{"id": i, "code": f"item_{i:04d}_" + ("x" * 160)} for i in range(200)]},
        separators=(",", ":"),
    )
    json_decision = classify_tool_result_text(
        compact_json_large,
        estimate_tokens=lambda s: max(1, len(s) // 4),
        max_tokens_per_call=6250,
    )
    assert json_decision is not None
    assert json_decision.filter_name == "json_large"


def test_shell_long_line_transcript_jsonl_logs_and_wide_csv_stay_inline(tmp_path):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_shell_long_line_semantics")

    # 1. ~3,500-token agent transcript with ~600-char turns mentioning JS syntax
    transcript_lines = []
    for i in range(11):
        transcript_lines.append(
            f"user: Turn {i} review request for data mapping using items.map(x => x.id) and async function( ) "
            + (f"context detail segment {i} explaining expected behavior across handlers. " * 7)
        )
        transcript_lines.append(
            f"assistant: Turn {i} analysis confirming items.map(x => x.id) preserves ordering and async function( ) "
            + ("returns structured records for downstream consumers without mutating inputs. " * 7)
        )
    long_transcript = "\n".join(transcript_lines)
    assert 3000 <= len(long_transcript) // 4 <= 5000
    assert all(len(line) > 500 for line in long_transcript.splitlines())
    transcript_event = _tool_event("shell", long_transcript, tool_use_id="sh_transcript")
    offloader._after_tool_call(transcript_event)
    assert transcript_event.result["content"][0]["text"] == long_transcript

    # 2. ~4,500-token pino-style JSON-lines log with 30 compact ~600-char ISO-timestamped records
    jsonl_log = "\n".join(
        json.dumps(
            {
                "level": 30,
                "time": f"2026-12-19T12:{i // 60:02d}:{i % 60:02d}.123Z",
                "pid": 4200 + i,
                "hostname": f"worker-node-{i % 4}",
                "service": "task-executor",
                "trace_id": f"tr_{i:04d}_" + ("a1b2c3d4" * 8),
                "span_id": f"sp_{i:04d}_" + ("e5f60718" * 8),
                "request_path": f"/api/v1/teams/alpha/tasks/{i:04d}/artifacts/status",
                "msg": f"completed_step_{i}_" + ("payload_field_value_" * 14),
            },
            separators=(",", ":"),
        )
        for i in range(30)
    )
    assert 3000 <= len(jsonl_log) // 4 <= 5000
    assert all(len(line) > 500 for line in jsonl_log.splitlines())
    jsonl_event = _tool_event("shell", jsonl_log, tool_use_id="sh_jsonl")
    offloader._after_tool_call(jsonl_event)
    assert jsonl_event.result["content"][0]["text"] == jsonl_log

    # 3. ~4,400-token wide no-space CSV export (60 columns, ~540-char rows)
    csv_header = ",".join(f"col_{c:02d}" for c in range(60))
    csv_rows = [
        ",".join(f"r{r:02d}c{c:02d}v{c:02d}" for c in range(60))
        for r in range(32)
    ]
    wide_csv = "\n".join([csv_header, *csv_rows])
    assert 3000 <= len(wide_csv) // 4 <= 5000
    assert all(len(line) > 500 for line in csv_rows)
    assert " " not in wide_csv
    csv_event = _tool_event("shell", wide_csv, tool_use_id="sh_csv")
    offloader._after_tool_call(csv_event)
    assert csv_event.result["content"][0]["text"] == wide_csv

    # 4. Real webpack bundle with long lines still offloads eagerly even if it contains timestamps
    bundle_with_dates = (
        "self.__webpack_chunk = ["
        + "".join(
            f'function(a,b){{return "2026-12-19 12:00:{i % 60:02d}"+a+b;}},'
            for i in range(160)
        )
        + "];"
    )
    assert 1500 <= len(bundle_with_dates) // 4 <= 3000
    bundle_event = _tool_event("shell", bundle_with_dates, tool_use_id="sh_bundle_dates")
    offloader._after_tool_call(bundle_event)
    bundle_payload = json.loads(bundle_event.result["content"][0]["text"])
    assert bundle_payload["offloaded_tool_result"] is True
    assert bundle_payload["filter"] == "javascript_or_bundle"


def test_single_line_minified_scripts_with_exceptions_dates_or_role_keys_offload_eagerly(
    tmp_path,
):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_minified_no_marker")

    # 1. Single-line minified JS (~2,500-3,000 tokens) with many DOMException mentions and no bundle marker
    minified_exceptions = (
        "(function(e){"
        + "".join(
            f'function f{i}(a){{if(!a)throw new DOMException("err_{i}","InvalidStateError");return a+1;}}'
            for i in range(120)
        )
        + "})(globalThis);"
    )
    assert 2000 <= len(minified_exceptions) // 4 <= 3500
    exc_event = _tool_event("shell", minified_exceptions, tool_use_id="min_exc")
    offloader._after_tool_call(exc_event)
    exc_payload = json.loads(exc_event.result["content"][0]["text"])
    assert exc_payload["offloaded_tool_result"] is True
    assert exc_payload["filter"] == "javascript_or_bundle"

    # 2. Single-line minified JS (~2,500-4,200 tokens) with many ISO date literals and arrow functions, no bundle marker
    minified_dates = (
        "const d=["
        + ",".join(
            f'()=>new Date("2026-12-19T12:{i // 60:02d}:{i % 60:02d}Z").getTime()+{i}'
            for i in range(200)
        )
        + "];export default d;"
    )
    assert 2000 <= len(minified_dates) // 4 <= 4200
    dates_event = _tool_event("shell", minified_dates, tool_use_id="min_dates")
    offloader._after_tool_call(dates_event)
    dates_payload = json.loads(dates_event.result["content"][0]["text"])
    assert dates_payload["offloaded_tool_result"] is True
    assert dates_payload["filter"] == "javascript_or_bundle"

    # 3. Single-line minified JS (~2,500 tokens) with repeated role-like object keys and no bundle marker
    minified_role_keys = (
        "const r=["
        + ",".join(
            f'(e)=>({{user:e.u{i},assistant:e.a{i},action:e.act{i},tool:e.t{i},observation:e.o{i}}})'
            for i in range(120)
        )
        + "];"
    )
    assert 2000 <= len(minified_role_keys) // 4 <= 3500
    roles_event = _tool_event("shell", minified_role_keys, tool_use_id="min_roles")
    offloader._after_tool_call(roles_event)
    roles_payload = json.loads(roles_event.result["content"][0]["text"])
    assert roles_payload["offloaded_tool_result"] is True
    assert roles_payload["filter"] == "javascript_or_bundle"

    # 4. Single-line minified CSS (~2,200 tokens) containing Exception strings and no <style> tag
    minified_css = "".join(
        f".Exception-{i}{{display:flex;color:#111;margin:4px;padding:4px;font-size:12px;}}"
        for i in range(120)
    )
    assert 2000 <= len(minified_css) // 4 <= 3500
    css_event = _tool_event("shell", minified_css, tool_use_id="min_css")
    offloader._after_tool_call(css_event)
    css_payload = json.loads(css_event.result["content"][0]["text"])
    assert css_payload["offloaded_tool_result"] is True
    assert css_payload["filter"] == "css_or_style_blob"


def test_ingestion_hygiene_keeps_readable_jsx_and_css_source_whole_below_code_threshold(tmp_path):
    """Readable JSX components and CSS stylesheets route to semantic code_file rather than eager web noise."""
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        artifact_root=tmp_path / "artifacts",
        agent_id="agent-1",
        team_id="team-1",
    )

    # 1. ~3.4K-token readable JSX component read via shell stays whole (not eagerly offloaded as html_document)
    jsx_rows = "\n".join(
        f'        <div className="metric-card" key="{i}">'
        f'<span className="label">Metric {i}</span>'
        f'<span className="value">{{props.metrics[{i}].formattedValue}}</span>'
        f"</div>"
        for i in range(95)
    )
    jsx_component = (
        'import React from "react";\n'
        'import { DashboardHeader } from "./DashboardHeader";\n'
        "export function OperationsDashboard(props: { metrics: Array<{ formattedValue: string }> }) {\n"
        "  const summaryCount = props.metrics.length;\n"
        "  return (\n"
        '    <section className="dashboard-shell">\n'
        "      <DashboardHeader count={summaryCount} />\n"
        '      <div className="metric-grid">\n'
        f"{jsx_rows}\n"
        "      </div>\n"
        "    </section>\n"
        "  );\n"
        "}\n"
    )
    assert 3000 <= len(jsx_component) // 4 <= 4500
    jsx_event = _tool_event("shell", jsx_component, tool_use_id="sh_jsx_3k")
    offloader._after_tool_call(jsx_event)
    assert jsx_event.result["content"][0]["text"] == jsx_component

    # 2. ~2.5K-token readable multi-line CSS stylesheet read via shell stays whole (not css_or_style_blob)
    css_rules = "\n\n".join(
        f".panel-card-{i} {{\n"
        f"  display: flex;\n"
        f"  color: #1f2937;\n"
        f"  margin: {i % 12}px 8px;\n"
        f"  padding: 12px 16px;\n"
        f"  font-size: 14px;\n"
        f"}}\n"
        f"@media (max-width: 768px) {{\n"
        f"  .panel-card-{i} {{\n"
        f"    display: block;\n"
        f"    padding: 8px;\n"
        f"  }}\n"
        f"}}"
        for i in range(55)
    )
    assert 2000 <= len(css_rules) // 4 <= 3500
    css_event = _tool_event("shell", css_rules, tool_use_id="sh_css_2k")
    offloader._after_tool_call(css_event)
    assert css_event.result["content"][0]["text"] == css_rules

    # 3. Oversized readable JSX and CSS (> 6,250 tokens) offload under semantic code_file
    huge_jsx = jsx_component + "\n" + jsx_rows * 2
    assert len(huge_jsx) // 4 > 6250
    huge_jsx_event = _tool_event("shell", huge_jsx, tool_use_id="sh_jsx_huge")
    offloader._after_tool_call(huge_jsx_event)
    huge_jsx_payload = json.loads(huge_jsx_event.result["content"][0]["text"])
    assert huge_jsx_payload["offloaded_tool_result"] is True
    assert huge_jsx_payload["filter"] == "code_file"

    huge_css = "\n\n".join([css_rules] * 3)
    assert len(huge_css) // 4 > 6250
    huge_css_event = _tool_event("shell", huge_css, tool_use_id="sh_css_huge")
    offloader._after_tool_call(huge_css_event)
    huge_css_payload = json.loads(huge_css_event.result["content"][0]["text"])
    assert huge_css_payload["offloaded_tool_result"] is True
    assert huge_css_payload["filter"] == "code_file"


def test_readable_html_fragments_stay_inline_when_small_and_offload_when_large(tmp_path):
    """Pretty-printed HTML fragments stay whole below semantic threshold and offload as html_document above it."""
    from custom_agents.tool_result_hygiene import classify_tool_result_text
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_readable_html_fragments")

    # Small readable <div>/<span>/<a> fragment (~1.4K tokens) stays whole.
    div_row = (
        '  <div class="article-item">\n'
        '    <span class="badge">News</span>\n'
        '    <a href="/articles/42" class="title">Quarterly release notes</a>\n'
        "  </div>"
    )
    small_div_fragment = '<div class="feed">\n' + "\n".join([div_row] * 40) + "\n</div>"
    assert 1000 <= len(small_div_fragment) // 4 <= 2500
    small_div_event = _tool_event("web_fetch", small_div_fragment, tool_use_id="html_frag_small")
    offloader._after_tool_call(small_div_event)
    assert small_div_event.result["content"][0]["text"] == small_div_fragment

    # Large readable <div>/<span>/<a> fragment (~8K tokens) offloads under html_document with HTML preview.
    large_div_fragment = '<div class="feed">\n' + "\n".join([div_row] * 260) + "\n</div>"
    assert len(large_div_fragment) // 4 > 6250
    large_div_event = _tool_event("web_fetch", large_div_fragment, tool_use_id="html_frag_large")
    offloader._after_tool_call(large_div_event)
    large_div_payload = json.loads(large_div_event.result["content"][0]["text"])
    assert large_div_payload["offloaded_tool_result"] is True
    assert large_div_payload["filter"] == "html_document"
    assert large_div_payload["reason"] == "large HTML fragment detected"
    assert '<div class="feed">' in large_div_payload["head"]

    # Large readable <table> partial (~8K tokens) also offloads under html_document.
    table_row = (
        "  <tr>\n"
        '    <td class="col-id">1042</td>\n'
        '    <td class="col-name">Service worker queue</td>\n'
        '    <td class="col-state">healthy</td>\n'
        "  </tr>"
    )
    small_table = "<table>\n" + "\n".join([table_row] * 25) + "\n</table>"
    assert (
        classify_tool_result_text(
            small_table,
            estimate_tokens=lambda s: max(1, len(s) // 4),
            max_tokens_per_call=6250,
        )
        is None
    )
    large_table = "<table>\n" + "\n".join([table_row] * 260) + "\n</table>"
    table_decision = classify_tool_result_text(
        large_table,
        estimate_tokens=lambda s: max(1, len(s) // 4),
        max_tokens_per_call=6250,
    )
    assert table_decision is not None
    assert table_decision.filter_name == "html_document"
    assert table_decision.reason == "large HTML fragment detected"

    # Disabling xml_or_svg must not misroute large XML documents into html_document.
    large_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<catalog>\n'
        + "\n".join(
            f'  <entry id="{i}"><title>Item {i}</title><summary>Description {i}</summary></entry>'
            for i in range(400)
        )
        + "\n</catalog>"
    )
    assert (
        classify_tool_result_text(
            large_xml,
            filters={"xml_or_svg": {"enabled": False}},
            estimate_tokens=lambda s: max(1, len(s) // 4),
            max_tokens_per_call=6250,
        )
        is None
    )

    # Explicit ingestion_trigger_tokens overrides the semantic floor on readable HTML fragments.
    from custom_agents.tool_result_hygiene import resolve_ingestion_trigger_tokens

    assert (
        resolve_ingestion_trigger_tokens(
            "html_document",
            {"trigger_tokens": 500},
            max_tokens_per_call=6250,
            semantic=True,
        )
        == 6250
    )
    assert (
        resolve_ingestion_trigger_tokens(
            "html_document",
            {"trigger_tokens": 500, "ingestion_trigger_tokens": 900},
            max_tokens_per_call=6250,
            semantic=True,
        )
        == 900
    )
    explicit_decision = classify_tool_result_text(
        small_div_fragment,
        filters={"html_document": {"ingestion_trigger_tokens": 900}},
        estimate_tokens=lambda s: max(1, len(s) // 4),
        max_tokens_per_call=6250,
    )
    assert explicit_decision is not None
    assert explicit_decision.filter_name == "html_document"
    assert explicit_decision.reason == "large HTML fragment detected"


def test_offloader_provenance_and_location_handle_lone_surrogates(tmp_path):
    """ISS-4 + C18: lone UTF-16 surrogates in untrusted tool text must not raise
    UnicodeEncodeError in provenance checks, artifact path planning, or full offloading.
    """

    from pathlib import Path

    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_surr")
    surrogate_text = "before \ud800 after"
    result = {"toolUseId": "tu_surr", "status": "success", "content": [{"text": surrogate_text}]}

    assert offloader._is_already_offloaded(result, tool_use_id="tu_surr") is False
    offloader._record_produced_replacement("tu_surr", surrogate_text)
    assert offloader._is_already_offloaded(result, tool_use_id="tu_surr") is True

    artifact_dir, manifest_path = offloader.storage.plan_artifact_location(
        result=result,
        identity={"task_id": "task_surr"},
        tool_name="shell",
        tool_use_id="tu_surr",
    )
    assert manifest_path == artifact_dir / "manifest.json"

    # Full _after_tool_call offload of an oversized text block containing a lone surrogate
    # succeeds cleanly, writes valid UTF-8 on disk, and is not re-offloaded on a second pass.
    oversized_surrogate = ("row data \ud800 payload " * 2000)
    event = _tool_event("shell", oversized_surrogate, tool_use_id="tu_surr_oversized")
    offloader._after_tool_call(event)
    replaced = event.result["content"][0]["text"]
    payload = json.loads(replaced)
    assert payload["offloaded_tool_result"] is True
    saved_manifest = json.loads(Path(payload["artifact_manifest_path"]).read_text(encoding="utf-8"))
    saved_block_text = Path(saved_manifest["blocks"][0]["path"]).read_text(encoding="utf-8")
    assert "row data ? payload" in saved_block_text

    # Re-running _after_tool_call on the produced replacement does not re-offload.
    offloader._after_tool_call(event)
    assert event.result["content"][0]["text"] == replaced


def test_offloader_includes_json_outline_for_hygiene_and_per_call_limit_but_not_artifact_only(tmp_path):
    """Both offload paths show JSON field names and sizes so agents can read target fields directly."""
    from custom_agents.tool_result_hygiene import build_hygiene_replacement_payload
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    markdown = "# Article\n" + ("Paragraph line.\n" * 120)
    crawl_json = json.dumps(
        {
            "success": True,
            "results": [
                {
                    "url": "https://example.com/post/1",
                    "html": "<html><body>" + ("<div>post body content</div>" * 6000) + "</body></html>",
                    "cleaned_html": "<div>" + ("<span>clean text</span>" * 1000) + "</div>",
                    "screenshot": None,
                    "pdf": None,
                    "markdown": {
                        "raw_markdown": markdown,
                        "fit_markdown": "",
                    },
                }
            ],
        }
    )

    # 1. Ingestion hygiene (html_document or json_large) includes json_outline with raw_markdown size.
    hygiene_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=_ApproxTokenModel(),
        artifact_root=_artifact_root(tmp_path),
    )
    bind_task("task_json_outline")
    hygiene_event = _tool_event("crawl4ai_crawl", crawl_json, tool_use_id="tu_crawl_hyg")
    hygiene_offloader._after_tool_call(hygiene_event)
    hygiene_payload = json.loads(hygiene_event.result["content"][0]["text"])
    assert hygiene_payload["filtered_tool_result"] is True
    assert hygiene_payload["json_outline"]["results[0].markdown.raw_markdown"] == f"string ({len(markdown)} chars)"
    assert hygiene_payload["json_outline"]["results[0].html"].startswith("string (")

    # 2. Per-call limit (hygiene disabled) also includes json_outline.
    limit_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=100,
        inner_loop_context={"enabled": False},
        model=_CountingModel(value=5000),
        artifact_root=_artifact_root(tmp_path),
    )
    limit_event = _event(
        {"toolUseId": "tu_crawl_lim", "status": "success", "content": [{"text": crawl_json}]},
        {"request_state": {}},
    )
    limit_offloader._after_tool_call(limit_event)
    limit_payload = json.loads(limit_event.result["content"][0]["text"])
    assert limit_payload["offloaded_tool_result"] is True
    assert limit_payload["json_outline"]["results[0].markdown.raw_markdown"] == f"string ({len(markdown)} chars)"

    # 3. artifact_only=True stays minimal and omits json_outline.
    artifact_only_payload = build_hygiene_replacement_payload(
        filter_name="artifact_only_context_reduction",
        reason="overflow",
        text=crawl_json,
        artifact_path="/tmp/manifest.json",
        estimate_tokens=lambda s: max(1, len(s) // 4),
        artifact_only=True,
    )
    assert "json_outline" not in artifact_only_payload


def test_ingestion_hygiene_fits_preview_budget_under_deep_artifact_paths_without_offloading_tiny_blobs(
    tmp_path,
):
    """Deep artifact roots (e.g. macOS TMPDIR or production instance roots) trim preview to keep
    valid ~1K-token noise offloads inside max_hygiene_payload_ratio while still skipping tiny blobs.
    """
    from custom_agents.token_estimation import count_text_tokens
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader

    deep_root = (
        tmp_path
        / "private"
        / "var"
        / "folders"
        / "ab"
        / "cdefghijklmnopqrstuvwxyz0123456789abcdefghij"
        / "T"
        / "universal-agents"
        / "instances"
        / "production-team-alpha"
        / "state"
        / "tool_results"
    )
    model = _ApproxTokenModel()
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=model,
        artifact_root=deep_root,
    )
    bind_task("task_deep_artifact_root_hygiene")

    html = _category_sample("html_document")
    html_event = _tool_event("web_fetch", html, tool_use_id="call_html_deep")
    offloader._after_tool_call(html_event)

    replaced_text = html_event.result["content"][0]["text"]
    payload = json.loads(replaced_text)
    assert payload["offloaded_tool_result"] is True
    assert payload["filtered_tool_result"] is True
    assert payload["filter"] == "html_document"
    assert payload["head"]
    assert payload["artifact_manifest_path"].startswith(str(deep_root))
    orig_tokens = count_text_tokens(model, html)
    assert count_text_tokens(model, replaced_text) <= int(
        orig_tokens * offloader.config.max_hygiene_payload_ratio
    )
    manifest = json.loads(open(payload["artifact_manifest_path"], encoding="utf-8").read())
    assert open(manifest["blocks"][0]["path"], encoding="utf-8").read() == html

    # Even under a very short root, ~260-300 token noise blobs must still skip offloading
    # rather than stripping the preview down to an empty stub.
    short_offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=model,
        artifact_root=tmp_path / "a",
    )
    small_js = "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 39) + "];"
    small_js_event = _tool_event("web_fetch", small_js, tool_use_id="js_tiny")
    short_offloader._after_tool_call(small_js_event)
    assert small_js_event.result["content"][0]["text"] == small_js

    small_css = (
        "<style>"
        + (
            "@media (max-width:600px){.box{display:flex;color:#111;margin:4px;padding:4px;font-size:12px;}}"
            * 13
        )
        + "</style>"
    )
    small_css_event = _tool_event("web_fetch", small_css, tool_use_id="css_tiny")
    short_offloader._after_tool_call(small_css_event)
    assert small_css_event.result["content"][0]["text"] == small_css

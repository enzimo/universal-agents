from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


from custom_tools.python_env_tool import inspect_python_source, python_env
from tests.tool_stop_support import tool_context
from tests.task_work_support import set_agent_ref
from ua_kernel.instance_layout import InstanceLayout


def _payload(result: dict) -> dict:
    return json.loads(result["content"][1]["text"])


def _python_wrapper(workspace: Path) -> Path:
    wrapper = workspace / "bin" / "python"
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable!r} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    return wrapper


@pytest.fixture(autouse=True)
def _no_agent_reference(commands_without_agent):
    set_agent_ref(None)
    yield
    set_agent_ref(None)


def _instance_layout(tmp_path: Path, monkeypatch) -> InstanceLayout:
    """An instance whose ``workspaces/`` area is the agent's working area.

    With no agent reference the task works for no person, so its default
    folder, and the home of its Python environments, is ``workspaces/agents``.
    """

    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))
    return layout


def _configure_workspace(tmp_path: Path, monkeypatch) -> Path:
    workspace = _instance_layout(tmp_path, monkeypatch).agents_dir
    python_wrapper = _python_wrapper(workspace)
    monkeypatch.setenv("PYTHON_ENV_PYTHON", str(python_wrapper))
    monkeypatch.setenv("SECURITY_LAYER_MODE", "broker")
    return workspace


def test_python_env_inspection_reports_syntax_errors_and_risky_calls() -> None:
    syntax = inspect_python_source("def broken(:\n")
    assert syntax["status"] == "error"
    assert "SyntaxError" in syntax["errors"][0]

    risky = inspect_python_source("import subprocess\nsubprocess.run(['echo', 'ok'])\n")
    assert risky["status"] == "ok"
    assert any("subprocess" in warning for warning in risky["warnings"])


def test_python_env_rejects_protected_runtime_control_references(
    tmp_path: Path, monkeypatch
) -> None:
    _configure_workspace(tmp_path, monkeypatch)
    layout = InstanceLayout.at(tmp_path / "instance")
    assert python_env._tool_func(tool_context=tool_context(), action="create", env_name="demo")["status"] == "success"
    # Inspection refuses literal references to the instance's private areas
    # (here the startup roster in control/); the code sandbox is the boundary
    # for paths built at run time.
    source = (
        "from pathlib import Path\n"
        f"Path({str(layout.team_composition_path)!r}).write_text('changed', encoding='utf-8')\n"
    )
    write_result = python_env._tool_func(
        tool_context=tool_context(),
        action="write_file",
        env_name="demo",
        path="src/main.py",
        code=source,
    )
    run_result = python_env._tool_func(
        tool_context=tool_context(),
        action="run",
        env_name="demo",
        path="src/main.py",
    )

    assert write_result["status"] == "error"
    assert _payload(write_result)["inspection"]["status"] == "error"
    assert run_result["status"] == "error"
    assert "inspection failed" in _payload(run_result)["command_result"]["error"]
    assert not layout.team_composition_path.exists()


def test_python_env_large_error_emits_valid_json_with_intact_fields_and_traceback_tail(
    tmp_path: Path, monkeypatch
) -> None:
    import custom_tools.python_env_tool as python_env_module

    _configure_workspace(tmp_path, monkeypatch)
    assert (
        python_env._tool_func(tool_context=tool_context(), action="create", env_name="huge_err")["status"]
        == "success"
    )
    assert (
        python_env._tool_func(
            tool_context=tool_context(),
            action="write_file",
            env_name="huge_err",
            path="src/main.py",
            code="print('ok')\n",
        )["status"]
        == "success"
    )

    head_marker = "START_OF_STDERR_LINE_1\n"
    tail_traceback = (
        "Traceback (most recent call last):\n"
        '  File "src/main.py", line 42, in <module>\n'
        "ValueError: final_root_cause_sentinel\n"
    )
    middle = ("W" * 99 + "\n") * 300  # 30,000 chars of noise between head and tail
    raw_error = head_marker + middle + tail_traceback
    assert len(raw_error) > 30_000

    monkeypatch.setattr(
        python_env_module,
        "execute_non_interactive_command",
        lambda *_args, **_kwargs: {
            "command": ".venv/bin/python src/main.py",
            "executed_command": ".venv/bin/python src/main.py",
            "exit_code": 1,
            "status": "error",
            "warning": "sample warning",
            "output": "stdout_ok_line\n",
            "error": raw_error,
            "sandbox": "bwrap",
            "sandbox_note": "sandboxed",
        },
    )

    result = python_env._tool_func(
        tool_context=tool_context(),
        action="run",
        env_name="huge_err",
        path="src/main.py",
    )

    assert result["status"] == "error"
    raw_json_block = result["content"][1]["text"]
    parsed = json.loads(raw_json_block)  # Must always be valid JSON, never sliced mid-string!
    cmd_res = parsed["command_result"]
    assert cmd_res["exit_code"] == 1
    assert cmd_res["status"] == "error"
    assert cmd_res["command"] == ".venv/bin/python src/main.py"
    assert cmd_res["executed_command"] == ".venv/bin/python src/main.py"
    assert cmd_res["output"] == "stdout_ok_line\n"
    assert cmd_res["warning"] == "sample warning"
    assert cmd_res["sandbox"] == "bwrap"
    assert cmd_res["sandbox_note"] == "sandboxed"
    assert cmd_res["error_truncated"] is True
    assert cmd_res["error_original_chars"] == len(raw_error)
    assert cmd_res["error_original_bytes"] == len(raw_error.encode("utf-8"))
    assert head_marker in cmd_res["error"]
    assert "ValueError: final_root_cause_sentinel" in cmd_res["error"]
    assert f"total {len(raw_error)} chars" in cmd_res["error"]
    assert f"({len(raw_error.encode('utf-8'))} bytes)" in cmd_res["error"]
    assert len(cmd_res["error"]) <= python_env_module.MAX_TEXT_RESULT_CHARS


def test_python_env_oversized_valid_json_offloads_cleanly_with_json_outline(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from strands.hooks import AfterToolCallEvent

    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader
    from custom_tools.python_env_tool import _command_result_payload, _tool_result
    from tests.task_work_support import bind_task

    big_stdout = "OUT_HEAD\n" + "".join(f"stdout step {i}: processed item ok\n" for i in range(900)) + "OUT_TAIL_MARKER\n"
    big_stderr = "ERR_HEAD\n" + "".join(f"stderr warn {i}: retrying detail\n" for i in range(900)) + "Traceback: ERR_TAIL_MARKER\n"
    payload = {
        "inspection": None,
        "command_result": _command_result_payload(
            {
                "command": "python run.py",
                "executed_command": "python run.py",
                "exit_code": 2,
                "status": "error",
                "output": big_stdout,
                "error": big_stderr,
            }
        ),
    }
    raw_result = _tool_result("error", "Python env `demo` action `run` completed with status error.", payload=payload)
    # Serialized block is > 40k chars (both output and error bounded to 20k each) and must remain valid JSON.
    parsed_before = json.loads(raw_result["content"][1]["text"])
    assert parsed_before["command_result"]["exit_code"] == 2
    assert "OUT_TAIL_MARKER" in parsed_before["command_result"]["output"]
    assert "ERR_TAIL_MARKER" in parsed_before["command_result"]["error"]

    class _ApproxTokenModel:
        async def count_tokens(
            self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None
        ) -> int:
            del tool_specs, system_prompt, system_prompt_content
            return max(1, len(json.dumps(messages, default=str)) // 4)

    model = _ApproxTokenModel()
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=model,
        artifact_root=InstanceLayout.at(tmp_path).tool_results_dir,
    )
    event = AfterToolCallEvent(
        agent=SimpleNamespace(model=model, team_id="team-1", id="agent-1", named_agent_type="CodeWritingAgent"),
        selected_tool=SimpleNamespace(tool_name="python_env"),
        tool_use={"name": "python_env", "toolUseId": "tu_py_big", "input": {"action": "run"}},
        invocation_state={"request_state": {}},
        result=raw_result,
    )
    bind_task("task_py_offload")
    offloader._after_tool_call(event)

    # Offloader receives valid JSON, builds json_outline, and persists the full valid JSON artifact.
    replaced = json.loads(event.result["content"][-1]["text"])
    assert replaced["offloaded_tool_result"] is True
    assert "json_outline" in replaced
    manifest = json.loads(Path(replaced["artifact_manifest_path"]).read_text(encoding="utf-8"))
    saved_json_blocks = [
        Path(block["path"]).read_text(encoding="utf-8")
        for block in manifest["blocks"]
        if Path(block["path"]).read_text(encoding="utf-8").lstrip().startswith("{")
    ]
    assert saved_json_blocks
    saved_json = json.loads(saved_json_blocks[-1])
    assert saved_json["command_result"]["exit_code"] == 2
    assert "ERR_TAIL_MARKER" in saved_json["command_result"]["error"]

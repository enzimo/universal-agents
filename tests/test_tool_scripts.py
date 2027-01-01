"""Tool scripts (custom_agents.tool_script_runtime, custom_tools.tool_scripts).

- Which calls a script may make, checked before anything runs.
- The real Landlock sandbox: a script reads no instance or person files,
  opens no network connection, stops at its time limit, and hands back what
  it printed.
- A real TeamArchitect built from its definition, with a scripted model: one
  run_tool_script call chains two read-level tools that wait in the index,
  a write-level call is refused inside the script, the access hook still sees
  every call, nothing is loaded into the model's tool list, and the model's
  next request carries only the script's result.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import platform
import socket
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

# Fills the trusted tool table (custom_tools.tool_lookup) that check_call and run_script look functions
# up in, so this file passes when run on its own and not only after another file imported the registry.
import custom_tools.registry  # noqa: F401
from access_catalog.catalog import load_catalog
from custom_agents import access_runtime
from custom_agents.tool_script_runtime import ScriptLimits, ScriptRefused, check_call, run_script, sandbox_refusal
from custom_tools import code_sandbox_exec
from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX, TOOL_PRESENTATION_INDEX_AND_SCRIPTS
from tests.task_work_support import set_agent_ref

CATALOG = load_catalog(None)
X86_64 = platform.machine().lower() in {"x86_64", "amd64"}
needs_sandbox = pytest.mark.skipif(sandbox_refusal() is not None, reason="needs Landlock with network control (ABI 4)")


def scripts_agent(**tool_filter):
    from custom_agents.agent_runtime_state import (
        AgentPendingWorkState,
        AgentStrandsRuntimeState,
        AgentTurnExecutionState,
    )

    return SimpleNamespace(
        id="agent-1",
        named_agent_type="",
        default_tools=(),
        tool_filter={"tool_presentation": TOOL_PRESENTATION_INDEX_AND_SCRIPTS, **tool_filter},
        pending_work=AgentPendingWorkState(),
        turn_execution=AgentTurnExecutionState(),
        strands_runtime=AgentStrandsRuntimeState(),
    )


# -- which calls a script may make ------------------------------------------------------------


HELD = {"knowledge_search", "knowledge_write", "memory", "get_self_status", "secure_cli", "find_tools"}


@pytest.mark.parametrize(
    ("name", "inputs", "expected"),
    [
        ("knowledge_search", {"query": "x"}, None),
        ("memory", {"action": "list", "bank": "coremem"}, None),
        ("memory", {"action": "store", "bank": "coremem"}, "runs only with action set to one of"),
        ("knowledge_write", {"title": "x"}, "changes things"),
        ("secure_cli", {}, "changes things or cannot run from a script"),
        ("find_tools", {"query": "x"}, "cannot run from a script"),
        ("calculator", {"expression": "1+1"}, "You do not hold calculator"),
        ("knowledge_serch", {}, "closest names are: knowledge_search"),
        ("knowledge_search", ["x"], "inputs must be given by name"),
        ("", {}, "needs a function name"),
    ],
)
def test_a_script_may_call_only_held_read_level_operations(name, inputs, expected) -> None:
    refusal = check_call(scripts_agent(), CATALOG, name, inputs, HELD)
    if expected is None:
        assert refusal is None
    else:
        assert expected in refusal


def test_the_operators_block_list_applies_to_scripts_too() -> None:
    agent = scripts_agent(tool_blocklist=["knowledge_search"])
    assert "do not offer knowledge_search" in check_call(agent, CATALOG, "knowledge_search", {"query": "x"}, HELD)


def test_scripts_are_refused_when_the_setting_is_not_on() -> None:
    agent = SimpleNamespace(id="a", tool_filter={"tool_presentation": TOOL_PRESENTATION_INDEX})
    with pytest.raises(ScriptRefused, match="not on for this team"):
        asyncio.run(run_script(agent, None, {}, "return 1"))


def test_scripts_are_refused_without_a_sandbox_that_closes_the_network(monkeypatch) -> None:
    from custom_tools import code_sandbox

    monkeypatch.setattr(
        code_sandbox, "code_sandbox_status", lambda env=None: SimpleNamespace(mode="off", available=False, landlock_abi=0)
    )
    with pytest.raises(ScriptRefused, match="operator turned it off"):
        asyncio.run(run_script(scripts_agent(), None, {}, "return 1"))


def test_strands_executor_stream_keeps_the_signature_scripts_rely_on() -> None:
    from strands.tools.executors._executor import ToolExecutor

    parameters = list(inspect.signature(ToolExecutor._stream).parameters)
    assert parameters[:4] == ["agent", "tool_use", "tool_results", "invocation_state"]


# -- the real sandbox ---------------------------------------------------------------------------


def sandboxed(code: str, monkeypatch, **limits) -> dict:
    """Run a script with no tool calls in the real sandbox; the payload the model would read."""

    from custom_agents import tool_script_runtime  # noqa: F401 - patched names below live there

    monkeypatch.setattr("custom_agents.access_runtime.runtime_access", lambda agent: SimpleNamespace(catalog=CATALOG))
    monkeypatch.setattr("custom_agents.tool_index.held_functions", lambda agent, parts: set())
    return asyncio.run(run_script(scripts_agent(), None, {}, code, limits=ScriptLimits(**limits))).payload()


@needs_sandbox
def test_a_script_returns_its_value_and_what_it_printed(monkeypatch) -> None:
    payload = sandboxed('print("looking")\ntext = """a\n\n  b"""\nreturn {"n": 2 + 2, "text": text}', monkeypatch)
    assert payload["status"] == "success" and payload["result"] == {"n": 4, "text": "a\n\n  b"}
    assert payload["printed"] == "looking" and payload["calls"] == []


@needs_sandbox
def test_a_script_that_closes_stdout_still_returns_its_result_or_its_error(monkeypatch) -> None:
    ok_payload = sandboxed("import sys\nsys.stdout.close()\nreturn 42", monkeypatch)
    assert ok_payload["status"] == "success" and ok_payload["result"] == 42

    err_payload = sandboxed('import sys\nsys.stdout.close()\nraise ValueError("after close")', monkeypatch)
    assert err_payload["status"] == "error" and "after close" in err_payload["error"]


@needs_sandbox
def test_a_script_reads_no_instance_or_person_files(tmp_path: Path, monkeypatch) -> None:
    secret = tmp_path / "workspaces" / "users" / "alice" / "notes.txt"
    secret.parent.mkdir(parents=True)
    secret.write_text("private", encoding="utf-8")
    code = f"""
try:
    open({str(secret)!r}).read()
    return "read it"
except PermissionError:
    return "denied"
"""
    assert sandboxed(code, monkeypatch)["result"] == "denied"


def test_tool_script_sandbox_settings_exclude_extra_paths(monkeypatch) -> None:
    from custom_agents.tool_script_runtime import _sandbox_settings
    from custom_tools.code_sandbox import (
        ENV_CODE_SANDBOX_EXTRA_READ_PATHS,
        ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS,
        ENV_CODE_SANDBOX_MODE,
    )

    monkeypatch.setenv(ENV_CODE_SANDBOX_MODE, "required")
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", "/srv/team")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", "/srv/creds")
    monkeypatch.setenv(ENV_CODE_SANDBOX_EXTRA_READ_PATHS, '["/srv/extra-read"]')
    monkeypatch.setenv(ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS, '["/srv/extra-write"]')

    settings = _sandbox_settings()
    assert settings == {
        ENV_CODE_SANDBOX_MODE: "required",
        "TEAM_INSTANCE_ROOT": "/srv/team",
        "SECURE_TOOL_BROKER_CREDENTIALS_DIR": "/srv/creds",
    }
    assert ENV_CODE_SANDBOX_EXTRA_READ_PATHS not in settings
    assert ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS not in settings


@needs_sandbox
def test_a_script_cannot_read_or_write_configured_extra_sandbox_paths(tmp_path: Path, monkeypatch) -> None:
    from custom_tools.code_sandbox import (
        ENV_CODE_SANDBOX_EXTRA_READ_PATHS,
        ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS,
    )

    extra_read = tmp_path / "extra_read"
    extra_read.mkdir()
    read_file = extra_read / "secret.txt"
    read_file.write_text("operator-extra-read", encoding="utf-8")

    extra_write = tmp_path / "extra_write"
    extra_write.mkdir()
    existing_write_file = extra_write / "existing.txt"
    existing_write_file.write_text("operator-extra-write", encoding="utf-8")
    target_write_file = extra_write / "written.txt"

    monkeypatch.setenv(ENV_CODE_SANDBOX_EXTRA_READ_PATHS, json.dumps([str(extra_read)]))
    monkeypatch.setenv(ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS, json.dumps([str(extra_write)]))

    code = f"""
outcomes = {{}}
for label, path, mode in (
    ("read_extra_read", {str(read_file)!r}, "r"),
    ("read_extra_write", {str(existing_write_file)!r}, "r"),
    ("write_extra_write", {str(target_write_file)!r}, "w"),
):
    try:
        with open(path, mode) as handle:
            if mode == "w":
                handle.write("pwned")
            else:
                handle.read()
        outcomes[label] = "allowed"
    except PermissionError:
        outcomes[label] = "denied"
return outcomes
"""
    payload = sandboxed(code, monkeypatch)
    assert payload["status"] == "success", payload
    assert payload["result"] == {
        "read_extra_read": "denied",
        "read_extra_write": "denied",
        "write_extra_write": "denied",
    }
    assert not target_write_file.exists()


@needs_sandbox
def test_a_script_opens_no_network_connection(monkeypatch) -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    code = f"""
import socket
try:
    socket.create_connection(("127.0.0.1", {port}), timeout=2)
    return "connected"
except OSError as exc:
    return ("refused", exc.errno)
"""
    try:
        result = sandboxed(code, monkeypatch)["result"]
        assert result[0] == "refused"
    finally:
        listener.close()


@needs_sandbox
def test_a_script_cannot_send_udp_or_open_sockets_via_ctypes(monkeypatch) -> None:
    """F2: seccomp socket filter blocks UDP, IPv6, and raw ctypes socket() calls in tool scripts."""

    x32_socket = code_sandbox_exec.X32_SYSCALL_BIT | 41
    udp_listener = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_listener.bind(("127.0.0.1", 0))
    udp_listener.settimeout(0.2)
    port = udp_listener.getsockname()[1]
    code = f"""
import ctypes, errno, socket

outcomes = {{}}
for label, family, kind in (
    ("udp4", socket.AF_INET, socket.SOCK_DGRAM),
    ("tcp4", socket.AF_INET, socket.SOCK_STREAM),
    ("udp6", socket.AF_INET6, socket.SOCK_DGRAM),
    ("unix", socket.AF_UNIX, socket.SOCK_STREAM),
):
    try:
        s = socket.socket(family, kind)
        if label == "udp4":
            s.sendto(b"leaked", ("127.0.0.1", {port}))
        s.close()
        outcomes[label] = "allowed"
    except OSError as exc:
        outcomes[label] = exc.errno

libc = ctypes.CDLL(None, use_errno=True)
fd = libc.socket(socket.AF_INET, socket.SOCK_DGRAM, 0)
outcomes["ctypes_udp"] = ("allowed", fd) if fd >= 0 else ("denied", ctypes.get_errno())
if {X86_64!r}:
    fd = libc.syscall(ctypes.c_long({x32_socket}), socket.AF_INET, socket.SOCK_DGRAM, 0)
    outcomes["x32_udp"] = ("allowed", fd) if fd >= 0 else ("denied", ctypes.get_errno())
return outcomes
"""
    try:
        payload = sandboxed(code, monkeypatch)
        assert payload["status"] == "success", payload
        outcomes = payload["result"]
        import errno as _errno

        for label in ("udp4", "tcp4", "udp6", "unix"):
            assert outcomes[label] == _errno.EPERM, (label, outcomes)
        assert outcomes["ctypes_udp"] == ["denied", _errno.EPERM]
        if X86_64:
            # The filter answers before the kernel looks at the call, so EPERM even where x32 is turned off.
            assert outcomes["x32_udp"] == ["denied", _errno.EPERM]
        with pytest.raises(socket.timeout):
            udp_listener.recvfrom(64)
    finally:
        udp_listener.close()


def run_bpf(program: bytes, arch: int, nr: int) -> int:
    """Run the seccomp program on one call (only the loads, jumps and returns it uses)."""

    data = {code_sandbox_exec._SECCOMP_DATA_ARCH_OFFSET: arch, code_sandbox_exec._SECCOMP_DATA_NR_OFFSET: nr}
    ops = {code_sandbox_exec._BPF_JEQ: int.__eq__, code_sandbox_exec._BPF_JGE: int.__ge__}
    pc, acc = 0, 0
    while True:
        code, jt, jf, k = struct.unpack_from("<HBBI", program, pc * 8)
        pc += 1
        if code & 0x07 == code_sandbox_exec._BPF_RET:
            return k
        if code & 0x07 == code_sandbox_exec._BPF_LD:
            acc = data[k]
            continue
        pc += jt if ops[code & 0xF0](acc, k) else jf


@pytest.mark.parametrize(
    ("machine", "x32"),
    [("x86_64", True), ("aarch64", False)],
)
def test_the_socket_filter_denies_socket_calls_other_abis_and_x32_calls(monkeypatch, machine, x32) -> None:
    """C18: x32 calls carry AUDIT_ARCH_X86_64 with bit 0x40000000 set in the number, so they need their own deny."""

    monkeypatch.setattr(code_sandbox_exec.platform, "machine", lambda: machine)
    audit_arch, denied, _ = code_sandbox_exec._SOCKET_BLOCK_ARCH[machine]
    program = code_sandbox_exec._socket_block_bpf()
    deny = code_sandbox_exec._SECCOMP_RET_ERRNO | 1  # EPERM
    allow = code_sandbox_exec._SECCOMP_RET_ALLOW
    bit = code_sandbox_exec.X32_SYSCALL_BIT
    for nr in denied:
        assert run_bpf(program, audit_arch, nr) == deny
    assert run_bpf(program, audit_arch, 0) == allow
    assert run_bpf(program, audit_arch, denied[0] + 1000) == allow
    assert run_bpf(program, 0x40000003, 41) == deny  # i386 socketcall-era ABI
    assert run_bpf(program, audit_arch, bit | denied[0]) == (deny if x32 else allow)
    assert run_bpf(program, audit_arch, bit | 0) == (deny if x32 else allow)


@pytest.mark.parametrize(
    ("patch_target", "patch_value", "match"),
    [
        (
            "code_sandbox_status",
            lambda env=None: SimpleNamespace(mode="off", available=False, landlock_abi=0),
            "operator turned it off",
        ),
        (
            "code_sandbox_status",
            lambda env=None: SimpleNamespace(mode="required", available=True, landlock_abi=3),
            "Landlock ABI 4",
        ),
        ("_probe_socket_block", lambda: "unavailable", "seccomp socket filter"),
    ],
)
def test_scripts_are_treated_as_off_with_one_warning_when_host_cannot_isolate_them(
    monkeypatch, caplog, patch_target: str, patch_value, match: str
) -> None:
    """F2 + F6: when sandbox_refusal() gives a reason, scripts_enabled is False, run_tool_script is withheld, and one warning is logged."""

    import logging

    from custom_agents import tool_presentation
    from custom_agents.tool_index import index_text
    from custom_tools import code_sandbox
    from custom_tools.tool_lookup import trusted_tools

    monkeypatch.setattr(code_sandbox, patch_target, patch_value)
    monkeypatch.setattr(tool_presentation, "_LOGGED_SCRIPT_UNAVAILABLE_REASONS", set())
    agent = scripts_agent()

    with caplog.at_level(logging.WARNING, logger="custom_agents.tool_presentation"):
        assert tool_presentation.scripts_enabled(agent) is False
        assert tool_presentation.scripts_enabled(agent) is False
        assert "run_tool_script" in tool_presentation.withheld_functions(agent, CATALOG)
        rendered = index_text(CATALOG, {"knowledge_search"}, trusted_tools(), scripts=tool_presentation.scripts_enabled(agent))
        assert "[script" not in rendered and "run_tool_script" not in rendered

    warnings = [r for r in caplog.records if "event=tool_scripts_unavailable" in r.getMessage()]
    assert len(warnings) == 1 and match in warnings[0].getMessage()
    with pytest.raises(ScriptRefused, match=match):
        asyncio.run(run_script(agent, None, {}, "return 1"))


def test_a_pausing_inner_script_call_preserves_sibling_turn_interrupts(monkeypatch) -> None:
    """F12: a ToolInterruptEvent from an inner script call removes only its own interrupt id."""

    from strands.interrupt import Interrupt, _InterruptState
    from strands.tools.executors._executor import ToolExecutor
    from strands.types._events import ToolInterruptEvent

    from custom_agents.tool_script_runtime import execute_call

    sibling = Interrupt(id="sibling-interrupt", name="approval", reason="sibling approval")
    inner_interrupt = Interrupt(id="inner-interrupt", name="approval", reason="inner approval")
    interrupt_state = _InterruptState(interrupts={"sibling-interrupt": sibling}, activated=True)
    strands_agent = SimpleNamespace(_interrupt_state=interrupt_state)

    async def fake_stream(agent, tool_use, tool_results, invocation_state):
        del tool_results, invocation_state
        agent._interrupt_state.interrupts[inner_interrupt.id] = inner_interrupt
        agent._interrupt_state.activate()
        yield ToolInterruptEvent(tool_use, [inner_interrupt])

    monkeypatch.setattr(ToolExecutor, "_stream", staticmethod(fake_stream))

    ok, message, notes = asyncio.run(
        execute_call(strands_agent, {}, "wait", {}, parent_tool_use_id="outer-1", call_index=1)
    )

    assert ok is False and "cannot happen inside a script" in message and notes == []
    assert list(interrupt_state.interrupts) == ["sibling-interrupt"]
    assert interrupt_state.activated is True


@needs_sandbox
def test_a_script_stops_at_its_time_limit(monkeypatch) -> None:
    payload = sandboxed("while True:\n    pass", monkeypatch, wall_seconds=1.0)
    assert payload["status"] == "error" and "longer than 1 seconds" in payload["stopped"]


@needs_sandbox
def test_a_script_error_names_the_script_line(monkeypatch) -> None:
    payload = sandboxed("x = 1\ny = 2\nraise ValueError('bad input')", monkeypatch)
    assert payload["status"] == "error" and "script line 3" in payload["error"] and "bad input" in payload["error"]


# -- a real team lead -------------------------------------------------------------------------------


SCRIPT = """
status = tools.get_self_status()
config = tools.get_runtime_configuration_context(include_config_file_snapshot=False)
total = tools.calculator(expression="17*3")
try:
    tools.knowledge_write(title="x", content="y")
    wrote = "wrote"
except ToolError as exc:
    wrote = str(exc)
print("checked")
return {"status_kind": type(status).__name__, "config_kind": type(config).__name__, "total": total, "write": wrote}
"""


@needs_sandbox
def test_a_real_team_lead_chains_index_tools_in_one_script_without_loading_them(tmp_path, monkeypatch, caplog) -> None:
    import logging

    from strands.hooks import BeforeToolCallEvent
    from strands.models import Model

    from custom_agents.strands_team import AGENT_TYPE_MAP, create_strands_agent
    from custom_agents.tool_loading import loaded_tools

    seen: list[list[str]] = []
    results: list[dict] = []
    decided: list[str] = []
    op_ids: list[tuple[str, str | None]] = []

    class Scripted(Model):
        config: dict = {}

        def update_config(self, **_kw) -> None: ...

        def get_config(self) -> dict:
            return {}

        async def structured_output(self, *_a, **_k):
            raise NotImplementedError

        async def stream(self, messages, tool_specs=None, system_prompt=None, **_kw):
            seen.append(sorted(spec["name"] for spec in tool_specs or []))
            if len(seen) == 1:
                yield {"messageStart": {"role": "assistant"}}
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": "run_tool_script"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"code": SCRIPT})}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            last = messages[-1]["content"][0].get("toolResult", {})
            results.append(json.loads(last["content"][0]["text"]))
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": "OK"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    original = access_runtime.AccessDecisionHook.before_tool_call

    async def watched(self, event: BeforeToolCallEvent) -> None:
        name = str(event.tool_use.get("name"))
        decided.append(name)
        op_ids.append((name, access_runtime.call_operation_id(self.agent, event)))
        await original(self, event)

    monkeypatch.setattr(access_runtime.AccessDecisionHook, "before_tool_call", watched)
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(tmp_path / "instance"))
    config = dict(AGENT_TYPE_MAP["TeamArchitect"])
    config.update({
        "team_id": "team_real", "is_team_lead": True, "named_agent_type": "TeamArchitect",
        "authorization_config": {"enabled": False},
        "task_history_db_path": str(tmp_path / "t.db"), "storage_sqlite_path": str(tmp_path / "t.db"),
        "instance_root": str(tmp_path / "instance"),
        "tool_presentation": TOOL_PRESENTATION_INDEX_AND_SCRIPTS,
    })
    with patch("custom_agents.strands_agent.UniversalAgent.configure_model", return_value=Scripted()):
        agent = create_strands_agent(config)
    set_agent_ref(agent)
    inner = agent.strands_runtime.strands_agent

    with caplog.at_level(logging.WARNING, logger="custom_agents.access_runtime"):
        inner("How am I doing, and what is 17 times 3?")

    first, second = seen
    [payload] = results
    assert "run_tool_script" in first and "describe_tools" in first
    assert "get_self_status" not in first and "calculator" not in first, "both wait in the index"
    prompt_lines = inner.system_prompt.splitlines()
    assert any(line.startswith("- get_self_status(") and ") [script]:" in line for line in prompt_lines)
    assert any(line.startswith("- calculator(expression,") and ") [script]:" in line for line in prompt_lines)
    assert payload["status"] == "success", payload
    assert payload["result"]["total"] and payload["result"]["status_kind"] in {"dict", "str", "list"}
    assert "changes things" in payload["result"]["write"]
    assert payload["printed"] == "checked"
    assert [call["tool"] for call in payload["calls"]] == [
        "get_self_status", "get_runtime_configuration_context", "calculator", "knowledge_write"
    ]
    assert all(call["ok"] for call in payload["calls"][:3]), payload["calls"]
    assert payload["calls"][3]["refused"] is True
    assert {"run_tool_script", "get_self_status", "calculator"} <= set(decided), "the access hook saw every call"
    assert "knowledge_write" not in decided, "refused before it reached any hook"
    # F11: inner calls derive step-bound operation ids from the outer run_tool_script call, with zero warnings.
    assert "event=tool_call_without_model_step" not in caplog.text
    inner_op_ids = [op_id for name, op_id in op_ids if name != "run_tool_script"]
    assert len(inner_op_ids) == 3 and all(inner_op_ids) and len(set(inner_op_ids)) == 3
    assert "get_self_status" not in second and "calculator" not in second, "a script loads nothing"
    assert loaded_tools(agent).loaded() == frozenset()
    access_runtime._runtime_access.cache_clear()


def test_notes_hooks_add_to_a_result_reach_the_model_and_the_script_keeps_the_answer() -> None:
    from custom_agents.tool_script_runtime import _result_value

    value, notes = _result_value({"content": [{"text": '{"rows": [1, 2]}'}, {"text": "Tool call budget pressure is high."}]})

    assert value == {"rows": [1, 2]} and notes == ["Tool call budget pressure is high."]
    assert _result_value({"content": [{"text": "plain"}]}) == ("plain", [])


@pytest.mark.parametrize("name", ["delegate_task", "task_response"])
def test_a_turn_action_called_as_a_tool_keeps_the_guardrails_explanation(name) -> None:
    from custom_agents.runtime_guardrails import TURN_ACTION_TYPES
    from custom_agents.tool_loading import OnRequestToolHook

    assert name in TURN_ACTION_TYPES
    event = SimpleNamespace(tool_use={"name": name}, selected_tool=None, cancel_tool=False, agent=SimpleNamespace(tool_registry=None))
    OnRequestToolHook(SimpleNamespace(id="a"), None)._no_such_tool(event, name)
    assert event.cancel_tool is False


@pytest.mark.asyncio
async def test_tool_script_answer_preserves_clean_tainted_and_failed_thread_reader_verdicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """tool_script_runtime._answer records accurate taint verdicts for clean, tainted, and failed thread reads."""
    from custom_agents import tool_script_runtime as tsr

    monkeypatch.setattr(tsr, "check_call", lambda *_a, **_kw: None)

    for tool_name, clean_val, tainted_val in (
        (
            "search_past_threads",
            {
                "returned": 1,
                "external_content_tainted": False,
                "tainted_conversation_ids": [],
                "threads": [{"conversation_id": "conv_ok", "external_content_tainted": False}],
            },
            {
                "returned": 1,
                "external_content_tainted": True,
                "tainted_conversation_ids": ["conv_bad"],
                "threads": [{"conversation_id": "conv_bad", "external_content_tainted": True}],
            },
        ),
        (
            "get_conversation_turns",
            {
                "conversation_id": "conv_ok",
                "turns": [
                    {
                        "turn_index": 1,
                        "task_status": "completed",
                        "origin_class": "person",
                        "external_content_tainted": False,
                    }
                ],
            },
            {
                "conversation_id": "conv_bad",
                "turns": [
                    {
                        "turn_index": 1,
                        "task_status": "completed",
                        "origin_class": "external_tainted",
                        "external_content_tainted": True,
                    }
                ],
            },
        ),
    ):
        for outcome_ok, payload, expect_tainted in (
            (True, clean_val, False),
            (True, tainted_val, True),
            (False, "Permission denied", False),
        ):
            async def _fake_exec(*_a, _ok=outcome_ok, _val=payload, **_kw):
                return _ok, _val, []

            monkeypatch.setattr(tsr, "execute_call", _fake_exec)
            run = tsr.ScriptRun()
            session = SimpleNamespace(
                agent=SimpleNamespace(id="lead_1"),
                strands_agent=SimpleNamespace(),
                invocation_state={},
                catalog=SimpleNamespace(mcp_prefixes=()),
                held=frozenset(),
                limits=tsr.ScriptLimits(),
                run=run,
                parent_tool_use_id="tu_script",
                parent_tool_use={},
                next_call_index=0,
            )
            reply = await tsr._answer(session, {"tool": tool_name, "input": {"query": "x"}})
            assert reply["ok"] is outcome_ok
            assert len(run.calls) == 1
            assert run.calls[0]["tainted"] is expect_tainted
            if expect_tainted:
                assert run.calls[0].get("taint_sources")
            else:
                assert "taint_sources" not in run.calls[0]


@pytest.mark.asyncio
async def test_tool_script_serve_handles_oversized_line_and_broken_reply_pipe() -> None:
    """Oversized request lines and closed reply pipes set run.error cleanly instead of raising."""
    import os

    from custom_agents import tool_script_runtime as tsr

    # 1) Oversized line on the request pipe -> ValueError from StreamReader.readline() becomes run.error.
    req_r, req_w = os.pipe()
    rep_r, rep_w = os.pipe()
    limits = tsr.ScriptLimits(wall_seconds=5.0, max_result_chars=64)
    session = tsr._Session(
        agent=SimpleNamespace(id="a1"),
        strands_agent=SimpleNamespace(),
        invocation_state={},
        catalog=SimpleNamespace(mcp_prefixes=()),
        held=set(),
        run=tsr.ScriptRun(),
        limits=limits,
    )
    os.write(req_w, b"x" * (4 * limits.max_result_chars + 128) + b"\n")
    os.close(req_w)
    os.close(rep_r)
    await tsr._serve(session, req_r, rep_w, tool_stop=None)
    assert session.run.error and "pipe size limit" in session.run.error

    # 2) Child closes reply pipe before receiving tool reply -> BrokenPipeError becomes run.error.
    req_r2, req_w2 = os.pipe()
    rep_r2, rep_w2 = os.pipe()
    os.close(rep_r2)  # Closing read end guarantees EPIPE on write
    session2 = tsr._Session(
        agent=SimpleNamespace(id="a1"),
        strands_agent=SimpleNamespace(),
        invocation_state={},
        catalog=SimpleNamespace(mcp_prefixes=()),
        held=set(),
        run=tsr.ScriptRun(),
        limits=tsr.ScriptLimits(wall_seconds=5.0),
    )
    os.write(req_w2, (json.dumps({"kind": "call", "id": 1, "tool": "unknown_tool", "input": {}}) + "\n").encode("utf-8"))
    os.close(req_w2)
    await tsr._serve(session2, req_r2, rep_w2, tool_stop=None)
    assert session2.run.error and "closed its reply pipe" in session2.run.error


@pytest.mark.asyncio
async def test_tool_script_run_in_does_not_double_close_fds_when_serve_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When _serve raises after taking FD ownership, _run_in neither double-closes FDs nor leaks printed task."""
    import os

    from custom_agents import tool_script_runtime as tsr
    from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT, TOOL_CALL_SCOPE_PORT

    runner_src = tmp_path / "fake_runner.py"
    runner_src.write_text("# fake", encoding="utf-8")

    class _FakeProcess:
        pid = 999999
        returncode: int | None = None

        def __init__(self) -> None:
            self.stdout = asyncio.StreamReader()

        def kill(self) -> None:
            self.returncode = -9
            self.stdout.feed_eof()

        async def wait(self) -> int:
            self.returncode = -9
            self.stdout.feed_eof()
            return -9

    fake_proc = _FakeProcess()
    monkeypatch.setattr(
        TOOL_CALL_SCOPE_PORT.require(),
        "tool_script_runner_path",
        lambda: runner_src,
    )
    monkeypatch.setattr(
        SANDBOX_WORKSPACE_IO_PORT.require(),
        "prepare_sandboxed_command",
        lambda argv, **_kw: SimpleNamespace(argv=argv, env={}),
    )

    async def _fake_exec(*_a, **_kw):
        return fake_proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    monkeypatch.setattr(tsr, "_end_process", lambda proc: proc.kill())

    closed_fds: list[int] = []
    real_close = os.close

    def _tracking_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "close", _tracking_close)

    async def _failing_serve(_session, req_fd: int, rep_fd: int, _stop) -> None:
        os.close(req_fd)
        os.close(rep_fd)
        raise RuntimeError("serve boom")

    monkeypatch.setattr(tsr, "_serve", _failing_serve)

    session = tsr._Session(
        agent=SimpleNamespace(id="a1"),
        strands_agent=SimpleNamespace(),
        invocation_state={},
        catalog=SimpleNamespace(mcp_prefixes=()),
        held=set(),
        run=tsr.ScriptRun(),
        limits=tsr.ScriptLimits(wall_seconds=5.0),
    )
    scratch_dir = tmp_path / "scratch"
    scratch_dir.mkdir()
    with pytest.raises(RuntimeError, match="serve boom"):
        await tsr._run_in(scratch_dir, session, "return 1", tool_stop=None)

    # Every opened pipe FD (4 total) is closed exactly once.
    assert len(closed_fds) == len(set(closed_fds)) == 4

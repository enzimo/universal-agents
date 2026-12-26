"""Running a tool script: a short sandboxed Python script that calls the agent's read-level tools.

Why: with a tool index (``custom_agents.tool_index``) most tools wait outside
the model's tool list, and work like "list these, filter them, read the
details of three" costs one model call per step, each carrying every earlier
result. A tool script does those steps in one call and returns only what the
model needs. The idea follows Cloudflare's Code Mode, without MCP: UA's tools
run inside the agent's process with the task's signed context, so the script
reaches them through a pipe to that process instead of a network service that
would need its own credential and a second place where access is decided.

What a script can reach (ua-architecture ``plans/tool_index_and_scripts_plan.md``):

- **Nothing directly.** It runs in the Landlock sandbox
  (``custom_tools.code_sandbox``) with no task folders, no granted folders,
  TCP closed by Landlock, and ``socket``/``socketpair``/``io_uring_setup``
  denied by a Linux seccomp-bpf filter, together with other system call ABIs
  and x32 calls on x86_64 (blocking UDP, TCP, and other sockets even through
  ``ctypes``); its only way out is two inherited pipes. No
  credential exists for it to read. When the operator turned the sandbox off,
  the kernel lacks Landlock network control, or the host cannot apply the
  seccomp socket filter, tool scripts are treated as off with one logged
  warning and any call is refused: running one unconfined would give every
  agent arbitrary code or unguarded network access.
- **Only read-level calls, checked here first** (``check_call``): the function
  must be one the agent holds for this work, offered by the operator's tool
  settings, callable from scripts (``custom_agents.tool_index.script_inputs``:
  read level for these inputs; dispatchers and tool loading never), within
  the call limit.
- **Then decided like a direct call.** An allowed call runs through Strands'
  tool executor on the turn's own Strands agent, the path a model's call
  takes: the access hook decides it, the activity trail, call budget and other
  hooks see it. It is marked as a script's call
  (``custom_tools.tool_script_context``) so that its group is not loaded into
  the model's list and its result goes to the script whole. A call that would
  pause for a person cannot pause inside a script; it fails and the model
  makes it directly.

Limits: wall-clock seconds, inner calls, each inner result's size, printed
output, memory and CPU (set by the runner). The result lists every inner call
and how it ended, and a stopped task kills the script's process group
(``custom_tools.tool_stop``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from custom_agents.turn_provenance import classify_tool_call

logger = logging.getLogger(__name__)

TOOL_SCRIPT_NAME = "run_tool_script"
RUNNER_FILE = "tool_script_runner.py"
SCRIPT_FILE = "script.py"


@dataclass(frozen=True)
class ScriptLimits:
    """How far one tool script may go."""

    wall_seconds: float = 120.0
    max_calls: int = 50
    max_script_chars: int = 20_000
    max_result_chars: int = 200_000  # one inner result handed to the script
    max_output_chars: int = 8_000  # printed output kept for the model
    memory_bytes: int = 1 << 30


class ScriptRefused(Exception):
    """The script cannot run here; the message says why and what to do."""


@dataclass
class ScriptRun:
    """What one script did: its calls, its result or error, and what it printed."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    output: str = ""
    stopped: str | None = None

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {"status": "error" if self.error or self.stopped else "success", "calls": self.calls}
        if self.error:
            body["error"] = self.error
        if self.stopped:
            body["stopped"] = self.stopped
        if not self.error and not self.stopped:
            body["result"] = self.result
        if self.output:
            body["printed"] = self.output
        if self.notes:
            body["notes"] = self.notes
        return body


# -- refusing before anything runs -----------------------------------------------------------


def sandbox_refusal() -> str | None:
    """Why the sandbox cannot hold a tool script here, or None when it can."""

    from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT

    return SANDBOX_WORKSPACE_IO_PORT.require().tool_script_sandbox_refusal()


def check_call(agent: Any, catalog: Any, name: Any, inputs: Any, held: set[str]) -> str | None:
    """Why a script may not make this call, or None when it may (module docstring)."""

    import difflib

    from custom_agents._ports import TOOL_CATALOG_PORT
    from custom_agents.tool_index import script_inputs
    from custom_agents.tool_loading import offered_names

    if not isinstance(name, str) or not name:
        return "A tool call needs a function name."
    if not isinstance(inputs, dict):
        return f"{name}'s inputs must be given by name."
    tools = TOOL_CATALOG_PORT.require().trusted_tools()
    if name not in tools:
        closest = difflib.get_close_matches(name, sorted(tools), n=3, cutoff=0.5)
        hint = f" The closest names are: {', '.join(closest)}." if closest else ""
        return f"No tool function is named {name!r}.{hint}"
    allowed = script_inputs(catalog, name)
    if allowed is None:
        return f"{name} changes things or cannot run from a script; call it directly."
    if name not in held:
        return f"You do not hold {name} for this work; find_tools shows whether you may use it and how to ask."
    if name not in offered_names(agent, {name}):
        return f"The operator's tool settings do not offer {name}."
    if not allowed.allows(inputs):
        return (
            f"From a script, {name} runs only with {allowed.argument} set to one of {', '.join(allowed.values)}; "
            "call it directly for anything else."
        )
    return None


# -- running one inner call ------------------------------------------------------------------


def _block_value(block: dict[str, Any]) -> Any:
    if "json" in block:
        return block["json"]
    if "text" in block:
        text = str(block["text"])
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return text
    return {key: "<not text>" for key in block}


def _result_value(result: dict[str, Any]) -> tuple[Any, list[str]]:
    """A tool result as the script sees it, and any notes added to it.

    The tool's own answer is its first content block (parsed JSON when the
    text is JSON). Blocks after it are notes hooks added, such as the task's
    tool-call budget warning (``custom_agents.runtime_guardrails``): the
    script gets the answer's own shape, and the notes go to the model with
    the script's result.
    """

    blocks = list(result.get("content") or [])
    if not blocks:
        return None, []
    notes = [str(block.get("text")) for block in blocks[1:] if "text" in block]
    return _block_value(blocks[0]), notes


def _error_text(result: dict[str, Any]) -> str:
    texts = [str(block.get("text")) for block in result.get("content") or [] if "text" in block]
    return " ".join(texts).strip() or "The tool call failed."


def _clear_inner_interrupts(
    interrupt_state: Any,
    event: Any,
    prior_interrupt_ids: set[str],
    was_activated: bool,
) -> None:
    """Remove only the interrupts raised by this inner script call so sibling turn interrupts survive."""

    if interrupt_state is None:
        return
    interrupts = getattr(interrupt_state, "interrupts", None)
    if isinstance(interrupts, dict):
        emitted_ids = {
            str(getattr(item, "id", ""))
            for item in (getattr(event, "interrupts", None) or ())
            if getattr(item, "id", None)
        }
        to_remove = emitted_ids | (set(interrupts) - prior_interrupt_ids)
        for interrupt_id in to_remove:
            interrupts.pop(interrupt_id, None)
        if not interrupts and not was_activated:
            interrupt_state.activated = False


async def execute_call(
    strands_agent: Any,
    invocation_state: dict[str, Any],
    name: str,
    inputs: dict[str, Any],
    *,
    parent_tool_use_id: str = "",
    parent_tool_use: Any = None,
    call_index: int = 0,
) -> tuple[bool, Any, list[str]]:
    """Run one call through Strands' tool executor, as a script's call; (succeeded, value or error text, notes).

    It runs on the event loop the turn's own tool calls use (``run_tool_script``
    is an async tool), because task operations must stay on their owning loop.
    Strands' own direct calls (``agent.tool.<name>``) use the same executor
    stream, but only for tools already in the registry; a script's tool may be
    one the index lists without a definition, which ``OnRequestToolHook`` gives
    the call without loading its group. The executor is private Strands API,
    pinned by ``tests/test_tool_scripts.py``.
    """

    from strands.tools.executors._executor import ToolExecutor
    from strands.types._events import ToolInterruptEvent
    from strands.types.tools import ToolResult, ToolUse

    from custom_agents._ports import TOOL_CALL_SCOPE_PORT
    from id_generation import new_id

    inner_tool_use_id = (
        f"{parent_tool_use_id}#script:{call_index}"
        if parent_tool_use_id
        else new_id("tooluse_script")
    )
    tool_use = cast(ToolUse, {"toolUseId": inner_tool_use_id, "name": name, "input": dict(inputs)})
    results: list[ToolResult] = []
    # A copy shares the turn's request state (call budget) and ToolStop, but Strands' updates stay here.
    state = dict(invocation_state or {})
    interrupt_state = getattr(strands_agent, "_interrupt_state", None)
    prior_interrupt_ids = set(getattr(interrupt_state, "interrupts", None) or ()) if interrupt_state is not None else set()
    was_activated = bool(getattr(interrupt_state, "activated", False)) if interrupt_state is not None else False
    with TOOL_CALL_SCOPE_PORT.require().tool_script_call(
        parent_tool_use_id=parent_tool_use_id, parent_tool_use=parent_tool_use
    ):
        async for event in ToolExecutor._stream(strands_agent, tool_use, results, state):
            if isinstance(event, ToolInterruptEvent):
                _clear_inner_interrupts(interrupt_state, event, prior_interrupt_ids, was_activated)
                return False, f"{name} needs a person's decision, which cannot happen inside a script; call it directly.", []
    if not results:
        return False, f"{name} returned no result.", []
    result = cast(dict[str, Any], results[0])
    if result.get("status") == "error":
        return False, _error_text(result), []
    value, notes = _result_value(result)
    return True, value, notes


# -- the script process ----------------------------------------------------------------------


async def _bounded_output(stream: asyncio.StreamReader, limit: int) -> str:
    """At most ``limit`` characters of a stream, read to its end so a chatty script never blocks on a full pipe."""

    kept: list[str] = []
    size = dropped = 0
    while chunk := await stream.read(4096):
        text = chunk.decode("utf-8", errors="replace")
        room = max(limit - size, 0)
        kept.append(text[:room])
        size += min(room, len(text))
        dropped += max(len(text) - room, 0)
    body = "".join(kept)
    return body + (f"\n... {dropped} more characters not kept" if dropped else "")


def _end_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


@dataclass
class _Session:
    """What answering one script needs: the agent, its turn, what it holds, and the run so far."""

    agent: Any
    strands_agent: Any
    invocation_state: dict[str, Any]
    catalog: Any
    held: set[str]
    run: ScriptRun
    limits: ScriptLimits
    parent_tool_use_id: str = ""
    parent_tool_use: Any = None
    next_call_index: int = 0


async def run_script(
    agent: Any,
    strands_agent: Any,
    invocation_state: dict[str, Any],
    code: str,
    *,
    tool_stop: Any = None,
    limits: ScriptLimits = ScriptLimits(),
    parent_tool_use_id: str = "",
    parent_tool_use: Any = None,
) -> ScriptRun:
    """Run one tool script for the agent's current turn; raises ``ScriptRefused`` when it cannot start."""

    from custom_agents.access_runtime import runtime_access
    from custom_agents.strands_parts import current_parts
    from custom_agents.tool_index import held_functions
    from custom_agents.tool_presentation import presentation
    from runtime_settings.tool_presentation_contract import TOOL_PRESENTATION_INDEX_AND_SCRIPTS

    if presentation(agent) != TOOL_PRESENTATION_INDEX_AND_SCRIPTS:
        raise ScriptRefused("Tool scripts are not on for this team (agent.tool_presentation). Call the tools directly.")
    if not str(code or "").strip():
        raise ScriptRefused("The script is empty. Write a function body that calls tools.<name>(...) and returns a value.")
    if len(code) > limits.max_script_chars:
        raise ScriptRefused(f"The script is longer than {limits.max_script_chars} characters; keep it short.")
    refusal = sandbox_refusal()
    if refusal:
        raise ScriptRefused(refusal)
    session = _Session(
        agent,
        strands_agent,
        invocation_state,
        runtime_access(agent).catalog,
        held_functions(agent, current_parts(agent)),
        ScriptRun(),
        limits,
        parent_tool_use_id=parent_tool_use_id,
        parent_tool_use=parent_tool_use,
    )
    scratch = Path(tempfile.mkdtemp(prefix="ua-tool-script-"))
    try:
        await _run_in(scratch, session, code, tool_stop)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    run = session.run
    logger.info(
        "A tool script ended. event=tool_script_finished agent_id=%s calls=%d refused=%d status=%s stopped=%s",
        getattr(agent, "id", None),
        len(run.calls),
        sum(1 for call in run.calls if call.get("refused")),
        "error" if run.error else "success",
        run.stopped,
    )
    return run


def _sandbox_settings() -> dict[str, str]:
    """Only sandbox mode and protected-root locations; never operator extra paths."""

    from runtime_settings.code_sandbox_contract import ENV_CODE_SANDBOX_MODE

    keys = (
        ENV_CODE_SANDBOX_MODE,
        "TEAM_INSTANCE_ROOT",
        "SECURE_TOOL_BROKER_CREDENTIALS_DIR",
    )
    return {key: os.environ[key] for key in keys if key in os.environ}


async def _run_in(scratch: Path, session: _Session, code: str, tool_stop: Any) -> None:
    """Start the sandboxed runner in ``scratch`` and serve it; every descriptor and the process end here."""

    from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT, TOOL_CALL_SCOPE_PORT

    shutil.copyfile(TOOL_CALL_SCOPE_PORT.require().tool_script_runner_path(), scratch / RUNNER_FILE)
    (scratch / SCRIPT_FILE).write_text(code, encoding="utf-8")
    request_read, request_write = os.pipe()
    reply_read, reply_write = os.pipe()
    process: asyncio.subprocess.Process | None = None
    printed: asyncio.Task[str] | None = None
    child_ends = [request_write, reply_read]
    try:
        command = SANDBOX_WORKSPACE_IO_PORT.require().prepare_sandboxed_command(
            (
                sys.executable, "-I", "-S", str(scratch / RUNNER_FILE),
                str(request_write), str(reply_read), str(scratch / SCRIPT_FILE),
                str(session.limits.memory_bytes), str(int(session.limits.wall_seconds) + 5),
            ),
            task_roots=(),
            env={"PATH": os.defpath, "LANG": "C.UTF-8"},
            settings_env=_sandbox_settings(),
            network=False,
            scratch_dir=str(scratch),
            block_sockets=True,
        )
        process = await asyncio.create_subprocess_exec(
            *command.argv,
            env=command.env,
            cwd=str(scratch),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            pass_fds=tuple(child_ends),
            start_new_session=True,
        )
        if tool_stop is not None:
            tool_stop.process_group_recorder(TOOL_SCRIPT_NAME)(process.pid)
        for fd in child_ends:
            os.close(fd)
        child_ends.clear()
        assert process.stdout is not None
        printed = asyncio.create_task(_bounded_output(process.stdout, session.limits.max_output_chars))
        req_read_fd, rep_write_fd = request_read, reply_write
        request_read = reply_write = -1  # ownership transferred to _serve
        await _serve(session, req_read_fd, rep_write_fd, tool_stop)
        _end_process(process)
        await process.wait()
        session.run.output = (await printed).strip()
        printed = None
    finally:
        for fd in (request_read, reply_write, *child_ends):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if process is not None and process.returncode is None:
            _end_process(process)
            await process.wait()
        if printed is not None:
            if not printed.done():
                printed.cancel()
            try:
                await printed
            except (asyncio.CancelledError, OSError):
                pass


def _stop_reason(session: _Session, tool_stop: Any, deadline: float) -> str | None:
    if tool_stop is not None and tool_stop.is_requested():
        return "The task was stopped, so the script was ended."
    if time.monotonic() > deadline:
        return f"The script ran longer than {int(session.limits.wall_seconds)} seconds and was ended."
    return None


async def _handle(session: _Session, line: bytes, reply_write: int) -> bool:
    """Handle one line from the script (empty at its end); True when the script has ended."""

    run = session.run
    if not line:
        if run.result is None and run.error is None:
            run.error = "The script process ended without a result."
        return True
    message = _parsed(line.decode("utf-8", errors="replace"))
    kind = message.get("kind")
    if kind == "done":
        run.result = message.get("result")
        return True
    if kind == "error":
        run.error = str(message.get("error") or "The script failed.")
        return True
    if kind != "call":
        run.error = "The script sent something that is not a tool call."
        return True
    reply = (json.dumps(await _answer(session, message), default=str) + "\n").encode("utf-8")
    # A reply can be larger than a pipe holds; the script reads it while this thread writes.
    try:
        await asyncio.to_thread(_write_all, reply_write, reply)
    except OSError:
        if run.error is None and run.stopped is None:
            run.error = "The script process closed its reply pipe before receiving the tool result."
        return True
    return False


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


async def _serve(session: _Session, request_read: int, reply_write: int, tool_stop: Any) -> None:
    """Answer the script's calls until it ends, is stopped, or runs out of time; closes both descriptors."""

    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=4 * session.limits.max_result_chars)
    request_file = None
    transport = None
    try:
        request_file = os.fdopen(request_read, "rb", buffering=0)
        request_read = -1  # owned by request_file now
        transport, _protocol = await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), request_file
        )
        request_file = None  # owned by transport now
        deadline = time.monotonic() + session.limits.wall_seconds
        while True:
            reason = _stop_reason(session, tool_stop, deadline)
            if reason:
                session.run.stopped = reason
                return
            try:
                line = await asyncio.wait_for(reader.readline(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            except ValueError:
                session.run.error = (
                    "The script sent or returned a message larger than the pipe size limit."
                )
                return
            if await _handle(session, line, reply_write):
                return
    finally:
        if transport is not None:
            transport.close()
        if request_file is not None:
            try:
                request_file.close()
            except OSError:
                pass
        if request_read >= 0:
            try:
                os.close(request_read)
            except OSError:
                pass
        try:
            os.close(reply_write)
        except OSError:
            pass


def _parsed(line: str) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


async def _answer(session: _Session, message: dict[str, Any]) -> dict[str, Any]:
    agent, run, limits = session.agent, session.run, session.limits
    name, inputs = message.get("tool"), message.get("input")
    if len(run.calls) >= limits.max_calls:
        refusal: str | None = f"A script may make at most {limits.max_calls} tool calls."
    else:
        refusal = check_call(agent, session.catalog, name, inputs, session.held)
    if refusal:
        run.calls.append({"tool": str(name), "ok": False, "refused": True, "error": refusal})
        logger.info(
            "A tool script's call was refused. event=tool_script_call_refused agent_id=%s tool=%s reason=%s",
            getattr(agent, "id", None),
            name,
            refusal,
        )
        return {"ok": False, "error": refusal}
    session.next_call_index += 1
    try:
        ok, value, notes = await execute_call(
            session.strands_agent,
            session.invocation_state,
            str(name),
            dict(inputs or {}),
            parent_tool_use_id=session.parent_tool_use_id,
            parent_tool_use=session.parent_tool_use,
            call_index=session.next_call_index,
        )
    except Exception as exc:  # noqa: BLE001 - one failed call fails in the script, not the turn
        logger.exception(
            "A tool script's call failed. event=tool_script_call_failed agent_id=%s tool=%s", getattr(agent, "id", None), name
        )
        ok, value, notes = False, f"{name} failed: {exc}", []
    raw_value = value
    run.notes.extend(note for note in notes if note not in run.notes)
    if ok:
        size = len(json.dumps(value, default=str))
        if size > limits.max_result_chars:
            ok, value = False, (
                f"{name}'s result has {size} characters, more than a script takes ({limits.max_result_chars}); "
                "ask for less (a smaller limit, a narrower query)."
            )
    classified_result: Any = (
        raw_value
        if ok
        else {"status": "error", "content": [{"text": str(raw_value)}]}
    )
    is_tainted, taint_sources = classify_tool_call(
        str(name),
        tool_input=inputs if isinstance(inputs, dict) else None,
        tool_result=classified_result,
        known_mcp_prefixes=tuple(getattr(session.catalog, "mcp_prefixes", ()) or ()),
    )
    call_entry: dict[str, Any] = {
        "tool": str(name),
        "ok": ok,
        "tainted": is_tainted,
    }
    if is_tainted and taint_sources:
        call_entry["taint_sources"] = taint_sources
    if not ok:
        call_entry["error"] = value
    run.calls.append(call_entry)
    return {"ok": True, "result": value} if ok else {"ok": False, "error": value}


__all__ = [
    "ScriptLimits",
    "ScriptRefused",
    "ScriptRun",
    "TOOL_SCRIPT_NAME",
    "check_call",
    "execute_call",
    "run_script",
    "sandbox_refusal",
]

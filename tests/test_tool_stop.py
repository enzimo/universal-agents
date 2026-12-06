"""A turn's ToolStop ends the commands its tools run (custom_tools.tool_stop).

Real process supervisor, real sandbox, real shell and python_env tools; the
tools run in a worker thread, the way Strands runs synchronous tools.
"""

from __future__ import annotations

import signal
import subprocess
import threading
from pathlib import Path

import pytest

from custom_tools.non_interactive_shell import shell
from tests.task_work_support import set_agent_ref
from custom_tools.shell_execution import ProcessRequest, run_process
from custom_tools.tool_stop import (
    ToolStop,
    _read_stat,
    _StartedGroup,
)
from tests.tool_stop_support import tool_context
from tests.turn_tool_stop_support import (
    agents_folder,
    kill_if_alive,
)


@pytest.fixture
def work_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands_without_agent):
    set_agent_ref(None)
    folder = agents_folder(tmp_path, monkeypatch)
    yield folder
    for pid_file in folder.glob("*.pid"):
        kill_if_alive(pid_file)
    set_agent_ref(None)


def _results(result: dict) -> list[dict[str, str]]:
    """Each command's fields from the shell tool's text result."""

    parsed = []
    for block in result["content"][1:]:
        lines = block["text"].split("\n")
        parsed.append(dict(line.split(": ", 1) for line in lines if ": " in line and not line.startswith(" ")))
    return parsed


# --- the process supervisor -------------------------------------------------


def test_run_process_never_starts_a_command_after_a_stop(tmp_path: Path) -> None:
    stopped = threading.Event()
    stopped.set()
    marker = tmp_path / "ran"

    result = run_process(
        ProcessRequest(argv=("touch", str(marker)), cwd=str(tmp_path), env={"PATH": "/usr/bin:/bin"}, timeout_seconds=5),
        cancel_event=stopped,
    )

    assert result.termination_reason == "cancelled"
    assert result.exit_code == 130
    assert not marker.exists()


# --- ToolStop ---------------------------------------------------------------


def test_a_tool_call_counts_as_running_until_it_returns() -> None:
    stop = ToolStop(agent_id="agent", task_id="task")
    with stop.tool_call("shell", "use-1") as event:
        assert event is stop.event
        [call] = stop.running()
        assert (call.tool_name, call.tool_use_id) == ("shell", "use-1")
    assert stop.running() == ()


def test_the_first_stop_reason_is_kept() -> None:
    stop = ToolStop(agent_id="agent", task_id="task")
    assert stop.request("lease_loss_handback") is True
    assert stop.request("turn_cancelled") is False
    assert stop.reason == "lease_loss_handback"


# --- the shell tool ---------------------------------------------------------


def test_a_shell_call_that_starts_after_the_stop_runs_nothing(work_dir: Path) -> None:
    marker = work_dir / "ran.txt"
    stop = ToolStop(agent_id="agent", task_id="task")
    stop.request("task_stopped")

    result = shell._tool_func(command=f"touch {marker.name}", tool_context=tool_context(stop), work_dir=str(work_dir))

    assert result == {"status": "error", "content": [{"text": "Command not started because the task was stopped"}]}
    assert not marker.exists()


# --- what production hands tools -------------------------------------------


# --- processes a command leaves behind -------------------------------------


BACKGROUND = "sh -c 'echo $$ > {pid}; exec sleep 60' > /dev/null 2>&1 & sleep 0.3; echo started"


def test_a_reused_process_group_number_is_never_signalled(tmp_path: Path) -> None:
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        stop = ToolStop(agent_id="agent", task_id="task")
        started = _read_stat(other.pid)
        assert started is not None
        # A group recorded earlier whose number now belongs to this unrelated process.
        stop._groups.append(_StartedGroup(pgid=other.pid, leader_start=started.start - 1, tool_name="shell"))
        assert stop.signal_process_groups(signal.SIGKILL) == ()
        assert other.poll() is None

        stop.process_group_recorder("shell")(other.pid)
        [ended] = stop.signal_process_groups(signal.SIGKILL)
        assert ended.pgid == other.pid and other.pid in ended.pids
        assert other.wait(5) == -signal.SIGKILL
    finally:
        if other.poll() is None:
            other.kill()

"""Subprocess signal/unexpected-close shutdown tests for ``strands_main`` and spawned worker registry."""

from __future__ import annotations

import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace


def test_sigterm_reaches_agent_cleanup_in_subprocess() -> None:
    """SIGTERM triggers ``set_exit_flag()``, runs ``connect()`` cleanup, and exits 0."""

    script = textwrap.dedent(
        """
        import asyncio
        from strands_main import run_agent_with_signal_handlers

        class Agent:
            id = "agent_id_signal_subprocess"

            def __init__(self):
                self.exit_event = asyncio.Event()

            def set_exit_flag(self):
                self.exit_event.set()

            def set_transport_closed_handler(self, handler):
                pass

            async def connect(self):
                print("READY", flush=True)
                try:
                    await self.exit_event.wait()
                finally:
                    print("CLEANUP", flush=True)

        async def main():
            await run_agent_with_signal_handlers(Agent())

        asyncio.run(main())
        """
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "READY"

    process.send_signal(signal.SIGTERM)
    stdout, stderr = process.communicate(timeout=10)

    assert process.returncode == 0, stderr
    assert "CLEANUP" in stdout


def test_nats_closed_for_good_stops_the_agent_and_exits_1_after_cleanup_in_subprocess() -> None:
    """The agent's unexpected-close handler stops it like a signal, then the process exits 1 for its supervisor."""

    script = textwrap.dedent(
        """
        import asyncio
        from strands_main import run_agent_with_signal_handlers

        class Agent:
            id = "agent_id_nats_close_subprocess"

            def __init__(self):
                self.exit_event = asyncio.Event()
                self.closed_handler = None

            def set_exit_flag(self):
                self.exit_event.set()

            def set_transport_closed_handler(self, handler):
                self.closed_handler = handler

            async def connect(self):
                try:
                    # What the adapter does when the client closes for good.
                    self.closed_handler(RuntimeError("nats: 'Authorization Violation'"))
                    await asyncio.wait_for(self.exit_event.wait(), timeout=5)
                finally:
                    print("CLEANUP", flush=True)

        asyncio.run(run_agent_with_signal_handlers(Agent()))
        print("RETURNED", flush=True)
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 1, completed.stderr
    assert "CLEANUP" in completed.stdout
    assert "RETURNED" not in completed.stdout
    assert "event=agent_nats_close " in completed.stderr
    assert "agent_id=agent_id_nats_close_subprocess" in completed.stderr


def test_spawned_agent_registry_requests_exit_and_joins(monkeypatch) -> None:
    """``shutdown_spawned_agents`` requests exit on registered local worker threads and joins them."""

    from custom_agents import strands_team

    class FakeFuture:
        def __init__(self) -> None:
            self.waited = False

        def result(self, *, timeout) -> None:
            assert timeout > 0
            self.waited = True

    class FakeThread:
        def __init__(self) -> None:
            self.joined = False

        def join(self, *, timeout) -> None:
            assert timeout > 0
            self.joined = True

        def is_alive(self) -> bool:
            return not self.joined

    class FakeLoop:
        @staticmethod
        def is_running() -> bool:
            return True

    future = FakeFuture()
    thread = FakeThread()

    async def exit_agent() -> None:
        return None

    def fake_run_coroutine_threadsafe(coroutine, loop):
        assert isinstance(loop, FakeLoop)
        coroutine.close()
        return future

    monkeypatch.setattr(
        strands_team.asyncio,
        "run_coroutine_threadsafe",
        fake_run_coroutine_threadsafe,
    )
    agent = SimpleNamespace(id="agent_id_spawned", exit_agent=exit_agent)
    handle = strands_team._SpawnedAgentHandle(
        agent=agent,
        thread=thread,
        team_id="team_test",
        runtime_loop=FakeLoop(),
    )
    with strands_team._SPAWNED_AGENT_LOCK:
        strands_team._SPAWNED_AGENTS[agent.id] = handle
    try:
        strands_team.shutdown_spawned_agents(
            "team_test",
            "agent_id_manager",
            1.0,
        )
        assert future.waited is True
        assert thread.joined is True
    finally:
        with strands_team._SPAWNED_AGENT_LOCK:
            strands_team._SPAWNED_AGENTS.pop(agent.id, None)

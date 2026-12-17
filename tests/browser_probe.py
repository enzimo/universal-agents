"""Shared headless Chromium browser test marker and Web Chat probe runner.

Browser probes (``tests/*_probe.cjs``) check layout, contrast, focus, and live
rendering behavior that only a real browser shows. They require Node Playwright
and Chromium, so they are opt-in (``RUN_CHROMIUM_TESTS=1``) and use the
approved 120-second per-test timeout exception.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

import pytest

from tests.web_chat_browser_fixture import WebChatFixtureServer, start_web_chat_fixture

requires_chromium = pytest.mark.skipif(
    os.environ.get("RUN_CHROMIUM_TESTS") != "1",
    reason="set RUN_CHROMIUM_TESTS=1 with Node Playwright and Chromium installed",
)


def _node_command(probe_script: Path, base_url: str, shots_dir: Path) -> list[str]:
    if shutil.which("rtk"):
        return ["rtk", "proxy", "node", str(probe_script), base_url, str(shots_dir)]
    return ["node", str(probe_script), base_url, str(shots_dir)]


def run_web_chat_probe(
    probe_script: Path,
    shots_dir: Path,
    *,
    timeout: int = 180,
    start_fixture: Callable[[], tuple[WebChatFixtureServer, threading.Thread]] = start_web_chat_fixture,
) -> Any:
    """Serve a Web Chat fixture, run ``probe_script``, assert zero unhandled routes, and return JSON.

    ``start_fixture`` picks the fixture: the Web Chat one by default, or one that
    extends it, such as ``tests.knowledge_browser_fixture.start_knowledge_fixture``.
    """

    server, thread = start_fixture()
    try:
        try:
            result = subprocess.run(
                _node_command(probe_script, f"http://127.0.0.1:{server.server_port}", shots_dir),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = (
                exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            )
            pytest.fail(
                f"Browser probe {probe_script.name} timed out after {timeout}s.\n"
                f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert server.unhandled_requests == [], f"Unexpected unhandled fixture routes: {server.unhandled_requests}"
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])

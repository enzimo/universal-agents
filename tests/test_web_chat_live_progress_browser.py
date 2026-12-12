"""Headless Chromium browser tests for Web Chat's Live Working Status bubble (A4).

Runs ``tests/web_chat_live_progress_probe.cjs`` against the aesthetic preview
server in real headless Chromium, verifying dark and light WCAG contrast,
dotted border and bounded scrolling viewport, live step and delegation counter
progression (0/3 -> 1/3 -> 3/3), interim-message DOM preservation (C20a),
sliding 40-step auto-scroll and scroll-up yield (C20b), disappearance on final
reply, Settings -> Appearance toggle persistence and zero traffic when OFF,
and reduced-motion compliance.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from scripts.run_onboarding_aesthetic_preview import DEFAULT_ASSET_ROOT, build_handler
from tests.browser_probe import requires_chromium

PROBE = Path(__file__).with_name("web_chat_live_progress_probe.cjs")


def _node_cmd(url: str, shots_dir: Path) -> list[str]:
    if shutil.which("rtk"):
        return ["rtk", "proxy", "node", str(PROBE), url, str(shots_dir)]
    return ["node", str(PROBE), url, str(shots_dir)]


@requires_chromium
def test_web_chat_live_progress_bubble_in_chromium(tmp_path: Path) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(DEFAULT_ASSET_ROOT))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        result = subprocess.run(
            _node_cmd(f"http://127.0.0.1:{server.server_port}", tmp_path),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["ok"] is True
    assert report["lifecycle"]["appearancePuts"] == 0
    for scheme in ("light", "dark"):
        assert (tmp_path / f"live-progress-bubble-{scheme}.png").exists()

"""Headless Chromium browser tests for Web Chat transcript & sidebar windowing (A4).

Runs ``tests/web_chat_transcript_window_probe.cjs`` against the onboarding aesthetic
preview server in real headless Chromium, verifying:
- 250-message paginated thread keeps #message-list <= 60 mounted items across all
  scroll-up / prepend / scroll-down transitions with zero visible scroll jump;
- Floating Jump to latest pill shows on scroll-back (noting unread replies with
  WCAG AA dark/light contrast), snaps straight to newest 60 items, trims RAM to
  <= 150 messages restoring hasMoreHistory, and moves keyboard focus to
  #message-input (C17, C19);
- Active [data-broker-frame] iframe stays attached off-window without reloading
  and restores typed input and frame height when back in view (C07b);
- Large thread-list sidebar sections (> 40 rows) bound DOM rows to <= 50 and
  slide in 25-row chunks on scroll while keeping collapsed sections at 0 rows.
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

PROBE = Path(__file__).with_name("web_chat_transcript_window_probe.cjs")


def _node_cmd(url: str, shots_dir: Path) -> list[str]:
    if shutil.which("rtk"):
        return ["rtk", "proxy", "node", str(PROBE), url, str(shots_dir)]
    return ["node", str(PROBE), url, str(shots_dir)]


@requires_chromium
def test_web_chat_transcript_and_sidebar_windowing_in_chromium(tmp_path: Path) -> None:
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
    assert report["maxMountedObserved"] <= 60
    assert report["brokerFrameLoads"] == 1
    assert report["preservedDraft"] == "typed-secret-value"
    for scheme in ("light", "dark"):
        assert (tmp_path / f"transcript-window-pill-{scheme}.png").exists()

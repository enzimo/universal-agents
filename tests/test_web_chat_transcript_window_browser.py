"""Headless Chromium browser tests for Web Chat transcript & sidebar windowing.

Runs ``tests/web_chat_transcript_window_probe.cjs`` against the Web Chat test
fixture (``tests/web_chat_browser_fixture.py``) in real headless Chromium,
verifying:
- 250-message paginated thread keeps #message-list <= 60 mounted items across all
  scroll-up / prepend / scroll-down transitions with zero visible scroll jump;
- Floating Jump to latest pill shows on scroll-back (noting unread replies with
  WCAG AA dark/light contrast), snaps straight to newest 60 items, trims RAM to
  <= 150 messages restoring hasMoreHistory, and moves keyboard focus to
  #message-input;
- Active [data-broker-frame] iframe stays attached off-window without reloading
  and restores typed input and frame height when back in view;
- Large thread-list sidebar sections (> 40 rows) bound DOM rows to <= 50 and
  slide in 25-row chunks on scroll while keeping collapsed sections at 0 rows.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.browser_probe import requires_chromium, run_web_chat_probe

PROBE = Path(__file__).with_name("web_chat_transcript_window_probe.cjs")


@requires_chromium
@pytest.mark.timeout(120)
def test_web_chat_transcript_and_sidebar_windowing_in_chromium(tmp_path: Path) -> None:
    report = run_web_chat_probe(PROBE, tmp_path)
    assert report["ok"] is True
    assert report["maxMountedObserved"] <= 60
    assert report["brokerFrameLoads"] == 1
    assert report["preservedDraft"] == "typed-secret-value"
    for scheme in ("light", "dark"):
        assert (tmp_path / f"transcript-window-pill-{scheme}.png").exists()

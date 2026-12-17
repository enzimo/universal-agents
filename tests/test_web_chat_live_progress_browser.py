"""Headless Chromium browser tests for Web Chat's Live Working Status bubble.

Runs ``tests/web_chat_live_progress_probe.cjs`` against the Web Chat test fixture
(``tests/web_chat_browser_fixture.py``) in real headless Chromium, verifying dark
and light WCAG contrast, dotted border and bounded scrolling viewport, live step
and delegation counter progression (0/3 -> 1/3 -> 3/3), interim-message DOM
preservation, sliding 40-step auto-scroll and scroll-up yield, disappearance on
final reply, Settings -> Appearance toggle persistence and zero traffic when OFF,
and reduced-motion compliance.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.browser_probe import requires_chromium, run_web_chat_probe

PROBE = Path(__file__).with_name("web_chat_live_progress_probe.cjs")


@requires_chromium
@pytest.mark.timeout(120)
def test_web_chat_live_progress_bubble_in_chromium(tmp_path: Path) -> None:
    report = run_web_chat_probe(PROBE, tmp_path)
    assert report["ok"] is True
    assert report["lifecycle"]["appearancePuts"] == 0
    for scheme in ("light", "dark"):
        assert (tmp_path / f"live-progress-bubble-{scheme}.png").exists()

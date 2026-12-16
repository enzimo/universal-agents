"""Headless Chromium browser tests for Web Chat's Live Working Status bubble."""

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

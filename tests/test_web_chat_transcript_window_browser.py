"""Headless Chromium browser tests for Web Chat transcript & sidebar windowing."""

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

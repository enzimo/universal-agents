"""Web Chat's agent trail in headless Chromium against the minimal Web Chat fixture."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.browser_probe import requires_chromium, run_web_chat_probe

PROBE = Path(__file__).with_name("web_chat_agent_trail_probe.cjs")


@requires_chromium
@pytest.mark.timeout(120)
def test_agent_trail_contrast_motion_and_hover_footer_in_chromium(tmp_path: Path) -> None:
    checked = run_web_chat_probe(PROBE, tmp_path)
    assert len(checked) == 5
    for scheme in ("light", "dark"):
        assert (tmp_path / f"agent-trail-working-row-{scheme}.png").exists()
        assert (tmp_path / f"agent-trail-hover-{scheme}.png").exists()

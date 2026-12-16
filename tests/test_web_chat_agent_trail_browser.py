"""Web Chat's agent trail in headless Chromium against the Web Chat test fixture.

``web_chat_agent_trail_probe.cjs`` measures what only a real browser shows: each
triangle's contrast against the pixels drawn behind it in normal, hovered, active,
and Needs you rows in both themes (at least 3:1), that those backgrounds stay in
the range ``agent_trail.mjs`` fits its colours to, that the pulse stops without
motion or with Interface Animation off, the row's words for who works, and the
hover card's footer. Served by ``tests/web_chat_browser_fixture.py``; opt-in via
``RUN_CHROMIUM_TESTS=1`` with screenshots written to the test's temp folder.
"""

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

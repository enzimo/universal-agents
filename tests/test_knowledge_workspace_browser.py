"""The standalone Knowledge workspace (``/knowledge``) in headless Chromium.

``knowledge_workspace_browser_probe.mjs`` checks what only a real browser shows:
the sign-in gate, KaTeX and Mermaid rendering, the table of contents and link
hover card, the TipTap editor (slash menu, wikilink autocomplete, tables,
paste, refusal recovery), the quick switcher, revision diffs, themes, Wiki
Health, both ZIP exports, and the classic ``/webchat?view=knowledge`` page.
Served by ``tests/knowledge_browser_fixture.py`` with the committed bundle;
opt-in via ``RUN_CHROMIUM_TESTS=1``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.browser_probe import requires_chromium, run_web_chat_probe
from tests.knowledge_browser_fixture import start_knowledge_fixture

PROBE = Path(__file__).with_name("knowledge_workspace_browser_probe.mjs")


@requires_chromium
@pytest.mark.timeout(120)
def test_knowledge_workspace_end_to_end_in_chromium(tmp_path: Path) -> None:
    result = run_web_chat_probe(PROBE, tmp_path, timeout=110, start_fixture=start_knowledge_fixture)
    assert result["ok"] is True
    assert result["checks"], "The probe reported no checks."
    screenshots = result.get("screenshots") or []
    assert len(screenshots) >= 7, f"Expected Phase 2 screenshots, got {screenshots}"
    for name in screenshots:
        shot = tmp_path / name
        assert shot.is_file() and shot.stat().st_size > 0, f"Missing screenshot {shot}"

"""Web Chat's thread list in headless Chromium against the Web Chat test fixture.

``web_chat_thread_list_probe.cjs`` checks what only a real browser shows: the
layout and how many rows fit, the menu by right-click, keyboard and long press
with Rename and Delete, the hover preview, and the narrow layout. Served by
``tests/web_chat_browser_fixture.py``; opt-in via ``RUN_CHROMIUM_TESTS=1`` with
screenshots written to the test's temp folder.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.browser_probe import requires_chromium, run_web_chat_probe

PROBE = Path(__file__).with_name("web_chat_thread_list_probe.cjs")


@requires_chromium
@pytest.mark.timeout(120)
def test_thread_list_layout_menu_and_hover_preview_in_chromium(tmp_path: Path) -> None:
    checked = run_web_chat_probe(PROBE, tmp_path)
    assert len(checked) == 13
    assert {path.name for path in tmp_path.glob("*.png")} == {
        "thread-list-1280x880.png",
        "thread-menu.png",
        "thread-hover.png",
        "thread-status-failure.png",
        "thread-list-light.png",
        "thread-list-dark.png",
        "thread-list-390x844.png",
    }

"""Web Chat thread references (drag-drop, @thread picker, Retry, read-only round-trip) in headless Chromium.

Opt-in via ``RUN_CHROMIUM_TESTS=1`` matching the other Chromium probes against
``tests/web_chat_browser_fixture.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.browser_probe import requires_chromium, run_web_chat_probe

PROBE = Path(__file__).with_name("web_chat_thread_references_probe.cjs")


@requires_chromium
@pytest.mark.timeout(120)
def test_web_chat_thread_references_in_chromium(tmp_path: Path) -> None:
    checked = run_web_chat_probe(PROBE, tmp_path)
    assert checked == [
        "drag_drop_chip_with_title_and_date",
        "keyboard_picker_scroll_into_view_and_select",
        "failed_send_remove_chip_and_retry_sends_remaining",
        "failed_send_auto_prune_on_open_updates_retry",
        "readonly_roundtrip_preserves_chips",
    ]

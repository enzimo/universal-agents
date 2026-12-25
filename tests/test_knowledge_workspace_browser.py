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

import asyncio
import json
from pathlib import Path
import shutil

from aiohttp import ClientSession, CookieJar, web
import pytest

from tests.browser_probe import requires_chromium, run_web_chat_probe
from tests.knowledge_browser_fixture import start_knowledge_fixture
from tests.test_gateway_ask_conversation_routes import _append_msg, _build_ask_stack
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_ROLE_ASSISTANT,
    TRANSCRIPT_ROLE_USER,
)

PROBE = Path(__file__).with_name("knowledge_workspace_browser_probe.mjs")
REAL_GATEWAY_RESTORE_PROBE = Path(__file__).with_name(
    "saved_ask_real_gateway_restore_probe.mjs"
)
UI_CONTRAST_PROBE = Path(__file__).with_name("ui_contrast_browser_probe.mjs")


@requires_chromium
@pytest.mark.timeout(120)
def test_knowledge_workspace_end_to_end_in_chromium(tmp_path: Path) -> None:
    result = run_web_chat_probe(PROBE, tmp_path, timeout=110, start_fixture=start_knowledge_fixture)
    assert result["ok"] is True
    assert result["checks"], "The probe reported no checks."
    screenshots = result.get("screenshots") or []
    assert len(screenshots) >= 8, f"Expected Phase 2+3 screenshots, got {screenshots}"
    for name in screenshots:
        shot = tmp_path / name
        assert shot.is_file() and shot.stat().st_size > 0, f"Missing screenshot {shot}"


@requires_chromium
@pytest.mark.asyncio
@pytest.mark.timeout(120)
async def test_saved_ask_archive_restore_real_gateway_in_chromium(tmp_path: Path) -> None:
    """Archive and status-only Restore a saved Ask page in Chromium against the real gateway + KnowledgeService (C05, C34, A6)."""

    stack = _build_ask_stack(tmp_path)
    runner = web.AppRunner(stack.app.build_app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        sockets = site._server.sockets  # type: ignore[union-attr]
        port = int(sockets[0].getsockname()[1])
        base_url = f"http://127.0.0.1:{port}"

        async with ClientSession(cookie_jar=CookieJar(unsafe=True)) as http:
            login = await http.post(
                f"{base_url}/api/web-chat/auth",
                json={"token": "token_alice"},
                headers={"Origin": base_url, "Sec-Fetch-Site": "same-origin"},
            )
            assert login.status == 200
            csrf = str((await login.json()).get("permission_csrf_token") or "")
            hdrs = {
                "Origin": base_url,
                "Sec-Fetch-Site": "same-origin",
                "X-UA-Permission-CSRF": csrf,
            }

            ask_resp = await http.post(
                f"{base_url}/api/web-chat/knowledge/ask-thread", headers=hdrs
            )
            assert ask_resp.status == 201
            ask_session = (await ask_resp.json())["session"]
            ask_key = ask_session["session_key"]
            ask_conv = ask_session["conversation_id"]

            _append_msg(
                stack.store,
                owner="alice",
                session_key=ask_key,
                conversation_id=ask_conv,
                role=TRANSCRIPT_ROLE_USER,
                content="Check real gateway restore behavior for saved Ask pages.",
                created_at_utc="2026-12-18T03:00:00Z",
            )
            _append_msg(
                stack.store,
                owner="alice",
                session_key=ask_key,
                conversation_id=ask_conv,
                role=TRANSCRIPT_ROLE_ASSISTANT,
                content="Archive and Restore keep the saved conversation read-only.",
                created_at_utc="2026-12-18T03:00:05Z",
            )

            saved_resp = await http.post(
                f"{base_url}/api/web-chat/knowledge/ask-thread/new",
                json={"session_key": ask_key},
                headers=hdrs,
            )
            assert saved_resp.status == 200
            saved_slug = str((await saved_resp.json())["saved_page_slug"])

        cmd = (
            [
                "rtk",
                "proxy",
                "node",
                str(REAL_GATEWAY_RESTORE_PROBE),
                base_url,
                saved_slug,
                "token_alice",
            ]
            if shutil.which("rtk")
            else [
                "node",
                str(REAL_GATEWAY_RESTORE_PROBE),
                base_url,
                saved_slug,
                "token_alice",
            ]
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=90)
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        assert proc.returncode == 0, stdout + stderr
        payload = json.loads(stdout.strip().splitlines()[-1])
        assert payload["ok"] is True
        assert payload["slug"] == saved_slug
    finally:
        await runner.cleanup()


@requires_chromium
@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_disabled_button_cascade_and_contrast_in_chromium() -> None:
    """#381 (C04/C05/C13/C16): Verify computed opacity and WCAG AA contrast for every disabled button variant in real Chromium."""

    styles_css = (
        Path(__file__).resolve().parents[1]
        / "assistant_gateway"
        / "onboarding_web"
        / "assets"
        / "styles.css"
    )
    cmd = (
        ["rtk", "proxy", "node", str(UI_CONTRAST_PROBE), "onboarding-disabled", str(styles_css)]
        if shutil.which("rtk")
        else ["node", str(UI_CONTRAST_PROBE), "onboarding-disabled", str(styles_css)]
    )
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=50)
    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    assert proc.returncode == 0, stdout + stderr
    payload = json.loads(stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["mode"] == "onboarding-disabled"

"""Gateway tests for /knowledge, /knowledge-assets/*, Wiki Health, and authenticated ZIP export (A2).

Covers:
- strict CSP, Cache-Control: no-store, MIME allowlist, path-traversal and symlink refusal on /knowledge and /knowledge-assets/*;
- standalone startup session/CSRF/thread bootstrap sequence against real handlers (C05);
- Wiki Health single-flight coalescing, 60-second TTL cache, disconnect cancellation, partial reads, truncation, and shared stale-days rule (C07, C08);
- authenticated ZIP export (Markdown vault and static HTML), editor-label parity with the offline exporter, truncation headers/manifest, concurrency cap (429), and safe error handling (C07, C08, C39).
"""

from __future__ import annotations

import asyncio
import gc
import io
import json
import logging
import re
import socket
import threading
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.application import knowledge_health
from assistant_gateway.application.knowledge_health import (
    EXPORT_BUSY_TEXT,
    GatewayKnowledgeHealthAndExport,
)
from assistant_gateway.application.knowledge_pages import GatewayKnowledgePages
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.team_commands import (
    GatewayTeamCommandService,
    TeamServicesNoAnswer,
)
from assistant_gateway.interactive_apps import website_support
from assistant_gateway.interactive_apps.website_handlers.knowledge import (
    EXPORT_RENDER_FAILED_TEXT,
    EXPORT_UNEXPECTED_TEXT,
)
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.control_v1 import KnowledgeCommandAction
from knowledge_base.export_errors import (
    ExportCancelledError,
    ExportSizeLimitError,
    KnowledgeExportError,
    wrap_page_render_error,
)
from knowledge_base.export_offline import collect_export_bundle_from_storage
from knowledge_base.exporter import (
    ExportFormat,
    ExportOptions,
    ExportSpace,
    build_export_zip_bytes,
    render_export_files,
)
from custom_messages.records.knowledge import KnowledgeActor, PageDraft
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import DEFAULT_STALE_DAYS, OPEN_NOTES_READ_LIMIT, ActorKind
from runtime_hosting.aiohttp import start_aiohttp_site
from runtime_settings.knowledge import KnowledgeSettings
from storage.config import SqliteStorageSettings, StorageSettings
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import TEAM
from tests.test_gateway_knowledge_pages import (
    OTHER_SESSION_KEY,
    REFERENCES,
    SESSION_KEY,
    _InMemoryBlobStore,
    _References,
    _signed_in,
)
from tests.test_gateway_website_app import (
    InternalWebsiteInteractiveApp,
    _config,
    _UserTokenStatefulFakeGateway,
)
from tests.test_team_knowledge import Team

NOW_UTC = datetime(2026, 10, 10, 12, 0, 0, tzinfo=timezone.utc)


def _wire_page(
    slug: str,
    *,
    space: str = "team",
    title: str = "",
    body: str = "Body text.",
    summary: str = "",
    tags: list[str] | None = None,
    status: str = "active",
    revision: int = 1,
    created_at: str = "2026-10-01T12:00:00Z",
    updated_at: str = "2026-10-09T12:00:00Z",
    editor: dict[str, Any] | None = None,
    backlinks: list[dict[str, Any]] | None = None,
    open_notes: list[dict[str, Any]] | None = None,
    links: list[dict[str, Any]] | None = None,
    frozen_until: str = "",
) -> dict[str, Any]:
    detail: dict[str, Any] = {
        "type": "inline",
        "space": space,
        "page": slug,
        "title": title or slug.replace("-", " ").title(),
        "page_type": "reference",
        "summary": summary,
        "tags": list(tags or []),
        "status": status,
        "seen_version": str(revision),
        "created_at": created_at,
        "updated_at": updated_at,
        "content": {"type": "inline", "text": body},
        "updated_by": editor or {"kind": "person", "person": REFERENCES["user_alpha"]},
        "backlinks": list(backlinks or []),
        "open_notes": list(open_notes or []),
        "pending_contributions": [],
        "links": list(links or []),
    }
    if frozen_until:
        detail["frozen_until"] = frozen_until
    return detail


def _wire_summary(page: dict[str, Any]) -> dict[str, Any]:
    from visual_language.ask_conversation import (
        is_saved_ask_conversation_page,
        validate_ask_conversation_front_matter,
    )

    summary: dict[str, Any] = {
        "space": page["space"],
        "page": page["page"],
        "title": page["title"],
        "page_type": page["page_type"],
        "summary": page["summary"],
        "tags": page["tags"],
        "seen_version": page["seen_version"],
        "status": page["status"],
        "updated_at": page["updated_at"],
    }
    body_text = str(page.get("content", {}).get("text", "") or "")
    if is_saved_ask_conversation_page(
        space=str(page["space"]),
        body=body_text,
        tags=page["tags"],
    ):
        summary["ask_conversation"] = validate_ask_conversation_front_matter(
            body_text
        ).to_summary_dict()
    return summary


class _CountingKnowledgeTeamServices:
    """In-memory counting fake of team services for knowledge.list and knowledge.read."""

    def __init__(self, pages: list[dict[str, Any]] | None = None) -> None:
        self.pages: list[dict[str, Any]] = list(pages or [])
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self.fail_reads: dict[str, dict[str, Any]] = {}
        self.read_started: asyncio.Event | None = None
        self.read_gate: asyncio.Event | None = None
        self.read_delay_seconds: float = 0.0
        self.unavailable_after_reads: int | None = None
        self.read_attempts: int = 0
        self.list_total_override: int | None = None

    async def command(
        self,
        kind: str,
        body: dict[str, Any],
        *,
        person_ref: str,
        request_id: str,
    ) -> dict[str, Any]:
        assert body["request_id"] == request_id
        self.calls.append((kind, dict(body), person_ref))
        if kind == "knowledge.list":
            space = body.get("space", "team")
            status = body.get("status", "active")
            offset = int(body.get("offset", 0))
            limit = int(body.get("limit", 20))
            matching = [
                _wire_summary(p)
                for p in self.pages
                if p["space"] == space and p["status"] == status
            ]
            reported_total = (
                self.list_total_override
                if self.list_total_override is not None
                else len(matching)
            )
            return {
                "outcome": "ok",
                "pages": matching[offset : offset + limit],
                "total": reported_total,
            }
        if kind == "knowledge.read":
            self.read_attempts += 1
            if self.read_started is not None:
                self.read_started.set()
            if self.read_gate is not None:
                await self.read_gate.wait()
            if self.read_delay_seconds > 0:
                await asyncio.sleep(self.read_delay_seconds)
            if (
                self.unavailable_after_reads is not None
                and self.read_attempts > self.unavailable_after_reads
            ):
                raise TeamServicesNoAnswer("The team services did not answer in time.")
            slug = str(body.get("page") or "")
            space = str(body.get("space") or "team")
            if slug in self.fail_reads:
                return dict(self.fail_reads[slug])
            for page in self.pages:
                if page["space"] == space and page["page"] == slug:
                    return {"outcome": "ok", "page": page}
            return {"outcome": "not_found", "message": f"Page {space}/{slug} not found."}
        return {"outcome": "ok"}


def _build_site(
    tmp_path: Path,
    *,
    pages: list[dict[str, Any]] | None = None,
    create_alpha_session: bool = True,
    enabled: bool = True,
    team_id: str = "team-test",
) -> SimpleNamespace:
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    sessions_to_create = [(OTHER_SESSION_KEY, "user_beta")]
    if create_alpha_session:
        sessions_to_create.insert(0, (SESSION_KEY, "user_alpha"))
    for key, owner in sessions_to_create:
        store.create_session(
            session_key=key,
            conversation_id="conv_" + owner,
            manager_agent_id="manager_1",
            channel_name="website",
            user_id=owner,
            chat_id="web-chat",
            owner_canonical_user_id=owner,
        )
    team = _CountingKnowledgeTeamServices(pages)
    blobs = _InMemoryBlobStore()
    names = {"user_beta": "Beatrix", "user_gamma": "user_gamma"}
    references = _References()
    gateway.knowledge = GatewayKnowledgePages(
        team_commands=GatewayTeamCommandService(
            team_services=team, references=references, request_ids=lambda: "cmd-1"
        ),
        references=references,
        display_name=lambda pid: names.get(pid, pid),
        enabled=enabled,
        blobs=blobs,
        team_id=team_id,
    )
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    return SimpleNamespace(app=app, team=team, gateway=gateway, blobs=blobs, store=store)


@pytest.mark.asyncio
async def test_knowledge_shell_and_assets_csp_headers_and_traversal_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset_root = tmp_path / "knowledge_app"
    (asset_root / "fonts").mkdir(parents=True)
    outside_secret = tmp_path / "outside-secret.txt"
    outside_secret.write_text("TOP_SECRET_OUTSIDE", encoding="utf-8")

    index_html = (
        '<!doctype html><html><head>'
        '<link rel="stylesheet" href="/knowledge-assets/app.css">'
        '<link rel="icon" href="/knowledge-assets/favicon.ico">'
        '</head><body><div id="root"></div>'
        '<script type="module" src="/knowledge-assets/app.js"></script>'
        "</body></html>"
    )
    css_body = (
        '@font-face{font-family:KaTeX;src:url("/knowledge-assets/fonts/katex.woff2") format("woff2");}'
    )
    (asset_root / "index.html").write_text(index_html, encoding="utf-8")
    (asset_root / "app.js").write_text("console.log('knowledge');", encoding="utf-8")
    (asset_root / "app.css").write_text(css_body, encoding="utf-8")
    (asset_root / "fonts" / "katex.woff2").write_bytes(b"wOF2mockfont")
    (asset_root / "favicon.ico").write_bytes(b"\x00\x00\x01\x00")
    (asset_root / "mark.svg").write_text("<svg></svg>", encoding="utf-8")
    (asset_root / "THIRD_PARTY_LICENSES.txt").write_text("MIT License", encoding="utf-8")
    (asset_root / "secret.json").write_text('{"disallowed": true}', encoding="utf-8")
    (asset_root / "escape.js").symlink_to(outside_secret)

    monkeypatch.setattr(website_support, "KNOWLEDGE_APP_ASSET_ROOT", asset_root)
    site = _build_site(tmp_path)

    async with TestClient(TestServer(site.app.build_app())) as client:
        for route in ("/knowledge", "/knowledge/"):
            shell = await client.get(route)
            assert shell.status == 200
            assert shell.content_type == "text/html"
            assert shell.headers["Cache-Control"] == "no-store"
            assert shell.headers["Referrer-Policy"] == "no-referrer"
            assert shell.headers["X-Content-Type-Options"] == "nosniff"
            assert shell.headers["X-Frame-Options"] == "DENY"
            csp = shell.headers["Content-Security-Policy"]
            assert csp == website_support.KNOWLEDGE_CSP
            parsed_csp = {
                part.split(" ", 1)[0]: part.split(" ", 1)[1]
                for part in (segment.strip() for segment in csp.split(";"))
                if " " in part
            }
            assert parsed_csp == {
                "default-src": "'self'",
                "base-uri": "'none'",
                "connect-src": "'self'",
                "font-src": "'self'",
                "form-action": "'self'",
                "frame-src": "'none'",
                "frame-ancestors": "'none'",
                "img-src": "'self' data: blob:",
                "object-src": "'none'",
                "script-src": "'self'",
                "style-src": "'self' 'unsafe-inline'",
            }

        # Every /knowledge-assets/ URL referenced by index.html and emitted CSS loads cleanly (C14).
        shell_text = await (await client.get("/knowledge")).text()
        referenced = set(re.findall(r"/knowledge-assets/[^\"')]+", shell_text))
        for url in sorted(referenced):
            resp = await client.get(url)
            assert resp.status == 200, url
            assert resp.headers["Cache-Control"] == "no-store"
            assert resp.headers["X-Content-Type-Options"] == "nosniff"
            assert resp.headers["Cross-Origin-Resource-Policy"] == "same-origin"
            assert resp.headers["Referrer-Policy"] == "no-referrer"
            if url.endswith(".css"):
                css_refs = set(re.findall(r"/knowledge-assets/[^\"')]+", await resp.text()))
                assert "/knowledge-assets/fonts/katex.woff2" in css_refs
                for css_url in css_refs:
                    font_resp = await client.get(css_url)
                    assert font_resp.status == 200
                    assert font_resp.content_type == "font/woff2"

        # Allowed static types succeed; text assets support gzip compression (C46).
        js_gzip = await client.get(
            "/knowledge-assets/app.js", headers={"Accept-Encoding": "gzip"}
        )
        assert js_gzip.status == 200
        assert js_gzip.headers.get("Content-Encoding") == "gzip"
        assert (await js_gzip.text()) == "console.log('knowledge');"
        font_gzip = await client.get(
            "/knowledge-assets/fonts/katex.woff2", headers={"Accept-Encoding": "gzip"}
        )
        assert font_gzip.status == 200
        assert font_gzip.headers.get("Content-Encoding") is None

        # Disallowed extensions, traversal, encoded traversal, and symlinks return 404.
        assert (await client.get("/knowledge-assets/mark.svg")).content_type == "image/svg+xml"
        assert (await client.get("/knowledge-assets/THIRD_PARTY_LICENSES.txt")).status == 200

        for bad_url in (
            "/knowledge-assets/index.html",
            "/knowledge-assets/secret.json",
            "/knowledge-assets/escape.js",
            "/knowledge-assets/%2e%2e/outside-secret.txt",
            "/knowledge-assets/fonts/..%2f..%2foutside-secret.txt",
            "/knowledge-assets/fonts%5ckatex.woff2",
        ):
            bad = await client.get(bad_url)
            body_text = await bad.text()
            assert bad.status == 404, f"{bad_url} returned {bad.status}"
            assert "TOP_SECRET_OUTSIDE" not in body_text
            assert str(tmp_path) not in body_text

        # Existing /webchat?view=knowledge shell stays intact and links to /knowledge.
        webchat = await client.get("/webchat")
        webchat_html = await webchat.text()
        assert webchat.status == 200
        assert 'id="knowledge-app"' in webchat_html
        assert 'href="/knowledge"' in webchat_html

        # Symlinked or missing index.html fails closed with 503 and never leaks target contents.
        (asset_root / "index.html").unlink()
        (asset_root / "index.html").symlink_to(outside_secret)
        broken_shell = await client.get("/knowledge")
        broken_text = await broken_shell.text()
        assert broken_shell.status == 503
        assert "TOP_SECRET_OUTSIDE" not in broken_text


@pytest.mark.asyncio
async def test_standalone_startup_session_thread_bootstrap_and_auth_guards(
    tmp_path: Path,
) -> None:
    """Walk the exact browser startup sequence against real handlers (C05)."""

    site = _build_site(tmp_path, pages=[_wire_page("home")], create_alpha_session=False)

    async with TestClient(TestServer(site.app.build_app())) as client:
        # 1. Signed-out requests fail with 401.
        assert (await client.get("/api/web-chat/session")).status == 401
        assert (await client.get("/api/web-chat/knowledge/access")).status == 401
        assert (await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")).status == 401
        assert (await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")).status == 401

        # 2. Sign in, resume cookie session, check knowledge access, and bootstrap a thread when none exists.
        headers = await _signed_in(client)
        resumed = await client.get("/api/web-chat/session")
        assert resumed.status == 200
        resumed_payload = await resumed.json()
        assert resumed_payload["permission_csrf_token"] == headers["X-UA-Permission-CSRF"]

        access = await client.get("/api/web-chat/knowledge/access")
        assert access.status == 200
        assert (await access.json())["enabled"] is True

        threads_before = await client.get("/api/web-chat/sessions")
        assert threads_before.status == 200
        assert (await threads_before.json())["sessions"] == []

        created_thread = await client.post("/api/web-chat/sessions", json={}, headers=headers)
        assert created_thread.status == 201
        session_key = (await created_thread.json())["session"]["session_key"]
        assert session_key

        # 3. Own bootstrapped thread succeeds; missing key -> 400; another person's thread -> 404.
        health_ok = await client.get(f"/api/web-chat/knowledge/health?session_key={session_key}")
        assert health_ok.status == 200
        assert (await health_ok.json())["scanned_pages"] == 1
        assert (await client.get("/api/web-chat/knowledge/health")).status == 400
        assert (await client.get("/api/web-chat/knowledge/export")).status == 400
        assert (
            await client.get(f"/api/web-chat/knowledge/health?session_key={OTHER_SESSION_KEY}")
        ).status == 404
        assert (
            await client.get(f"/api/web-chat/knowledge/export?session_key={OTHER_SESSION_KEY}")
        ).status == 404

        # 4. Disabled knowledge base refuses cleanly with 503 and zero team-services commands.
        site.gateway.knowledge._enabled = False
        calls_before = len(site.team.calls)
        health_off = await client.get(f"/api/web-chat/knowledge/health?session_key={session_key}&refresh=1")
        export_off = await client.get(f"/api/web-chat/knowledge/export?session_key={session_key}")
        assert (health_off.status, export_off.status) == (503, 503)
        assert (await health_off.json())["error"]["code"] == "knowledge_off"
        assert (await export_off.json())["error"]["code"] == "knowledge_off"
        assert len(site.team.calls) == calls_before


@pytest.mark.asyncio
async def test_wiki_health_findings_single_flight_cache_partial_and_cancellation(
    tmp_path: Path,
) -> None:
    stale_ts = (NOW_UTC - timedelta(days=DEFAULT_STALE_DAYS + 15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fresh_ts = (NOW_UTC - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    future_freeze = (NOW_UTC + timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    past_freeze = (NOW_UTC - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

    home_page = _wire_page(
        "home",
        title="Home",
        body="See [[deploy-guide]] and [[missing-runbook]].",
        updated_at=fresh_ts,
        links=[
            {"written": "[[deploy-guide]]", "space": "team", "page": "deploy-guide", "exists": True},
            {"written": "[[missing-runbook]]", "space": "team", "page": "missing-runbook", "exists": False},
        ],
        backlinks=[],  # Home must never be flagged as an orphan (C08).
    )
    deploy_page = _wire_page(
        "deploy-guide",
        title="Deploy Guide",
        updated_at=stale_ts,
        frozen_until=future_freeze,
        backlinks=[_wire_summary(home_page)],
        open_notes=[
            {
                "note_id": "kb_note_1",
                "content": {"type": "inline", "text": "Update canary steps."},
                "created_at": fresh_ts,
                "created_by": {"kind": "agent", "agent_type": "KnowledgeCurator"},
            }
        ],
    )
    orphan_page = _wire_page(
        "isolated-notes",
        title="Isolated Notes",
        updated_at=fresh_ts,
        frozen_until=past_freeze,  # Expired freeze must not appear in frozen_pages.
        backlinks=[],
    )

    clock_now = [1000.0]
    site = _build_site(tmp_path, pages=[home_page, deploy_page, orphan_page])
    site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
        knowledge_provider=lambda: site.gateway.knowledge,
        now_fn=lambda: NOW_UTC,
        monotonic_fn=lambda: clock_now[0],
    )

    async with TestClient(TestServer(site.app.build_app())) as client:
        await _signed_in(client)

        # Single-flight coalescing: 3 concurrent requests run only 1 scan (1 list + 3 reads = 4 commands).
        site.team.read_started = asyncio.Event()
        site.team.read_gate = asyncio.Event()
        reqs = [
            asyncio.create_task(
                client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
            )
            for _ in range(3)
        ]
        await site.team.read_started.wait()
        await asyncio.sleep(0.02)
        site.team.read_gate.set()
        responses = await asyncio.gather(*reqs)
        site.team.read_started = None
        site.team.read_gate = None

        assert all(resp.status == 200 for resp in responses)
        first_payload = await responses[0].json()
        assert len(site.team.calls) == 4  # 1 LIST + 3 READs across all 3 concurrent callers!
        assert first_payload["stale_days"] == DEFAULT_STALE_DAYS
        assert first_payload["scanned_pages"] == 3
        assert first_payload["total_pages"] == 3
        assert first_payload["truncated"] is False
        assert first_payload["partial"] is False
        assert first_payload["counts"] == {
            "broken_links": 1,
            "orphans": 1,
            "stale_pages": 1,
            "open_notes": 1,
            "frozen_pages": 1,
        }
        assert [item["target_page"] for item in first_payload["broken_links"]] == ["missing-runbook"]
        assert [item["page"] for item in first_payload["orphans"]] == ["isolated-notes"]
        assert [item["page"] for item in first_payload["stale_pages"]] == ["deploy-guide"]
        assert [item["page"] for item in first_payload["open_notes"]] == ["deploy-guide"]
        assert first_payload["open_notes"][0]["open_note_count_capped"] is False
        assert first_payload["open_notes"][0]["open_note_count_label"] == "1"
        assert first_payload["open_notes_per_page_limit"] == OPEN_NOTES_READ_LIMIT
        assert [item["page"] for item in first_payload["frozen_pages"]] == ["deploy-guide"]

        # 60-second TTL cache serves next request with zero team-services commands.
        cached_resp = await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        cached_payload = await cached_resp.json()
        assert cached_resp.status == 200
        assert cached_payload["cached"] is True
        assert len(site.team.calls) == 4

        # refresh=1 bypasses cache; advancing monotonic clock past 60s also refreshes.
        refreshed = await client.get(
            f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}&refresh=1"
        )
        assert (await refreshed.json())["cached"] is False
        assert len(site.team.calls) == 8

        clock_now[0] += 61.0
        expired = await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        assert (await expired.json())["cached"] is False
        assert len(site.team.calls) == 12

        # Partial read failure returns partial=True, failed_reads=1, and does NOT cache the partial result.
        site.team.fail_reads["isolated-notes"] = {"outcome": "runtime_error", "message": "temporary error"}
        partial_resp = await client.get(
            f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}&refresh=1"
        )
        partial_payload = await partial_resp.json()
        assert partial_resp.status == 200
        assert partial_payload["partial"] is True
        assert partial_payload["failed_reads"] == 1
        assert partial_payload["scanned_pages"] == 2
        site.team.fail_reads.clear()
        calls_after_partial = len(site.team.calls)
        retry_resp = await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        retry_payload = await retry_resp.json()
        assert retry_payload["cached"] is False
        assert retry_payload["partial"] is False
        assert len(site.team.calls) > calls_after_partial

        # Truncation when total exceeds health_max_pages.
        site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
            knowledge_provider=lambda: site.gateway.knowledge,
            health_max_pages=2,
            now_fn=lambda: NOW_UTC,
            monotonic_fn=lambda: clock_now[0],
        )
        trunc_resp = await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        trunc_payload = await trunc_resp.json()
        assert trunc_payload["truncated"] is True
        assert trunc_payload["scanned_pages"] == 2
        assert trunc_payload["total_pages"] == 3
        assert trunc_payload["page_limit"] == 2


@pytest.mark.asyncio
async def test_client_disconnect_cancels_health_and_export_and_frees_export_slot(
    tmp_path: Path,
) -> None:
    """Closing a real HTTP connection on start_aiohttp_site stops reads and frees the export slot (C40)."""

    many_pages = [_wire_page(f"page-{i:02d}") for i in range(40)]
    site = _build_site(tmp_path / "disconnect", pages=many_pages)
    site.team.read_delay_seconds = 0.06
    site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
        knowledge_provider=lambda: site.gateway.knowledge,
        read_concurrency=2,
        max_concurrent_exports=1,
    )

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    running = await start_aiohttp_site(
        site.app.build_app(), host="127.0.0.1", port=port, access_log=None
    )
    try:
        # Obtain a real signed-in session cookie over HTTP.
        import aiohttp

        async with aiohttp.ClientSession() as http:
            login = await http.post(
                f"{running.base_url}/api/web-chat/auth",
                json={"token": "ua_user_token"},
            )
            assert login.status == 200
            cookie_val = login.cookies["ua_web_chat_session"].value

        async def _open_and_abandon(path: str) -> None:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            request_bytes = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Cookie: ua_web_chat_session={cookie_val}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(request_bytes)
            await writer.drain()
            await asyncio.sleep(0.18)
            writer.close()
            await writer.wait_closed()
            _ = reader

        # 1. Abandon Wiki Health mid-scan: remaining reads stop well short of 40 and no scan lingers.
        await _open_and_abandon(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        await asyncio.sleep(0.6)
        health_reads = [call for call in site.team.calls if call[0] == "knowledge.read"]
        assert 2 <= len(health_reads) < 20
        assert site.app.knowledge.workspace_service._inflight_health == {}

        # 2. Abandon browser export mid-scan: remaining reads stop well short of 40 and export slot frees.
        site.team.calls.clear()
        await _open_and_abandon(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
        )
        await asyncio.sleep(0.6)
        export_reads = [call for call in site.team.calls if call[0] == "knowledge.read"]
        assert 2 <= len(export_reads) < 20
        assert site.app.knowledge.workspace_service._active_exports == 0

        # 3. With max_concurrent_exports=1, a subsequent export succeeds immediately (slot was released).
        site.team.read_delay_seconds = 0.0
        async with aiohttp.ClientSession(
            cookies={"ua_web_chat_session": cookie_val}
        ) as http:
            ok_export = await http.get(
                f"{running.base_url}/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
            )
            assert ok_export.status == 200
            assert ok_export.headers["X-Knowledge-Export-Page-Count"] == "40"
    finally:
        await running.stop()


@pytest.mark.asyncio
async def test_client_disconnect_during_export_render_stops_thread_and_holds_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disconnecting after render begins signals cancel_event and holds the export slot until thread exit (C48)."""

    import aiohttp

    pages = [_wire_page(f"page-{i:02d}", body="Some body text.\n" * 20) for i in range(6)]
    site = _build_site(tmp_path / "disconnect_render", pages=pages)
    site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
        knowledge_provider=lambda: site.gateway.knowledge,
        max_concurrent_exports=2,
    )

    render_started: list[threading.Event] = [threading.Event(), threading.Event()]
    render_allow_exit = threading.Event()
    observed_cancel_events: list[threading.Event] = []
    call_lock = threading.Lock()

    def _blocking_zip(bundle, options, *, cancel_event=None):
        with call_lock:
            idx = len(observed_cancel_events)
            assert cancel_event is not None
            observed_cancel_events.append(cancel_event)
        if idx < len(render_started):
            render_started[idx].set()
            assert cancel_event.wait(timeout=3.0), "cancel_event was not set after client disconnect"
            render_allow_exit.wait(timeout=3.0)
            raise ExportCancelledError("Cancelled in test.")
        return build_export_zip_bytes(bundle, options, cancel_event=cancel_event)

    monkeypatch.setattr(knowledge_health, "build_export_zip_bytes", _blocking_zip)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    running = await start_aiohttp_site(
        site.app.build_app(), host="127.0.0.1", port=port, access_log=None
    )
    try:
        async with aiohttp.ClientSession() as http:
            login = await http.post(
                f"{running.base_url}/api/web-chat/auth",
                json={"token": "ua_user_token"},
            )
            assert login.status == 200
            cookie_val = login.cookies["ua_web_chat_session"].value

        async def _start_raw_export() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            req = (
                f"GET /api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=html&space=team HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Cookie: ua_web_chat_session={cookie_val}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(req)
            await writer.drain()
            return reader, writer

        _, w1 = await _start_raw_export()
        _, w2 = await _start_raw_export()
        await asyncio.to_thread(render_started[0].wait, 3.0)
        await asyncio.to_thread(render_started[1].wait, 3.0)
        assert render_started[0].is_set() and render_started[1].is_set()

        # Close both client connections while renders are still running in threads.
        w1.close()
        w2.close()
        await w1.wait_closed()
        await w2.wait_closed()

        # Wait until disconnect detection sets both stop flags.
        deadline = time.monotonic() + 3.0
        while not (observed_cancel_events[0].is_set() and observed_cancel_events[1].is_set()):
            assert time.monotonic() < deadline, "Disconnect did not signal export stop flags"
            await asyncio.sleep(0.05)

        # While the two abandoned render threads are still running, slots stay held and a 3rd export gets 429.
        assert site.app.knowledge.workspace_service._active_exports == 2
        async with aiohttp.ClientSession(cookies={"ua_web_chat_session": cookie_val}) as http:
            busy = await http.get(
                f"{running.base_url}/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
            )
            assert busy.status == 429

        # Once the stopped render threads finish, both slots release and a new export succeeds.
        render_allow_exit.set()
        deadline = time.monotonic() + 3.0
        while site.app.knowledge.workspace_service._active_exports != 0:
            assert time.monotonic() < deadline, "Export slots did not release after worker threads exited"
            await asyncio.sleep(0.05)

        async with aiohttp.ClientSession(cookies={"ua_web_chat_session": cookie_val}) as http:
            ok_export = await http.get(
                f"{running.base_url}/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
            )
            assert ok_export.status == 200
            assert ok_export.headers["X-Knowledge-Export-Page-Count"] == "6"
    finally:
        render_allow_exit.set()
        await running.stop()

    # Verify the real exporter honors cancel_event promptly for both Markdown and HTML.
    from knowledge_base.exporter import ExportBundle, ExportPage
    from ua_kernel.knowledge.vocabulary import KnowledgeSpace, PageStatus

    sample_pages = tuple(
        ExportPage(
            space=KnowledgeSpace.TEAM,
            slug=f"p-{i}",
            title=f"P {i}",
            page_type="reference",
            summary="",
            tags=(),
            body="Line with [[other]] link.\n" * 40,
            status=PageStatus.ACTIVE,
            revision=1,
            created_at_utc="2026-10-01T12:00:00Z",
            updated_at_utc="2026-10-09T12:00:00Z",
            updated_by="Person",
        )
        for i in range(10)
    )
    bundle = ExportBundle(
        team_id="team-test",
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=sample_pages,
    )
    preset_stop = threading.Event()
    preset_stop.set()
    for fmt in (ExportFormat.MARKDOWN, ExportFormat.HTML):
        with pytest.raises(ExportCancelledError):
            build_export_zip_bytes(bundle, ExportOptions(format=fmt), cancel_event=preset_stop)


@pytest.mark.asyncio
async def test_health_and_export_link_scans_run_off_loop_and_cache_unchanged_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wiki Health and export link scanning stay off the event loop and reuse cached Health scans (C47)."""

    long_paragraph = "This is a realistic wiki paragraph with `inline code` and details.\n\n" * 60
    many_pages = [
        _wire_page(
            f"doc-{i:03d}",
            body=f"# Doc {i}\n\n{long_paragraph}See [[missing-{i:03d}]] and [[merged-alias-{i:03d}]].\n",
            links=[
                {
                    "written": f"[[missing-{i:03d}]]",
                    "space": "team",
                    "page": f"missing-{i:03d}",
                    "exists": False,
                },
                {
                    "written": f"[[merged-alias-{i:03d}]]",
                    "space": "team",
                    "page": f"merged-alias-{i:03d}",
                    "exists": True,
                },
            ],
        )
        for i in range(200)
    ]
    site = _build_site(tmp_path / "off_loop", pages=many_pages)
    service = GatewayKnowledgeHealthAndExport(
        knowledge_provider=lambda: site.gateway.knowledge,
        health_max_pages=200,
        export_max_pages=200,
        now_fn=lambda: NOW_UTC,
    )
    ctx = GatewayRouteContextV1(
        session_key=SESSION_KEY,
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        canonical_user_id="user_alpha",
    )

    real_extract = knowledge_health.extract_wikilinks
    extract_calls = 0

    def _counting_extract(space, body):
        nonlocal extract_calls
        extract_calls += 1
        return real_extract(space, body)

    monkeypatch.setattr(knowledge_health, "extract_wikilinks", _counting_extract)

    async def _measure_max_loop_pause(coro):
        done = False
        max_pause = 0.0

        async def _heartbeat() -> None:
            nonlocal max_pause
            last = time.perf_counter()
            while not done:
                await asyncio.sleep(0.005)
                now = time.perf_counter()
                max_pause = max(max_pause, now - last)
                last = now

        # Pause GC across the measurement window so an unrelated full sweep from earlier
        # tests in the same process does not mask or distort event-loop blocking (C53).
        gc_was_enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        beat = asyncio.create_task(_heartbeat())
        try:
            result = await coro
        finally:
            done = True
            await beat
            if gc_was_enabled:
                gc.enable()
        return result, max_pause

    # Shared module-level Markdown parsers pre-compile their rule and link-address tables at import (C53, C54).
    import mdurl._decode
    import mdurl._encode

    from knowledge_base.export_html import _MD_RENDERER
    from knowledge_base.export_links import _BLOCK_PARSER

    for parser in (_BLOCK_PARSER, _MD_RENDERER):
        for ruler in (
            parser.core.ruler,
            parser.block.ruler,
            parser.inline.ruler,
            parser.inline.ruler2,
        ):
            assert ruler.__cache__ is not None
    assert mdurl._encode.encode_cache
    assert mdurl._decode.decode_cache

    # 1. Health scan over 200 ~4KB pages keeps event-loop pauses under 100 ms.
    health_report, health_pause = await _measure_max_loop_pause(
        service.health(ctx, space=ExportSpace.TEAM, refresh=True)
    )
    assert health_report["scanned_pages"] == 200
    assert health_report["counts"]["broken_links"] == 200
    assert health_pause < 0.1, f"Health scan blocked event loop for {health_pause:.3f}s"
    assert extract_calls == 200

    # 2. Refreshing Health with unchanged revisions reuses per-page link scan cache (0 new parses).
    refreshed = await service.health(ctx, space=ExportSpace.TEAM, refresh=True)
    assert refreshed["counts"]["broken_links"] == 200
    assert extract_calls == 200

    # 3. Export over 200 ~4KB pages with unresolved redirect candidates keeps event-loop pauses under 100 ms.
    export_result, export_pause = await _measure_max_loop_pause(
        service.build_export_zip(ctx, fmt=ExportFormat.MARKDOWN, space=ExportSpace.TEAM)
    )
    assert export_result.page_count == 200
    assert export_pause < 0.1, f"Export blocked event loop for {export_pause:.3f}s"


@pytest.mark.asyncio
async def test_wiki_health_fails_fast_on_transport_outage_timeout_and_zero_readable_pages(
    tmp_path: Path,
) -> None:
    """Wiki Health stops quickly on team-service outages, honors scan timeout, and refuses 0-page failures (C41)."""

    pages = [_wire_page(f"page-{i:02d}") for i in range(60)]
    site = _build_site(tmp_path / "outage", pages=pages)
    site.team.unavailable_after_reads = 10
    site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
        knowledge_provider=lambda: site.gateway.knowledge,
        read_concurrency=6,
        health_max_consecutive_unavailable=3,
    )

    async with TestClient(TestServer(site.app.build_app())) as client:
        await _signed_in(client)

        # 1. Services stop answering after 10 reads -> stops quickly and returns 503 (not 200 ok).
        outage_resp = await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        assert outage_resp.status == 503
        outage_payload = await outage_resp.json()
        assert outage_payload["status"] == "refused"
        assert "did not answer" in outage_payload["error"]["message"]
        read_calls = [call for call in site.team.calls if call[0] == "knowledge.read"]
        attempted_pages = {call[1]["page"] for call in read_calls}
        assert len(attempted_pages) <= 22
        assert site.app.knowledge.workspace_service._inflight_health == {}

        # 2. Once services recover, the next scan succeeds cleanly.
        site.team.unavailable_after_reads = None
        site.team.read_attempts = 0
        recovered = await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        assert recovered.status == 200
        assert (await recovered.json())["scanned_pages"] == 60

        # 3. Overall scan timeout cancels remaining reads and returns 503.
        site.team.calls.clear()
        site.team.read_delay_seconds = 0.05
        site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
            knowledge_provider=lambda: site.gateway.knowledge,
            read_concurrency=2,
            health_timeout_seconds=0.08,
        )
        timeout_resp = await client.get(
            f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}&refresh=1"
        )
        assert timeout_resp.status == 503
        assert "did not answer" in (await timeout_resp.json())["error"]["message"]
        timed_reads = [call for call in site.team.calls if call[0] == "knowledge.read"]
        assert len(timed_reads) < 20
        site.team.read_delay_seconds = 0.0

    # 4. When every listed page fails with a page-level refusal (0 scanned), answer 503, not ok.
    all_fail_pages = [_wire_page(f"bad-{i}") for i in range(3)]
    fail_site = _build_site(tmp_path / "all_fail", pages=all_fail_pages)
    for idx in range(3):
        fail_site.team.fail_reads[f"bad-{idx}"] = {
            "outcome": "runtime_error",
            "message": "temporary error",
        }
    async with TestClient(TestServer(fail_site.app.build_app())) as client:
        await _signed_in(client)
        all_fail_resp = await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        assert all_fail_resp.status == 503
        assert (await all_fail_resp.json())["status"] == "refused"

    # 5. A legitimately empty wiki (0 pages listed) still returns 200 ok.
    empty_site = _build_site(tmp_path / "empty", pages=[])
    async with TestClient(TestServer(empty_site.app.build_app())) as client:
        await _signed_in(client)
        empty_resp = await client.get(f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}")
        assert empty_resp.status == 200
        empty_payload = await empty_resp.json()
        assert empty_payload["scanned_pages"] == 0
        assert empty_payload["partial"] is False


@pytest.mark.asyncio
async def test_real_team_handlers_concurrent_save_reconciliation_and_incomplete_signal(
    tmp_path: Path,
) -> None:
    """A page saved mid-pagination is recovered via front-sweep; irreconcilable shifts flag incomplete (C42)."""

    team = Team(tmp_path / "team_concurrent")
    alice = KnowledgeActor(
        team_id=TEAM, kind=ActorKind.PERSON, actor_id="alice", work_person_id="alice"
    )
    for idx in range(45):
        team.service.write(
            alice,
            f"team/page-{idx:02d}",
            DraftInput(
                title=f"Page {idx:02d}",
                page_type="reference",
                summary="",
                tags=(),
                body=f"Initial body for page {idx:02d}.",
            ),
            base_revision=0,
        )

    # Intercept team.pages.run to save page-05 right after the 1st LIST batch (jumping it to offset 0).
    real_run = team.pages.run
    save_state = {"list_calls": 0, "rev": 1}

    async def _run_with_mid_list_save(context, payload):
        result = await real_run(context, payload)
        if payload.action is KnowledgeCommandAction.LIST:
            save_state["list_calls"] += 1
            if save_state["list_calls"] == 1:
                save_state["rev"] += 1
                team.service.write(
                    alice,
                    "team/page-05",
                    DraftInput(
                        title="Page 05",
                        page_type="reference",
                        summary="Updated mid-scan",
                        tags=(),
                        body=f"Updated mid-scan rev {save_state['rev']}.",
                    ),
                    base_revision=save_state["rev"] - 1,
                )
        return result

    team.pages.run = _run_with_mid_list_save  # type: ignore[method-assign]
    ctx = GatewayRouteContextV1(
        session_key="website:alice",
        channel_name="website",
        user_id="alice",
        chat_id="web-chat",
        canonical_user_id="alice",
    )
    service = GatewayKnowledgeHealthAndExport(knowledge=team.pages, now_fn=lambda: NOW_UTC)

    # Health scan recovers page-05 with zero duplicates.
    health = await service.health(ctx, space=ExportSpace.TEAM)
    assert health["scanned_pages"] == 45
    assert health["total_pages"] == 45
    assert health["truncated"] is False
    assert health["partial"] is False
    assert health["incomplete_listing"] is False
    orphan_slugs = [item["page"] for item in health["orphans"]]
    assert len(orphan_slugs) == 45
    assert len(set(orphan_slugs)) == 45
    assert "page-05" in orphan_slugs

    # Browser export also recovers page-05 with 45 distinct files and matching page_count.
    save_state["list_calls"] = 0
    exported = await service.build_export_zip(ctx, fmt=ExportFormat.MARKDOWN, space=ExportSpace.TEAM)
    assert exported.page_count == 45
    assert exported.truncated is False
    assert exported.incomplete is False
    with zipfile.ZipFile(io.BytesIO(exported.zip_bytes)) as zf:
        page_files = [name for name in zf.namelist() if name.startswith("team/") and name.endswith(".md")]
        assert len(page_files) == 45
        assert "team/page-05.md" in page_files
        assert f"Updated mid-scan rev {save_state['rev']}." in zf.read("team/page-05.md").decode("utf-8")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["incomplete"] is False
        assert manifest["page_count"] == 45

    # C49 (1): Archiving an already-listed page mid-list re-reads cleanly so page-24 is not skipped
    # and the archived page does not leak into active-only Health or export.
    def _build_fresh_team(name: str):
        fresh = Team(tmp_path / name)
        for idx in range(45):
            fresh.service.write(
                alice,
                f"team/page-{idx:02d}",
                DraftInput(
                    title=f"Page {idx:02d}",
                    page_type="reference",
                    summary="",
                    tags=(),
                    body=f"Initial body for page {idx:02d}.",
                ),
                base_revision=0,
            )
        return fresh

    arch_team = _build_fresh_team("team_concurrent_archive")
    arch_real_run = arch_team.pages.run
    arch_state = {"list_calls": 0, "done": False}

    async def _run_with_mid_list_archive(context, payload):
        result = await arch_real_run(context, payload)
        if payload.action is KnowledgeCommandAction.LIST:
            arch_state["list_calls"] += 1
            if arch_state["list_calls"] == 1 and not arch_state["done"]:
                arch_state["done"] = True
                # page-40 is in the first 20 rows (ordered newest-first).
                arch_team.service.archive(alice, "team/page-40", base_revision=1, reason="Retired.")
        return result

    arch_team.pages.run = _run_with_mid_list_archive  # type: ignore[method-assign]
    arch_service = GatewayKnowledgeHealthAndExport(knowledge=arch_team.pages, now_fn=lambda: NOW_UTC)
    arch_health = await arch_service.health(ctx, space=ExportSpace.TEAM, refresh=True)
    assert arch_health["scanned_pages"] == 44
    assert arch_health["partial"] is False
    assert arch_health["incomplete_listing"] is False
    arch_health_slugs = {item["page"] for item in arch_health["orphans"]}
    assert len(arch_health_slugs) == 44
    assert "page-24" in arch_health_slugs
    assert "page-40" not in arch_health_slugs

    # Repeat for active-only export (archiving page-39 mid-list) and include_archived export (page-38).
    arch_team2 = _build_fresh_team("team_concurrent_archive_export")
    arch2_real_run = arch_team2.pages.run
    arch2_state = {"list_calls": 0, "done": False}

    async def _run_with_mid_list_archive_export(context, payload):
        result = await arch2_real_run(context, payload)
        if payload.action is KnowledgeCommandAction.LIST and payload.status == "active":
            arch2_state["list_calls"] += 1
            if arch2_state["list_calls"] == 1 and not arch2_state["done"]:
                arch2_state["done"] = True
                arch_team2.service.archive(alice, "team/page-39", base_revision=1, reason="Retired.")
        return result

    arch_team2.pages.run = _run_with_mid_list_archive_export  # type: ignore[method-assign]
    arch2_service = GatewayKnowledgeHealthAndExport(knowledge=arch_team2.pages, now_fn=lambda: NOW_UTC)
    arch_exp = await arch2_service.build_export_zip(ctx, fmt=ExportFormat.MARKDOWN, space=ExportSpace.TEAM)
    assert arch_exp.page_count == 44
    assert arch_exp.incomplete is False
    with zipfile.ZipFile(io.BytesIO(arch_exp.zip_bytes)) as zf:
        exp_files = {name for name in zf.namelist() if name.startswith("team/") and name.endswith(".md")}
    assert len(exp_files) == 44
    assert "team/page-24.md" in exp_files
    assert "team/page-39.md" not in exp_files

    # C49 (2): Simultaneous save of an unlisted page and archive of a listed page in the same gap.
    combo_team = _build_fresh_team("team_concurrent_save_and_archive")
    combo_real_run = combo_team.pages.run
    combo_state = {"list_calls": 0, "done": False}

    async def _run_with_save_and_archive(context, payload):
        result = await combo_real_run(context, payload)
        if payload.action is KnowledgeCommandAction.LIST and payload.status == "active":
            combo_state["list_calls"] += 1
            if combo_state["list_calls"] == 1 and not combo_state["done"]:
                combo_state["done"] = True
                combo_team.service.archive(alice, "team/page-40", base_revision=1, reason="Retired.")
                combo_team.service.write(
                    alice,
                    "team/page-05",
                    DraftInput(
                        title="Page 05",
                        page_type="reference",
                        summary="Saved alongside archive",
                        tags=(),
                        body="Saved alongside archive.",
                    ),
                    base_revision=1,
                )
        return result

    combo_team.pages.run = _run_with_save_and_archive  # type: ignore[method-assign]
    combo_service = GatewayKnowledgeHealthAndExport(knowledge=combo_team.pages, now_fn=lambda: NOW_UTC)
    combo_exp = await combo_service.build_export_zip(
        ctx, fmt=ExportFormat.MARKDOWN, space=ExportSpace.TEAM, include_archived=True
    )
    assert combo_exp.page_count == 45
    assert combo_exp.incomplete is False
    with zipfile.ZipFile(io.BytesIO(combo_exp.zip_bytes)) as zf:
        combo_names = set(zf.namelist())
        assert "team/page-05.md" in combo_names
        assert "team/page-24.md" in combo_names
        assert "archived/team/page-40.md" in combo_names
        assert "team/page-40.md" not in combo_names
        assert "Saved alongside archive." in zf.read("team/page-05.md").decode("utf-8")

    # C49 (2) active-only Health: simultaneous save + archive recovers both saved page-05 and page-24.
    combo_health_team = _build_fresh_team("team_concurrent_save_and_archive_health")
    combo_health_real_run = combo_health_team.pages.run
    combo_health_state = {"list_calls": 0, "done": False}

    async def _run_health_with_save_and_archive(context, payload):
        result = await combo_health_real_run(context, payload)
        if payload.action is KnowledgeCommandAction.LIST:
            combo_health_state["list_calls"] += 1
            if combo_health_state["list_calls"] == 1 and not combo_health_state["done"]:
                combo_health_state["done"] = True
                combo_health_team.service.archive(alice, "team/page-40", base_revision=1, reason="Retired.")
                combo_health_team.service.write(
                    alice,
                    "team/page-05",
                    DraftInput(
                        title="Page 05",
                        page_type="reference",
                        summary="Saved alongside archive",
                        tags=(),
                        body="Saved alongside archive.",
                    ),
                    base_revision=1,
                )
        return result

    combo_health_team.pages.run = _run_health_with_save_and_archive  # type: ignore[method-assign]
    combo_health_svc = GatewayKnowledgeHealthAndExport(
        knowledge=combo_health_team.pages, now_fn=lambda: NOW_UTC
    )
    combo_health = await combo_health_svc.health(ctx, space=ExportSpace.TEAM, refresh=True)
    assert combo_health["scanned_pages"] == 44
    assert combo_health["partial"] is False
    assert combo_health["incomplete_listing"] is False
    combo_health_slugs = {item["page"] for item in combo_health["orphans"]}
    assert "page-05" in combo_health_slugs
    assert "page-24" in combo_health_slugs
    assert "page-40" not in combo_health_slugs

    # C51: archive page-40 after 1st LIST, save page-10 after 3rd LIST, save page-24 after 4th LIST.
    # The merged list must not count the archived page-40 toward the 44 active total and skip page-24.
    for run_kind in ("health", "export", "export_incomplete"):
        c51_team = _build_fresh_team(f"team_c51_{run_kind}")
        c51_real_run = c51_team.pages.run
        c51_state = {"list_calls": 0}

        async def _run_c51(
            context, payload, _team=c51_team, _real=c51_real_run, _st=c51_state, _kind=run_kind
        ):
            result = await _real(context, payload)
            if payload.action is KnowledgeCommandAction.LIST and payload.status == "active":
                _st["list_calls"] += 1
                if _st["list_calls"] == 1:
                    _team.service.archive(alice, "team/page-40", base_revision=1, reason="Retired.")
                elif _st["list_calls"] == 3:
                    _team.service.write(
                        alice,
                        "team/page-10",
                        DraftInput(
                            title="Page 10",
                            page_type="reference",
                            summary="Saved after 3rd list",
                            tags=(),
                            body="Saved after 3rd list.",
                        ),
                        base_revision=1,
                    )
                elif _st["list_calls"] == 4:
                    _team.service.write(
                        alice,
                        "team/page-24",
                        DraftInput(
                            title="Page 24",
                            page_type="reference",
                            summary="Saved mid pass 2",
                            tags=(),
                            body="Saved mid pass 2.",
                        ),
                        base_revision=1,
                    )
                elif _st["list_calls"] == 7 and _kind == "export_incomplete":
                    # Save an unlisted page below offset 20 during the final pass so no pass is clean.
                    _team.service.write(
                        alice,
                        "team/page-01",
                        DraftInput(
                            title="Page 01",
                            page_type="reference",
                            summary="Saved mid pass 3",
                            tags=(),
                            body="Saved mid pass 3.",
                        ),
                        base_revision=1,
                    )
            return result

        c51_team.pages.run = _run_c51  # type: ignore[method-assign]
        c51_svc = GatewayKnowledgeHealthAndExport(knowledge=c51_team.pages, now_fn=lambda: NOW_UTC)
        if run_kind == "health":
            c51_health = await c51_svc.health(ctx, space=ExportSpace.TEAM, refresh=True)
            assert c51_health["scanned_pages"] == 44
            assert c51_health["total_pages"] == 44
            assert c51_health["partial"] is False
            assert c51_health["incomplete_listing"] is False
            c51_slugs = {item["page"] for item in c51_health["orphans"]}
            assert "page-24" in c51_slugs
            assert "page-40" not in c51_slugs
        elif run_kind == "export":
            c51_exp = await c51_svc.build_export_zip(
                ctx, fmt=ExportFormat.MARKDOWN, space=ExportSpace.TEAM
            )
            assert c51_exp.page_count == 44
            assert c51_exp.incomplete is False
            with zipfile.ZipFile(io.BytesIO(c51_exp.zip_bytes)) as zf:
                names = {n for n in zf.namelist() if n.startswith("team/") and n.endswith(".md")}
                assert len(names) == 44
                assert "team/page-24.md" in names
                assert "team/page-40.md" not in names
        else:
            c51_inc = await c51_svc.build_export_zip(
                ctx, fmt=ExportFormat.MARKDOWN, space=ExportSpace.TEAM
            )
            assert c51_inc.incomplete is True
            with zipfile.ZipFile(io.BytesIO(c51_inc.zip_bytes)) as zf:
                assert json.loads(zf.read("manifest.json").decode("utf-8"))["incomplete"] is True

    # C49 post-read filter: a page archived between listing and reading is dropped from active-only export.
    post_team = _build_fresh_team("team_post_list_archive")
    post_real_run = post_team.pages.run
    post_state = {"archived": False}

    async def _run_with_post_list_archive(context, payload):
        if payload.action is KnowledgeCommandAction.READ and not post_state["archived"]:
            post_state["archived"] = True
            post_team.service.archive(alice, "team/page-44", base_revision=1, reason="Archived before read.")
        return await post_real_run(context, payload)

    post_team.pages.run = _run_with_post_list_archive  # type: ignore[method-assign]
    post_service = GatewayKnowledgeHealthAndExport(knowledge=post_team.pages, now_fn=lambda: NOW_UTC)
    post_exp = await post_service.build_export_zip(ctx, fmt=ExportFormat.MARKDOWN, space=ExportSpace.TEAM)
    assert post_exp.page_count == 44
    with zipfile.ZipFile(io.BytesIO(post_exp.zip_bytes)) as zf:
        assert "team/page-44.md" not in zf.namelist()

    # Irreconcilable total mismatch flags incomplete in headers, manifest, README, HTML banner, and Health.
    mismatch_site = _build_site(
        tmp_path / "mismatch",
        pages=[_wire_page(f"doc-{i:02d}") for i in range(25)],
    )
    mismatch_site.team.list_total_override = 27  # Server claims 27 exist, only 25 distinct pages returned.
    async with TestClient(TestServer(mismatch_site.app.build_app())) as client:
        await _signed_in(client)
        exp_md = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
        )
        assert exp_md.status == 200
        assert exp_md.headers["X-Knowledge-Export-Incomplete"] == "true"
        assert exp_md.headers["X-Knowledge-Export-Page-Count"] == "25"
        with zipfile.ZipFile(io.BytesIO(await exp_md.read())) as zf:
            m = json.loads(zf.read("manifest.json").decode("utf-8"))
            readme = zf.read("README.md").decode("utf-8")
        assert m["incomplete"] is True
        assert m["page_count"] == 25
        assert "page list changed" in readme

        exp_html = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=html&space=team"
        )
        assert exp_html.status == 200
        with zipfile.ZipFile(io.BytesIO(await exp_html.read())) as zf:
            assert "page list changed" in zf.read("index.html").decode("utf-8")

        health_mismatch = await client.get(
            f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}"
        )
        health_body = await health_mismatch.json()
        assert health_mismatch.status == 200
        assert health_body["partial"] is True
        assert health_body["incomplete_listing"] is True


@pytest.mark.asyncio
async def test_real_team_handlers_merged_redirects_notes_cap_and_code_wikilinks(
    tmp_path: Path,
) -> None:
    """Verify merged-page redirect parity, >5 open notes disclosure, and non-code Health link filtering (C43, C44)."""

    db_path = tmp_path / "real_team.db"
    storage_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    team = Team(tmp_path / "real_team", storage=storage_settings)
    alice = KnowledgeActor(
        team_id=TEAM, kind=ActorKind.PERSON, actor_id="alice", work_person_id="alice"
    )
    curator = KnowledgeActor(
        team_id=TEAM, kind=ActorKind.SYSTEM, actor_id="curator", agent_type="KnowledgeCurator"
    )

    ci = team.service.write(
        alice,
        "team/ci-pipeline",
        DraftInput(title="CI Pipeline", page_type="reference", summary="", tags=(), body="Build and test."),
        base_revision=0,
    )
    old_ci = team.service.write(
        alice,
        "team/old-ci-notes",
        DraftInput(title="Old CI Notes", page_type="reference", summary="", tags=(), body="Legacy steps."),
        base_revision=0,
    )
    team.service.merge(
        curator,
        "team/old-ci-notes",
        "team/ci-pipeline",
        DraftInput(
            title="CI Pipeline",
            page_type="reference",
            summary="",
            tags=(),
            body="Build and test.\n\nLegacy steps merged in.",
        ),
        base_revision=ci.page.revision,
        source_revision=old_ci.page.revision,
    )
    team.service.write(
        alice,
        "team/handbook",
        DraftInput(
            title="Handbook",
            page_type="reference",
            summary="",
            tags=(),
            body=(
                "Follow [[Old CI notes|the old notes]] for builds.\n\n"
                "Example syntax: `[[in-inline-code]]`.\n\n"
                "```bash\n"
                "if [[ -f x ]]; then echo [[in-fence]]; fi\n"
                "```\n\n"
                "Still missing: [[real-missing-page]].\n"
            ),
        ),
        base_revision=0,
    )
    team.service.write(
        alice,
        "team/noisy-page",
        DraftInput(title="Noisy Page", page_type="reference", summary="", tags=(), body="Many notes."),
        base_revision=0,
    )
    for idx in range(8):
        team.service.add_note(alice, "team/noisy-page", f"Open note #{idx + 1}")

    ctx = GatewayRouteContextV1(
        session_key="website:alice",
        channel_name="website",
        user_id="alice",
        chat_id="web-chat",
        canonical_user_id="alice",
    )
    service = GatewayKnowledgeHealthAndExport(knowledge=team.pages, now_fn=lambda: NOW_UTC)

    # 1. Offline vs browser Markdown & HTML export: merged-page redirect works identically in both.
    offline_bundle = collect_export_bundle_from_storage(
        storage_settings,
        team_id=TEAM,
        space=ExportSpace.TEAM,
        include_notes=True,
        exported_at_utc="2026-10-10T12:00:00Z",
    )
    offline_md = render_export_files(offline_bundle, ExportOptions(format=ExportFormat.MARKDOWN))
    offline_html = render_export_files(offline_bundle, ExportOptions(format=ExportFormat.HTML))

    browser_md = await service.build_export_zip(ctx, fmt=ExportFormat.MARKDOWN, space=ExportSpace.TEAM)
    browser_html = await service.build_export_zip(ctx, fmt=ExportFormat.HTML, space=ExportSpace.TEAM)

    with zipfile.ZipFile(io.BytesIO(browser_md.zip_bytes)) as zf:
        gw_handbook_md = zf.read("team/handbook.md").decode("utf-8")
        gw_noisy_md = zf.read("team/noisy-page.md").decode("utf-8")
        gw_manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        gw_readme = zf.read("README.md").decode("utf-8")
    assert "[[team/ci-pipeline|the old notes]]" in gw_handbook_md
    assert "[[team/ci-pipeline|the old notes]]" in offline_md["team/handbook.md"].decode("utf-8")
    # Offline has all 8 open notes; browser has 5 and honestly discloses the 5-note ceiling.
    assert offline_md["team/noisy-page.md"].decode("utf-8").count("Open note #") == 8
    assert gw_noisy_md.count("Open note #") == OPEN_NOTES_READ_LIMIT
    assert gw_manifest["notes_per_page_limit"] == OPEN_NOTES_READ_LIMIT
    assert f"up to the {OPEN_NOTES_READ_LIMIT} newest open notes per page" in gw_readme

    with zipfile.ZipFile(io.BytesIO(browser_html.zip_bytes)) as zf:
        gw_handbook_html = zf.read("pages/team/handbook.html").decode("utf-8")
        gw_index_html = zf.read("index.html").decode("utf-8")
    assert 'href="ci-pipeline.html">the old notes</a>' in gw_handbook_html
    assert 'href="ci-pipeline.html">the old notes</a>' in offline_html["pages/team/handbook.html"].decode("utf-8")
    assert f"up to the {OPEN_NOTES_READ_LIMIT} newest open notes per page" in gw_index_html

    # 2. Wiki Health ignores wikilinks in inline code and fenced blocks (C44) and marks 5+ open notes (C43).
    health = await service.health(ctx, space=ExportSpace.TEAM)
    assert [item["target_page"] for item in health["broken_links"]] == ["real-missing-page"]
    assert health["open_notes_per_page_limit"] == OPEN_NOTES_READ_LIMIT
    noisy_entry = next(item for item in health["open_notes"] if item["page"] == "noisy-page")
    assert noisy_entry["open_note_count"] == OPEN_NOTES_READ_LIMIT
    assert noisy_entry["open_note_count_capped"] is True
    assert noisy_entry["open_note_count_label"] == f"{OPEN_NOTES_READ_LIMIT} or more"


@pytest.mark.asyncio
async def test_gateway_export_zip_parity_truncation_concurrency_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # 1. Build identical data in an offline SQLite repo and in the gateway fake to prove attribution parity (C08).
    db_path = tmp_path / "offline.db"
    storage_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    repo = create_knowledge_repository(storage_settings)
    svc = KnowledgeService(repo, settings=KnowledgeSettings(enabled=True), clock=lambda: NOW_UTC)
    person_actor = KnowledgeActor(
        team_id="team-test", kind=ActorKind.PERSON, actor_id="user_alpha", work_person_id="user_alpha"
    )
    other_person = KnowledgeActor(
        team_id="team-test", kind=ActorKind.PERSON, actor_id="user_beta", work_person_id="user_beta"
    )
    agent_actor = KnowledgeActor(
        team_id="team-test", kind=ActorKind.AGENT, actor_id="lead_1", agent_type="TeamLead"
    )
    svc.write(
        person_actor,
        "team/roadmap",
        PageDraft(
            title="Roadmap",
            page_type="reference",
            summary="Q4 plan",
            tags=("planning",),
            body="See [[deploy-guide]].",
            topic_path="",
        ),
    )
    svc.add_note(other_person, "team/roadmap", "Check milestones.")
    svc.write(
        agent_actor,
        "team/deploy-guide",
        PageDraft(
            title="Deploy Guide",
            page_type="reference",
            summary="Steps",
            tags=("ops",),
            body="Run checks.",
            topic_path="",
        ),
    )
    offline_bundle = collect_export_bundle_from_storage(
        storage_settings,
        team_id="team-test",
        space=ExportSpace.TEAM,
        include_notes=True,
        exported_at_utc="2026-10-10T12:00:00Z",
    )
    offline_files = render_export_files(offline_bundle, ExportOptions(format=ExportFormat.MARKDOWN))

    wire_pages = [
        _wire_page(
            "roadmap",
            title="Roadmap",
            summary="Q4 plan",
            tags=["planning"],
            body="See [[deploy-guide]].",
            created_at="2026-10-10T12:00:00.000000Z",
            updated_at="2026-10-10T12:00:00.000000Z",
            editor={"kind": "person", "person": REFERENCES["user_alpha"]},  # Gateway UI label = "You"
            open_notes=[
                {
                    "note_id": "kb_note_1",
                    "content": {"type": "inline", "text": "Check milestones."},
                    "created_at": "2026-10-10T12:00:00.000000Z",
                    "created_by": {"kind": "person", "person": REFERENCES["user_beta"]},  # Gateway UI label = "Beatrix"
                }
            ],
        ),
        _wire_page(
            "deploy-guide",
            title="Deploy Guide",
            summary="Steps",
            tags=["ops"],
            body="Run checks.",
            created_at="2026-10-10T12:00:00.000000Z",
            updated_at="2026-10-10T12:00:00.000000Z",
            editor={"kind": "agent", "agent_type": "TeamLead"},
        ),
    ]
    site = _build_site(tmp_path / "gw", pages=wire_pages, team_id="team-test")
    site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
        knowledge_provider=lambda: site.gateway.knowledge,
        now_fn=lambda: NOW_UTC,
    )

    async with TestClient(TestServer(site.app.build_app())) as client:
        await _signed_in(client)

        # Markdown ZIP download + security/export headers + parity with offline export.
        md_resp = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
        )
        assert md_resp.status == 200
        assert md_resp.content_type == "application/zip"
        assert "attachment;" in md_resp.headers["Content-Disposition"]
        assert "knowledge-team-markdown.zip" in md_resp.headers["Content-Disposition"]
        assert md_resp.headers["Cache-Control"] == "no-store"
        assert md_resp.headers["X-Content-Type-Options"] == "nosniff"
        assert md_resp.headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert md_resp.headers["Referrer-Policy"] == "no-referrer"
        assert md_resp.headers["X-Knowledge-Export-Page-Count"] == "2"
        assert md_resp.headers["X-Knowledge-Export-Truncated"] == "false"

        with zipfile.ZipFile(io.BytesIO(await md_resp.read())) as zf:
            gw_roadmap = zf.read("team/roadmap.md").decode("utf-8")
            gw_deploy = zf.read("team/deploy-guide.md").decode("utf-8")
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert gw_roadmap == offline_files["team/roadmap.md"].decode("utf-8")
        assert gw_deploy == offline_files["team/deploy-guide.md"].decode("utf-8")
        assert "updated_by: Person" in gw_roadmap
        assert "- **Person**" in gw_roadmap
        assert "updated_by: TeamLead" in gw_deploy
        for forbidden in ("You", "Beatrix", "user_alpha", "user_beta", REFERENCES["user_alpha"]):
            assert forbidden not in gw_roadmap
            assert forbidden not in gw_deploy
        assert manifest["include_history"] is False
        assert manifest["truncated"] is False

        # Static HTML ZIP download works too.
        html_resp = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=html&space=team"
        )
        assert html_resp.status == 200
        with zipfile.ZipFile(io.BytesIO(await html_resp.read())) as zf:
            names = set(zf.namelist())
            assert {"index.html", "manifest.json", "assets/wiki.css", "assets/wiki.js", "pages/team/roadmap.html"} <= names

        # include_history=1 is refused clearly in Phase 1 browser export (C07).
        hist_resp = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&include_history=1"
        )
        assert hist_resp.status == 400
        assert "assistant_cli knowledge export" in (await hist_resp.json())["error"]["message"]

        # Truncated export signals truncation in headers, manifest.json, and README.md (C08).
        site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
            knowledge_provider=lambda: site.gateway.knowledge,
            export_max_pages=1,
            now_fn=lambda: NOW_UTC,
        )
        trunc_resp = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
        )
        assert trunc_resp.status == 200
        assert trunc_resp.headers["X-Knowledge-Export-Truncated"] == "true"
        assert trunc_resp.headers["X-Knowledge-Export-Page-Count"] == "1"
        assert trunc_resp.headers["X-Knowledge-Export-Page-Limit"] == "1"
        assert trunc_resp.headers["X-Knowledge-Export-Total-Available"] == "2"
        with zipfile.ZipFile(io.BytesIO(await trunc_resp.read())) as zf:
            trunc_manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            trunc_readme = zf.read("README.md").decode("utf-8")
        assert trunc_manifest["truncated"] is True
        assert trunc_manifest["total_available_pages"] == 2
        assert "cut short" in trunc_readme

        # Concurrency cap: 3rd concurrent export receives 429 without issuing commands (C07).
        site.app.knowledge.workspace_service = GatewayKnowledgeHealthAndExport(
            knowledge_provider=lambda: site.gateway.knowledge,
            max_concurrent_exports=2,
            now_fn=lambda: NOW_UTC,
        )
        site.team.read_started = asyncio.Event()
        site.team.read_gate = asyncio.Event()
        t1 = asyncio.create_task(
            client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        )
        t2 = asyncio.create_task(
            client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        )
        await site.team.read_started.wait()
        await asyncio.sleep(0.02)
        calls_before_busy = len(site.team.calls)
        busy = await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        assert busy.status == 429
        assert busy.headers["Retry-After"] == "5"
        assert (await busy.json())["error"]["message"] == EXPORT_BUSY_TEXT
        assert len(site.team.calls) == calls_before_busy
        site.team.read_gate.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert (r1.status, r2.status) == (200, 200)
        site.team.read_started = None
        site.team.read_gate = None

        # Error handling: browser-friendly 413, safe 422 without raw error text, and generic 500 (C39, C45).
        async def _raise_size(*_a, **_kw):
            raise ExportSizeLimitError(
                50 * 1024 * 1024,
                "Export exceeds maximum uncompressed size limit (52428800 bytes, ~50 MiB). "
                "Raise the limit with --max-size-mb (offline CLI) or omit --include-history.",
            )

        async def _raise_page_render(*_a, **_kw):
            raise wrap_page_render_error(
                "team/roadmap",
                ValueError("RAW_INTERNAL_RENDER_FAILURE_SECRET"),
                logger=logging.getLogger("test.export"),
                event="test_render_failed",
            )

        async def _raise_generic_export(*_a, **_kw):
            raise KnowledgeExportError("RAW_INTERNAL_EXPORTER_DETAIL")

        async def _raise_unknown(*_a, **_kw):
            raise RuntimeError("INTERNAL_SECRET_TRACEBACK_DETAIL /var/private/db")

        monkeypatch.setattr(site.app.knowledge.workspace_service, "build_export_zip", _raise_size)
        resp_413 = await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        msg_413 = (await resp_413.json())["error"]["message"]
        assert resp_413.status == 413
        assert "50 MiB" in msg_413
        assert "Export one space" in msg_413
        assert "--max-size-mb" not in msg_413
        assert "--include-history" not in msg_413

        monkeypatch.setattr(site.app.knowledge.workspace_service, "build_export_zip", _raise_page_render)
        resp_422_page = await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        msg_422_page = (await resp_422_page.json())["error"]["message"]
        assert resp_422_page.status == 422
        assert "team/roadmap" in msg_422_page
        assert "RAW_INTERNAL_RENDER_FAILURE_SECRET" not in msg_422_page

        monkeypatch.setattr(site.app.knowledge.workspace_service, "build_export_zip", _raise_generic_export)
        resp_422_generic = await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        msg_422_generic = (await resp_422_generic.json())["error"]["message"]
        assert resp_422_generic.status == 422
        assert msg_422_generic == EXPORT_RENDER_FAILED_TEXT
        assert "RAW_INTERNAL_EXPORTER_DETAIL" not in msg_422_generic

        monkeypatch.setattr(site.app.knowledge.workspace_service, "build_export_zip", _raise_unknown)
        with caplog.at_level("ERROR", logger="assistant_gateway.interactive_apps.website_handlers.knowledge"):
            resp_500 = await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        body_500 = await resp_500.json()
        assert resp_500.status == 500
        assert body_500["error"]["message"] == EXPORT_UNEXPECTED_TEXT
        assert "INTERNAL_SECRET_TRACEBACK_DETAIL" not in json.dumps(body_500)
        assert "web_knowledge_export_unexpected_error" in caplog.text


@pytest.mark.asyncio
async def test_wiki_health_caps_findings_and_bounds_link_cache_targets(tmp_path: Path) -> None:
    """Wiki Health caps returned findings while preserving full counts and bounds link-cache targets (C52)."""

    dead_count = 2_500
    body = " ".join(f"[[missing-{idx:04d}]]" for idx in range(dead_count))
    wire_links = [
        {
            "written": f"missing-{idx:04d}",
            "space": "team",
            "page": f"missing-{idx:04d}",
            "exists": False,
        }
        for idx in range(dead_count)
    ]
    huge_page = _wire_page("link-farm", body=body, links=wire_links)
    small_pages = [
        _wire_page(
            f"small-{p:02d}",
            body=" ".join(f"[[dead-{p:02d}-{j:02d}]]" for j in range(15)),
            links=[
                {
                    "written": f"dead-{p:02d}-{j:02d}",
                    "space": "team",
                    "page": f"dead-{p:02d}-{j:02d}",
                    "exists": False,
                }
                for j in range(15)
            ],
        )
        for p in range(4)
    ]
    site = _build_site(tmp_path / "findings_cap", pages=[huge_page, *small_pages])
    service = GatewayKnowledgeHealthAndExport(
        knowledge_provider=lambda: site.gateway.knowledge,
        link_cache_max_targets=40,
        link_cache_max_targets_per_page=2_000,
        now_fn=lambda: NOW_UTC,
    )
    ctx = GatewayRouteContextV1(
        session_key=SESSION_KEY,
        channel_name="website",
        user_id="user_alpha",
        chat_id="web-chat",
        canonical_user_id="user_alpha",
    )

    report = await service.health(ctx, space=ExportSpace.TEAM, refresh=True)
    expected_total = dead_count + 4 * 15
    assert report["findings_limit"] == knowledge_health.HEALTH_MAX_FINDINGS_PER_CATEGORY
    assert report["counts"]["broken_links"] == expected_total
    assert len(report["broken_links"]) == knowledge_health.HEALTH_MAX_FINDINGS_PER_CATEGORY
    assert report["findings_truncated"]["broken_links"] is True
    assert report["findings_truncated"]["orphans"] is False
    # Findings are sorted deterministically by (source_space, source_page, target_space, target_page).
    assert report["broken_links"][0]["source_page"] == "link-farm"
    assert report["broken_links"][0]["target_page"] == "missing-0000"
    assert report["broken_links"][-1]["target_page"] == "missing-0999"

    # Huge page (> link_cache_max_targets_per_page) is skipped, and smaller pages evict oldest to stay <= 40.
    cached_slugs = {key[2] for key in service._link_scan_cache}
    assert "link-farm" not in cached_slugs
    assert service._link_scan_cached_targets <= 40
    assert service._link_scan_cached_targets == sum(len(v) for v in service._link_scan_cache.values())
    assert len(service._link_scan_cache) == 2  # 2 * 15 = 30 <= 40 (3 * 15 = 45 would exceed 40)


@pytest.mark.asyncio
async def test_committed_knowledge_bundle_served_by_gateway_and_licenses_complete(
    tmp_path: Path,
) -> None:
    """Verify the real committed `/knowledge` bundle serves cleanly through gateway routes (C12, C14, C75, C84)."""

    from scripts.check_knowledge_bundle import REPO_ROOT, verify_knowledge_bundle

    # 1. Freshness manifest matches current knowledge_ui source + lockfile and committed bundle (C12).
    assert verify_knowledge_bundle(REPO_ROOT) == []

    bundle_root = website_support.KNOWLEDGE_APP_ASSET_ROOT
    assert (bundle_root / "index.html").is_file()
    assert (bundle_root / "THIRD_PARTY_LICENSES.txt").is_file()

    site = _build_site(tmp_path / "real_bundle")
    async with TestClient(TestServer(site.app.build_app())) as client:
        shell = await client.get("/knowledge")
        assert shell.status == 200
        assert shell.content_type == "text/html"
        assert shell.headers["Cache-Control"] == "no-store"
        assert shell.headers["Content-Security-Policy"] == website_support.KNOWLEDGE_CSP
        shell_html = await shell.text()
        # C75.3: Mermaid stays strictly lazy-loaded (not preloaded by index.html).
        assert "mermaid-vendor.js" not in shell_html

        # C14: Every /knowledge-assets/ URL referenced by index.html and emitted CSS loads cleanly.
        html_refs = sorted(set(re.findall(r"/knowledge-assets/[^\"')]+", shell_html)))
        assert html_refs, "Expected /knowledge-assets/ references in built index.html"
        css_urls = [u for u in html_refs if u.endswith(".css")]
        assert css_urls, "Expected emitted CSS asset in built index.html"
        for url in html_refs:
            resp = await client.get(url)
            assert resp.status == 200, f"Failed to load {url}: status={resp.status}"
            assert resp.headers["Cache-Control"] == "no-store"
            assert resp.headers["X-Content-Type-Options"] == "nosniff"
            if url.endswith(".css"):
                css_text = await resp.text()
                # C75.1: Zero legacy .woff/.ttf URLs remain in the emitted stylesheet.
                assert not re.search(
                    r"url\([^)]*\.(?:woff|ttf)(?:[?#][^)]*)?\)", css_text, re.IGNORECASE
                )
                font_refs = sorted(
                    set(re.findall(r"/knowledge-assets/[^\"')]+\.woff2", css_text))
                )
                katex_fonts = [u for u in font_refs if "/KaTeX_" in u]
                vl_fonts = [u for u in font_refs if "/KaTeX_" not in u]
                assert len(katex_fonts) == 20, f"Expected 20 KaTeX woff2 fonts, found {len(katex_fonts)}"
                assert len(vl_fonts) == 10, f"Expected 10 visual-language woff2 fonts, found {len(vl_fonts)}"
                for font_url in font_refs:
                    font_resp = await client.get(font_url)
                    assert font_resp.status == 200, font_url
                    assert font_resp.content_type == "font/woff2"

        # C14: Every committed file under knowledge_app/ (except index.html) passes the allowlist.
        expected_mime = {
            ".js": "application/javascript",
            ".css": "text/css",
            ".woff2": "font/woff2",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".ico": "image/x-icon",
            ".txt": "text/plain",
        }
        bundle_files = sorted(p for p in bundle_root.rglob("*") if p.is_file())
        assert any(p.name == "mermaid-vendor.js" for p in bundle_files)
        for file_path in bundle_files:
            rel = file_path.relative_to(bundle_root).as_posix()
            if rel == "index.html":
                continue
            resp = await client.get(f"/knowledge-assets/{rel}")
            assert resp.status == 200, f"Bundle file rejected by /knowledge-assets/: {rel}"
            assert resp.content_type == expected_mime[file_path.suffix.lower()], rel

        # C75.2, C84: THIRD_PARTY_LICENSES.txt includes full license text for every bundled package.
        licenses_resp = await client.get("/knowledge-assets/THIRD_PARTY_LICENSES.txt")
        assert licenses_resp.status == 200
        licenses_text = await licenses_resp.text()
        entries = re.findall(r"^([^\n]+ \d[^\n]* \([^\n]+\))\n-+\n", licenses_text, re.MULTILINE)
        assert len(entries) >= 50, f"Expected >= 50 bundled license entries, got {len(entries)}"
        single_line_entries = re.findall(
            r"^([^\n]+)\n-+\nLicense: [^\n]+(?:\n\n|\Z)", licenses_text, re.MULTILINE
        )
        assert single_line_entries == [], (
            f"Bundled packages missing license text in THIRD_PARTY_LICENSES.txt: {single_line_entries}"
        )
        assert "SIL OPEN FONT LICENSE" in licenses_text.upper()
        for font_family in ("Inter", "Fraunces", "Newsreader", "JetBrains Mono", "Instrument Serif", "Space Grotesk"):
            assert font_family in licenses_text, f"Missing {font_family} license notice in THIRD_PARTY_LICENSES.txt"


def test_knowledge_browser_fixture_enforces_slugify_session_csrf_and_export_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The browser-probe fixture matches gateway rules for slugification, session_key, CSRF, export errors, and history (C101)."""

    from urllib import error as urllib_error, request as urllib_request

    from tests import knowledge_browser_fixture, web_chat_browser_fixture

    httpd, thread = knowledge_browser_fixture.start_knowledge_fixture()
    base = f"http://127.0.0.1:{httpd.server_port}"
    cookie = f"{web_chat_browser_fixture.WEB_CHAT_SESSION_COOKIE}={web_chat_browser_fixture.WEB_CHAT_PREVIEW_SESSION}"
    csrf = web_chat_browser_fixture.WEB_CHAT_PREVIEW_CSRF_TOKEN
    sk = web_chat_browser_fixture.WEB_CHAT_PREVIEW_SESSION_KEY

    def _req(
        path: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, bytes]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req_headers = {"Cookie": cookie, **(headers or {})}
        if data is not None:
            req_headers.setdefault("Content-Type", "application/json")
        req = urllib_request.Request(f"{base}{path}", data=data, headers=req_headers, method=method)
        try:
            with urllib_request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read()
        except urllib_error.HTTPError as exc:
            return exc.code, exc.read()

    try:
        # 1. Missing session_key on reads, exports, and changes returns 400 (except /access).
        assert _req("/api/web-chat/knowledge/access")[0] == 200
        status_read, body_read = _req("/api/web-chat/knowledge/pages?space=team")
        assert status_read == 400 and b"session_key is required." in body_read
        status_exp, body_exp = _req("/api/web-chat/knowledge/export?format=markdown&space=team")
        assert status_exp == 400 and b"session_key is required." in body_exp

        # 2. Missing CSRF header on changes returns 403; missing session_key in body returns 400.
        status_no_csrf, _ = _req(
            "/api/web-chat/knowledge/pages/team",
            method="POST",
            payload={"session_key": sk, "title": "Release Notes", "page": "Release Notes", "body": "Hi"},
        )
        assert status_no_csrf == 403
        status_no_sk, body_no_sk = _req(
            "/api/web-chat/knowledge/pages/team",
            method="POST",
            payload={"title": "Release Notes", "page": "Release Notes", "body": "Hi"},
            headers={"X-UA-Permission-CSRF": csrf},
        )
        assert status_no_sk == 400 and b"session_key is required." in body_no_sk

        # 3. Spaced page name slugifies cleanly and subsequent exports succeed (C101.1).
        status_create, body_create = _req(
            "/api/web-chat/knowledge/pages/team",
            method="POST",
            payload={
                "session_key": sk,
                "title": "Release Notes",
                "page": "Release Notes",
                "body": "Notes body.",
            },
            headers={"X-UA-Permission-CSRF": csrf},
        )
        assert status_create == 200
        created = json.loads(body_create.decode("utf-8"))
        assert created["page"]["page"] == "release-notes"

        status_save, _ = _req(
            "/api/web-chat/knowledge/pages/team/release-notes/save",
            method="POST",
            payload={"session_key": sk, "title": "Release Notes", "body": "Updated notes body."},
            headers={"X-UA-Permission-CSRF": csrf},
        )
        assert status_save == 200

        status_hist, body_hist = _req(
            f"/api/web-chat/knowledge/pages/team/release-notes/history?session_key={sk}"
        )
        assert status_hist == 200
        revs = json.loads(body_hist.decode("utf-8"))["revisions"]
        assert [(r["revision"], r["change_kind"]) for r in revs] == [(2, "edit"), (1, "create")]

        status_zip, zip_bytes = _req(
            f"/api/web-chat/knowledge/export?session_key={sk}&format=markdown&space=team"
        )
        assert status_zip == 200
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            assert "team/release-notes.md" in zf.namelist()

        # 4. Ask thread and knowledge_view validation routes enforce CSRF and bounds.
        status_ask_get, body_ask_get = _req("/api/web-chat/knowledge/ask-thread")
        assert status_ask_get == 200
        assert json.loads(body_ask_get.decode("utf-8"))["session"] is None

        status_ask_no_csrf, _ = _req("/api/web-chat/knowledge/ask-thread", method="POST", payload={})
        assert status_ask_no_csrf == 403

        status_ask_post, body_ask_post = _req(
            "/api/web-chat/knowledge/ask-thread",
            method="POST",
            payload={},
            headers={"X-UA-Permission-CSRF": csrf},
        )
        assert status_ask_post == 201
        ask_session_key = json.loads(body_ask_post.decode("utf-8"))["session"]["session_key"]
        assert ask_session_key and ask_session_key != sk

        status_bad_view, _ = _req(
            "/api/web-chat/chat",
            method="POST",
            payload={
                "session_key": ask_session_key,
                "message": "Explain",
                "knowledge_view": {"page": "team/does-not-exist", "revision": 1},
            },
            headers={"X-UA-Permission-CSRF": csrf},
        )
        assert status_bad_view == 404

        status_bad_design, _ = _req(
            "/api/web-chat/knowledge/pages/team/release-notes/save",
            method="POST",
            payload={
                "session_key": sk,
                "title": "Release Notes",
                "body": "---\ndesign:\n  style: nonexistent\n---\nBody.\n",
            },
            headers={"X-UA-Permission-CSRF": csrf},
        )
        assert status_bad_design == 400

        # 5. Exporter KnowledgeExportError returns structured 422 refusal instead of dropping connection (C101.2).
        def _boom(*_args: object, **_kwargs: object) -> tuple[bytes, dict[str, str]]:
            raise KnowledgeExportError("Simulated export failure.")

        monkeypatch.setattr(httpd.knowledge_state, "build_export", _boom)
        status_fail, body_fail = _req(
            f"/api/web-chat/knowledge/export?session_key={sk}&format=markdown&space=team"
        )
        assert status_fail == 422
        refused = json.loads(body_fail.decode("utf-8"))
        assert refused["status"] == "refused"
        assert refused["error"]["code"] == "export_failed"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
    assert httpd.unhandled_requests == []


def test_knowledge_bundle_freshness_covers_external_imports_and_refuses_write_shortcut(
    tmp_path: Path,
) -> None:
    """Verify freshness check trusts Vite's manifest list safely, catches drift, and has no --write bypass (C103, C107)."""

    import hashlib
    import shutil
    from scripts import check_knowledge_bundle

    # 1. --write shortcut is removed so only `npm --prefix knowledge_ui run build` writes the manifest.
    with pytest.raises(SystemExit) as exc_info:
        check_knowledge_bundle.main(["--write"])
    assert exc_info.value.code == 2

    # 2. The committed manifest lists all shared classic-view modules and visual_language assets compiled by Vite.
    expected_external = sorted(
        [
            "assistant_gateway/onboarding_web/assets/knowledge_navigation.mjs",
            "assistant_gateway/onboarding_web/assets/knowledge_page.mjs",
            "assistant_gateway/onboarding_web/assets/knowledge_render.mjs",
            "assistant_gateway/onboarding_web/assets/settings_support.mjs",
            "visual_language/fonts/LICENSES.txt",
            "visual_language/fonts/fraunces-latin-full-italic.woff2",
            "visual_language/fonts/fraunces-latin-full-normal.woff2",
            "visual_language/fonts/instrument-serif-latin-400-italic.woff2",
            "visual_language/fonts/instrument-serif-latin-400-normal.woff2",
            "visual_language/fonts/inter-latin-wght-italic.woff2",
            "visual_language/fonts/inter-latin-wght-normal.woff2",
            "visual_language/fonts/jetbrains-mono-latin-wght-normal.woff2",
            "visual_language/fonts/newsreader-latin-wght-italic.woff2",
            "visual_language/fonts/newsreader-latin-wght-normal.woff2",
            "visual_language/fonts/space-grotesk-latin-wght-normal.woff2",
            "visual_language/registry.json",
            "visual_language/visual_language.css",
        ]
    )
    manifest = json.loads(
        (check_knowledge_bundle.REPO_ROOT / "knowledge_ui" / "bundle-manifest.json").read_text(
            encoding="utf-8"
        )
    )
    recorded_external = sorted(
        rel for rel in manifest["source_files"] if not rel.startswith("knowledge_ui/")
    )
    assert recorded_external == expected_external

    # 3. Copy the minimal tracked files into tmp_path to test failure and edge modes without mutating the repo.
    fake_repo = tmp_path / "repo"
    for rel in manifest["source_files"]:
        src = check_knowledge_bundle.REPO_ROOT / rel
        dst = fake_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    fake_manifest_path = fake_repo / "knowledge_ui" / "bundle-manifest.json"
    shutil.copy2(
        check_knowledge_bundle.REPO_ROOT / "knowledge_ui" / "bundle-manifest.json",
        fake_manifest_path,
    )
    bundle_rel_root = Path("assistant_gateway/onboarding_web/assets/knowledge_app")
    for rel in manifest["bundle_files"]:
        src = check_knowledge_bundle.REPO_ROOT / bundle_rel_root / rel
        dst = fake_repo / bundle_rel_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    assert check_knowledge_bundle.verify_knowledge_bundle(fake_repo) == []

    # 3a. Editing a shared classic-view module fails the freshness check.
    shared_file = fake_repo / "assistant_gateway/onboarding_web/assets/settings_support.mjs"
    original_shared = shared_file.read_text(encoding="utf-8")
    shared_file.write_text(original_shared + "\n// changed\n", encoding="utf-8")
    problems = check_knowledge_bundle.verify_knowledge_bundle(fake_repo)
    assert any("settings_support.mjs" in p and "hash mismatch" in p for p in problems), problems
    shared_file.write_text(original_shared, encoding="utf-8")
    assert check_knowledge_bundle.verify_knowledge_bundle(fake_repo) == []

    # 3b. Adding an unlisted file under knowledge_ui/src/ fails the check.
    extra_src = fake_repo / "knowledge_ui" / "src" / "unlisted_temp.mjs"
    extra_src.write_text("export const temp = 1;\n", encoding="utf-8")
    problems = check_knowledge_bundle.verify_knowledge_bundle(fake_repo)
    assert any("unlisted_temp.mjs" in p and "not in manifest" in p for p in problems), problems
    extra_src.unlink()
    assert check_knowledge_bundle.verify_knowledge_bundle(fake_repo) == []

    # 3c. C107a: A comment mentioning an external import produces no false alarm once hashed in the manifest.
    toc_rel = "knowledge_ui/src/markdown/toc.mjs"
    toc_file = fake_repo / toc_rel
    original_toc = toc_file.read_text(encoding="utf-8")
    commented_toc = (
        original_toc
        + '\n// Example comment: import { x } from "../../../assistant_gateway/onboarding_web/assets/chat_links.mjs";\n'
    )
    toc_file.write_text(commented_toc, encoding="utf-8")
    updated = json.loads(fake_manifest_path.read_text(encoding="utf-8"))
    updated["source_files"][toc_rel] = hashlib.sha256(commented_toc.encode("utf-8")).hexdigest()
    fake_manifest_path.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert check_knowledge_bundle.verify_knowledge_bundle(fake_repo) == []

    # 3d. C107b: A file inside knowledge_ui/ outside src/ and scripts/ recorded by Vite is verified cleanly.
    sibling_rel = "knowledge_ui/shared/label.mjs"
    sibling_file = fake_repo / sibling_rel
    sibling_file.parent.mkdir(parents=True, exist_ok=True)
    sibling_content = "export const LABEL = 'ok';\n"
    sibling_file.write_text(sibling_content, encoding="utf-8")
    updated["source_files"][sibling_rel] = hashlib.sha256(sibling_content.encode("utf-8")).hexdigest()
    fake_manifest_path.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    assert check_knowledge_bundle.verify_knowledge_bundle(fake_repo) == []

    sibling_file.write_text("export const LABEL = 'changed';\n", encoding="utf-8")
    problems = check_knowledge_bundle.verify_knowledge_bundle(fake_repo)
    assert any(sibling_rel in p and "hash mismatch" in p for p in problems), problems

    # 3e. Invalid and repository-escaping paths in the manifest are refused.
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("secret", encoding="utf-8")
    escape_link = fake_repo / "knowledge_ui" / "shared" / "escape.mjs"
    escape_link.symlink_to(outside_file)
    bad_manifest = json.loads(fake_manifest_path.read_text(encoding="utf-8"))
    bad_manifest["source_files"]["../outside.txt"] = "0" * 64
    bad_manifest["source_files"]["knowledge_ui/shared/escape.mjs"] = hashlib.sha256(b"secret").hexdigest()
    fake_manifest_path.write_text(json.dumps(bad_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    problems = check_knowledge_bundle.verify_knowledge_bundle(fake_repo)
    assert any("invalid manifest path" in p and "../outside.txt" in p for p in problems), problems
    assert any("escapes repository" in p and "escape.mjs" in p for p in problems), problems


@pytest.mark.asyncio
async def test_export_marks_incomplete_when_pages_vanish_archive_or_merge_between_list_and_read(
    tmp_path: Path,
) -> None:
    """F9: Browser ZIP export marks incomplete=true and records failed_reads if pages disappear, archive, or merge."""

    # Case 1: Page vanishes (`not_found`) between LIST and READ -> failed_reads=1, incomplete=true.
    pages_missing = [_wire_page("home"), _wire_page("vanishing-page")]
    site_missing = _build_site(tmp_path / "f9_missing", pages=pages_missing)
    site_missing.team.fail_reads["vanishing-page"] = {
        "outcome": "not_found",
        "message": "Page team/vanishing-page not found.",
    }

    async with TestClient(TestServer(site_missing.app.build_app())) as client:
        await _signed_in(client)
        resp_md = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
        )
        assert resp_md.status == 200
        assert resp_md.headers["X-Knowledge-Export-Incomplete"] == "true"
        assert resp_md.headers["X-Knowledge-Export-Failed-Reads"] == "1"
        assert resp_md.headers["X-Knowledge-Export-Page-Count"] == "1"
        with zipfile.ZipFile(io.BytesIO(await resp_md.read())) as zf:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            readme = zf.read("README.md").decode("utf-8")
            assert manifest["incomplete"] is True
            assert manifest["failed_reads"] == 1
            assert "Incomplete export" in readme
            assert "Failed reads:** 1" in readme
            assert "1 page(s) could not be read" in readme

        resp_html = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=html&space=team"
        )
        assert resp_html.status == 200
        assert resp_html.headers["X-Knowledge-Export-Incomplete"] == "true"
        assert resp_html.headers["X-Knowledge-Export-Failed-Reads"] == "1"
        with zipfile.ZipFile(io.BytesIO(await resp_html.read())) as zf:
            index_html = zf.read("index.html").decode("utf-8")
            assert "1 page(s) could not be read" in index_html

    # Case 2: Page becomes archived between LIST (active) and READ (archived) -> dropped by status filter -> incomplete=true.
    home_page = _wire_page("home")
    archiving_page = _wire_page("archiving-page")
    site_arch = _build_site(tmp_path / "f9_arch", pages=[home_page, archiving_page])
    original_cmd = site_arch.team.command

    async def _cmd_with_archive_on_read(kind, body, *, person_ref, request_id):
        if kind == "knowledge.read" and body.get("page") == "archiving-page":
            return {"outcome": "ok", "page": _wire_page("archiving-page", status="archived")}
        return await original_cmd(kind, body, person_ref=person_ref, request_id=request_id)

    site_arch.team.command = _cmd_with_archive_on_read  # type: ignore[method-assign]

    async with TestClient(TestServer(site_arch.app.build_app())) as client:
        await _signed_in(client)
        resp = await client.get(
            f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}&format=markdown&space=team"
        )
        assert resp.status == 200
        assert resp.headers["X-Knowledge-Export-Incomplete"] == "true"
        assert resp.headers["X-Knowledge-Export-Failed-Reads"] == "0"
        assert resp.headers["X-Knowledge-Export-Page-Count"] == "1"
        with zipfile.ZipFile(io.BytesIO(await resp.read())) as zf:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert manifest["incomplete"] is True
            assert manifest["failed_reads"] == 0


@pytest.mark.asyncio
async def test_real_handlers_create_slug_health_cache_invalidation_and_two_person_isolation(
    tmp_path: Path,
) -> None:
    """F3 + F10: Live create_page keeps custom slug, writes invalidate Health cache, and personal/all isolate Alice & Bob."""

    class _TwoPersonGateway(_UserTokenStatefulFakeGateway):
        def resolve_web_user_token(self, raw_token: str):
            users = {
                "token_alice": ("alice", "Alice"),
                "token_bob": ("bob", "Bob"),
            }
            if raw_token not in users:
                return None
            uid, name = users[raw_token]
            return SimpleNamespace(user=SimpleNamespace(canonical_user_id=uid, display_name=name))

    team = Team(tmp_path / "two_person_team")
    alice = KnowledgeActor(team_id=TEAM, kind=ActorKind.PERSON, actor_id="alice", work_person_id="alice")
    bob = KnowledgeActor(team_id=TEAM, kind=ActorKind.PERSON, actor_id="bob", work_person_id="bob")

    team.service.write(
        alice,
        "team/home",
        DraftInput(
            title="Team Home",
            page_type="reference",
            summary="Shared entry point.",
            tags=("overview",),
            body="See [[rollback-plan]] when a release fails.",
        ),
        base_revision=0,
    )
    team.service.write(
        alice,
        "personal/alice-notes",
        DraftInput(
            title="Alice Private Notes",
            page_type="reference",
            summary="Alice only.",
            tags=(),
            body="Alice secret token marker and [[alice-missing-doc]] plus [[team/home]].",
        ),
        base_revision=0,
    )
    team.service.write(
        bob,
        "personal/bob-notes",
        DraftInput(
            title="Bob Private Notes",
            page_type="reference",
            summary="Bob only.",
            tags=(),
            body="Bob secret marker and [[bob-missing-doc]] plus [[team/home]].",
        ),
        base_revision=0,
    )

    config = _config(tmp_path / "gw")
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gw" / "gateway.db"))
    gateway = _TwoPersonGateway(store)
    alice_sk = "website:web-chat:alice"
    bob_sk = "website:web-chat:bob"
    for sk, uid in ((alice_sk, "alice"), (bob_sk, "bob")):
        store.create_session(
            session_key=sk,
            conversation_id=f"conv_{uid}",
            manager_agent_id="manager_1",
            channel_name="website",
            user_id=uid,
            chat_id="web-chat",
            owner_canonical_user_id=uid,
        )
    gateway.knowledge = team.pages
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())

    async def _auth_headers(client: TestClient, token: str) -> dict[str, str]:
        resp = await client.post("/api/web-chat/auth", json={"token": token})
        assert resp.status == 200
        return {
            "Origin": str(client.make_url("/")).rstrip("/"),
            "Sec-Fetch-Site": "same-origin",
            "X-UA-Permission-CSRF": (await resp.json())["permission_csrf_token"],
        }

    async with (
        TestClient(TestServer(app.build_app())) as alice_client,
        TestClient(TestServer(app.build_app())) as bob_client,
    ):
        alice_hdrs = await _auth_headers(alice_client, "token_alice")
        await _auth_headers(bob_client, "token_bob")

        # 1. Two-person isolation on Wiki Health for space=personal and space=all (F10).
        a_pers = await (
            await alice_client.get(f"/api/web-chat/knowledge/health?session_key={alice_sk}&space=personal")
        ).json()
        b_pers = await (
            await bob_client.get(f"/api/web-chat/knowledge/health?session_key={bob_sk}&space=personal")
        ).json()
        assert [item["target_page"] for item in a_pers["broken_links"]] == ["alice-missing-doc"]
        assert [item["target_page"] for item in b_pers["broken_links"]] == ["bob-missing-doc"]
        assert "bob-notes" not in json.dumps(a_pers)
        assert "alice-notes" not in json.dumps(b_pers)

        a_all = await (
            await alice_client.get(f"/api/web-chat/knowledge/health?session_key={alice_sk}&space=all")
        ).json()
        b_all = await (
            await bob_client.get(f"/api/web-chat/knowledge/health?session_key={bob_sk}&space=all")
        ).json()
        assert sorted(item["target_page"] for item in a_all["broken_links"]) == [
            "alice-missing-doc",
            "rollback-plan",
        ]
        assert sorted(item["target_page"] for item in b_all["broken_links"]) == [
            "bob-missing-doc",
            "rollback-plan",
        ]
        assert "bob-notes" not in json.dumps(a_all)
        assert "alice-notes" not in json.dumps(b_all)

        # 2. Two-person isolation on browser Export for space=personal and space=all (F10).
        for fmt in ("markdown", "html"):
            a_exp = await alice_client.get(
                f"/api/web-chat/knowledge/export?session_key={alice_sk}&space=all&format={fmt}"
            )
            b_exp = await bob_client.get(
                f"/api/web-chat/knowledge/export?session_key={bob_sk}&space=all&format={fmt}"
            )
            assert (a_exp.status, b_exp.status) == (200, 200)
            with zipfile.ZipFile(io.BytesIO(await a_exp.read())) as zf_a:
                joined_a = "\n".join(zf_a.namelist())
                assert "alice-notes" in joined_a
                assert "bob-notes" not in joined_a
            with zipfile.ZipFile(io.BytesIO(await b_exp.read())) as zf_b:
                joined_b = "\n".join(zf_b.namelist())
                assert "bob-notes" in joined_b
                assert "alice-notes" not in joined_b

        # 3. Prime team health cache for both Alice and Bob (second read is cached=True).
        a_team_1 = await (
            await alice_client.get(f"/api/web-chat/knowledge/health?session_key={alice_sk}&space=team")
        ).json()
        a_team_2 = await (
            await alice_client.get(f"/api/web-chat/knowledge/health?session_key={alice_sk}&space=team")
        ).json()
        b_team_1 = await (
            await bob_client.get(f"/api/web-chat/knowledge/health?session_key={bob_sk}&space=team")
        ).json()
        assert a_team_1["cached"] is False
        assert a_team_2["cached"] is True
        assert [item["target_page"] for item in a_team_2["broken_links"]] == ["rollback-plan"]
        assert b_team_1["cached"] is False

        # 4. F3: Create team page with custom slug `rollback-plan` and distinct title `Emergency Rollback Guide`.
        create_resp = await alice_client.post(
            "/api/web-chat/knowledge/pages/team",
            json={
                "session_key": alice_sk,
                "page": "rollback-plan",
                "title": "Emergency Rollback Guide",
                "summary": "Steps to roll back a release.",
                "tags": ["release"],
                "body": "Revert the tag and verify [[home]].",
            },
            headers=alice_hdrs,
        )
        assert create_resp.status == 200
        created = (await create_resp.json())["page"]
        assert created["page"] == "rollback-plan"
        assert created["title"] == "Emergency Rollback Guide"

        # 5. F3 guard: change_page (`.../save`) still takes slug from route and ignores body `page`.
        save_resp = await alice_client.post(
            "/api/web-chat/knowledge/pages/team/rollback-plan/save",
            json={
                "session_key": alice_sk,
                "page": "hijacked-slug",
                "title": "Emergency Rollback Guide",
                "summary": "Updated steps.",
                "tags": ["release"],
                "body": "Revert the tag and notify [[home]].",
                "base_revision": created["revision"],
            },
            headers=alice_hdrs,
        )
        assert save_resp.status == 200
        assert (await save_resp.json())["page"]["page"] == "rollback-plan"

        # 6. F10: Team write invalidated both Alice's and Bob's team/all Health caches immediately (no refresh=1 needed).
        a_team_after = await (
            await alice_client.get(f"/api/web-chat/knowledge/health?session_key={alice_sk}&space=team")
        ).json()
        b_team_after = await (
            await bob_client.get(f"/api/web-chat/knowledge/health?session_key={bob_sk}&space=team")
        ).json()
        assert a_team_after["cached"] is False
        assert a_team_after["broken_links"] == []
        assert b_team_after["cached"] is False
        assert b_team_after["broken_links"] == []

        # 7. F10: Alice creating a personal page invalidates Alice's personal cache without evicting Bob's personal cache.
        b_pers_cached = await (
            await bob_client.get(f"/api/web-chat/knowledge/health?session_key={bob_sk}&space=personal")
        ).json()
        assert b_pers_cached["cached"] is True

        create_pers = await alice_client.post(
            "/api/web-chat/knowledge/pages/personal",
            json={
                "session_key": alice_sk,
                "page": "alice-missing-doc",
                "title": "Alice Missing Doc",
                "summary": "",
                "tags": [],
                "body": "Now present.",
            },
            headers=alice_hdrs,
        )
        assert create_pers.status == 200

        a_pers_after = await (
            await alice_client.get(f"/api/web-chat/knowledge/health?session_key={alice_sk}&space=personal")
        ).json()
        b_pers_still_cached = await (
            await bob_client.get(f"/api/web-chat/knowledge/health?session_key={bob_sk}&space=personal")
        ).json()
        assert a_pers_after["cached"] is False
        assert a_pers_after["broken_links"] == []
        assert b_pers_still_cached["cached"] is True


@pytest.mark.asyncio
async def test_wiki_health_excludes_saved_ask_conversation_pages(tmp_path: Path) -> None:
    """C11: Saved Ask conversation pages are skipped from Health reads and excluded from orphan, stale, and broken-link findings."""

    from assistant_gateway.application.knowledge_health import summarize_knowledge_health
    from custom_messages.contracts.control_v1 import KnowledgeLinkPayload, KnowledgePageDetailPayload

    saved_ask_body = (
        "---\n"
        "ask_conversation:\n"
        "  thread_id: ask_deadbeef12345678\n"
        "  started_at: '2025-01-01T10:00:00Z'\n"
        "  ended_at: '2025-01-01T10:05:00Z'\n"
        "  message_count: 2\n"
        "  thread_name: Ask · Knowledge · Alpha\n"
        "  pages: ['[[team/archived-guide]]']\n"
        "  part: 1\n"
        "  part_count: 2\n"
        "  next_part: '[[personal/ask-20250101-1000-deadbeef12-part-2]]'\n"
        "---\n\n"
        "## You · 2025-01-01 10:00 UTC\n\nOld question\n"
    )
    saved_ask_part2_body = (
        "---\n"
        "ask_conversation:\n"
        "  thread_id: ask_deadbeef12345678\n"
        "  started_at: '2025-01-01T10:00:00Z'\n"
        "  ended_at: '2025-01-01T10:05:00Z'\n"
        "  message_count: 2\n"
        "  thread_name: Ask · Knowledge · Alpha\n"
        "  pages: ['[[team/archived-guide]]']\n"
        "  part: 2\n"
        "  part_count: 2\n"
        "  previous_part: '[[personal/ask-20250101-1000-deadbeef12]]'\n"
        "---\n\n"
        "## Team lead · 2025-01-01 10:05 UTC\n\nContinuation answer\n"
    )
    pages = [
        _wire_page(
            "ask-20250101-1000-deadbeef12",
            space="personal",
            title="Old question",
            tags=["ask-conversation"],
            updated_at="2025-01-01T10:05:00Z",
            body=saved_ask_body,
            backlinks=[],
            links=[
                {
                    "written": "[[team/archived-guide]]",
                    "space": "team",
                    "page": "archived-guide",
                    "exists": False,
                }
            ],
        ),
        _wire_page(
            "ask-20250101-1000-deadbeef12-part-2",
            space="personal",
            title="Old question (Part 2 of 2)",
            tags=["ask-conversation-part"],
            updated_at="2025-01-01T10:05:00Z",
            body=saved_ask_part2_body,
            backlinks=[],
        ),
        _wire_page(
            "ordinary-orphan",
            space="personal",
            title="Ordinary Personal Orphan",
            tags=["notes"],
            updated_at="2026-10-09T12:00:00Z",
            body="Standalone note.",
            backlinks=[],
        ),
        # F20: pre-upgrade tag-only personal page (no ask_conversation: block) is NOT skipped by Health.
        _wire_page(
            "legacy-tagged-orphan",
            space="personal",
            title="Legacy Tagged Note",
            tags=["ask-conversation"],
            updated_at="2026-10-09T12:00:00Z",
            body="Standalone legacy note without ask_conversation block.",
            backlinks=[],
        ),
    ]
    site = _build_site(tmp_path, pages=pages)
    async with TestClient(TestServer(site.app.build_app())) as client:
        await _signed_in(client)
        resp = await client.get(
            f"/api/web-chat/knowledge/health?session_key={SESSION_KEY}&space=personal"
        )
        assert resp.status == 200
        report = await resp.json()

    assert sorted(item["page"] for item in report["orphans"]) == [
        "legacy-tagged-orphan",
        "ordinary-orphan",
    ]
    assert report["stale_pages"] == []
    assert report["broken_links"] == []
    assert report["scanned_pages"] == 2
    assert report["total_pages"] == 2
    # Genuine saved Ask pages were filtered before knowledge.read so hundreds of saved chats never slow Health,
    # while the tag-only pre-upgrade page was read and included normally (F20).
    read_slugs = sorted(
        body.get("page") for kind, body, _ in site.team.calls if kind == "knowledge.read"
    )
    assert read_slugs == ["legacy-tagged-orphan", "ordinary-orphan"]

    # Direct summarize_knowledge_health enforces the same unified rule (F3/F20):
    # personal + valid block + reserved tag is excluded; key-only (tags=[]) stays ordinary.
    genuine_saved = KnowledgePageDetailPayload(
        space="personal",
        page="ask-genuine",
        title="Genuine Saved Ask",
        page_type="reference",
        summary="",
        tags=["ask-conversation"],
        status="active",
        revision=1,
        created_at_utc="2025-01-01T10:00:00Z",
        updated_at_utc="2025-01-01T10:05:00Z",
        body=saved_ask_body,
        links=[
            KnowledgeLinkPayload(
                written="[[team/archived-guide]]",
                space="team",
                page="archived-guide",
                exists=False,
            )
        ],
    )
    key_only_pre_upgrade = KnowledgePageDetailPayload(
        space="personal",
        page="ask-key-only",
        title="Pre-upgrade Key Only",
        page_type="reference",
        summary="",
        tags=[],
        status="active",
        revision=1,
        created_at_utc="2026-10-01T10:00:00Z",
        updated_at_utc="2026-10-09T12:00:00Z",
        body="---\nask_conversation: personal notes\n---\n\nPre-upgrade note.",
    )
    ordinary = KnowledgePageDetailPayload(
        space="personal",
        page="ordinary-orphan",
        title="Ordinary Personal Orphan",
        page_type="reference",
        summary="",
        tags=["notes"],
        status="active",
        revision=1,
        created_at_utc="2026-10-01T10:00:00Z",
        updated_at_utc="2026-10-09T12:00:00Z",
        body="Standalone note.",
    )
    direct = summarize_knowledge_health(
        [genuine_saved, key_only_pre_upgrade, ordinary],
        space=ExportSpace.PERSONAL,
        now=NOW_UTC,
        total_pages=2,
        page_limit=500,
        truncated=False,
        failed_reads=0,
    )
    assert sorted(item["page"] for item in direct["orphans"]) == [
        "ask-key-only",
        "ordinary-orphan",
    ]
    assert direct["stale_pages"] == []
    assert direct["broken_links"] == []
    assert direct["scanned_pages"] == 2

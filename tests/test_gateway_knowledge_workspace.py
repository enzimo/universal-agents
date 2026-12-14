"""Gateway tests for /knowledge, /knowledge-assets/*, Wiki Health, and authenticated ZIP export (A2).

Covers:
- strict CSP, Cache-Control: no-store, MIME allowlist, path-traversal and symlink refusal on /knowledge and /knowledge-assets/*;
- standalone startup session/CSRF/thread bootstrap sequence against real handlers (C05);
- Wiki Health single-flight coalescing, 60-second TTL cache, disconnect cancellation, partial reads, truncation, and shared stale-days rule (C07, C08);
- authenticated ZIP export (Markdown vault and static HTML), editor-label parity with the offline exporter, truncation headers/manifest, concurrency cap (429), and safe error handling (C07, C08, C39).
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.application.knowledge_health import (
    EXPORT_BUSY_TEXT,
    GatewayKnowledgeHealthAndExport,
)
from assistant_gateway.application.knowledge_pages import GatewayKnowledgePages
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.team_commands import GatewayTeamCommandService
from assistant_gateway.interactive_apps import website_support
from assistant_gateway.interactive_apps.website_handlers.knowledge import EXPORT_UNEXPECTED_TEXT
from assistant_gateway.store import GatewayStateStore
from knowledge_base.export_errors import ExportSizeLimitError, KnowledgeExportError
from knowledge_base.export_offline import collect_export_bundle_from_storage
from knowledge_base.exporter import (
    ExportFormat,
    ExportOptions,
    ExportSpace,
    render_export_files,
)
from knowledge_base.records import KnowledgeActor, PageDraft
from knowledge_base.service import KnowledgeService
from knowledge_base.vocabulary import DEFAULT_STALE_DAYS, ActorKind
from runtime_settings.knowledge import KnowledgeSettings
from storage.config import SqliteStorageSettings, StorageSettings
from storage.knowledge_repository import create_knowledge_repository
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
    return {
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


class _CountingKnowledgeTeamServices:
    """In-memory counting fake of team services for knowledge.list and knowledge.read."""

    def __init__(self, pages: list[dict[str, Any]] | None = None) -> None:
        self.pages: list[dict[str, Any]] = list(pages or [])
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self.fail_reads: dict[str, dict[str, Any]] = {}
        self.read_started: asyncio.Event | None = None
        self.read_gate: asyncio.Event | None = None
        self.read_delay_seconds: float = 0.0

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
            return {
                "outcome": "ok",
                "pages": matching[offset : offset + limit],
                "total": len(matching),
            }
        if kind == "knowledge.read":
            if self.read_started is not None:
                self.read_started.set()
            if self.read_gate is not None:
                await self.read_gate.wait()
            if self.read_delay_seconds > 0:
                await asyncio.sleep(self.read_delay_seconds)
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
            for directive in (
                "default-src 'self'",
                "script-src 'self'",
                "font-src 'self'",
                "img-src 'self' data: blob:",
                "object-src 'none'",
                "frame-ancestors 'none'",
                "base-uri 'none'",
                "frame-src 'none'",
            ):
                assert directive in csp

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

        # Allowed static types succeed; disallowed extensions, traversal, encoded traversal, and symlinks return 404.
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

    # Disconnect cancellation stops remaining READ commands when the only waiter cancels (C07).
    many_pages = [_wire_page(f"page-{i}") for i in range(12)]
    cancel_site = _build_site(tmp_path / "cancel", pages=many_pages)
    cancel_site.team.read_started = asyncio.Event()
    cancel_site.team.read_gate = asyncio.Event()
    service = GatewayKnowledgeHealthAndExport(
        knowledge_provider=lambda: cancel_site.gateway.knowledge,
        read_concurrency=2,
    )
    ctx = GatewayRouteContextV1(session_key=SESSION_KEY, canonical_user_id="user_alpha")
    scan_task = asyncio.create_task(service.health(ctx, space=ExportSpace.TEAM))
    await cancel_site.team.read_started.wait()
    await asyncio.sleep(0.01)
    scan_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await scan_task
    cancel_site.team.read_gate.set()
    await asyncio.sleep(0.02)
    read_calls = [call for call in cancel_site.team.calls if call[0] == "knowledge.read"]
    assert len(read_calls) <= 2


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

        # Error handling: ExportSizeLimitError (413), KnowledgeExportError (422), unknown Exception (500, no leak) (C39).
        async def _raise_size(*_a, **_kw):
            raise ExportSizeLimitError(1024, "Export exceeds maximum uncompressed size limit.")

        async def _raise_export(*_a, **_kw):
            raise KnowledgeExportError("Could not render team/roadmap: bad syntax")

        async def _raise_unknown(*_a, **_kw):
            raise RuntimeError("INTERNAL_SECRET_TRACEBACK_DETAIL /var/private/db")

        monkeypatch.setattr(site.app.knowledge.workspace_service, "build_export_zip", _raise_size)
        resp_413 = await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        assert resp_413.status == 413
        assert "maximum uncompressed size limit" in (await resp_413.json())["error"]["message"]

        monkeypatch.setattr(site.app.knowledge.workspace_service, "build_export_zip", _raise_export)
        resp_422 = await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        assert resp_422.status == 422
        assert (await resp_422.json())["error"]["message"] == "Could not render team/roadmap: bad syntax"

        monkeypatch.setattr(site.app.knowledge.workspace_service, "build_export_zip", _raise_unknown)
        with caplog.at_level("ERROR", logger="assistant_gateway.interactive_apps.website_handlers.knowledge"):
            resp_500 = await client.get(f"/api/web-chat/knowledge/export?session_key={SESSION_KEY}")
        body_500 = await resp_500.json()
        assert resp_500.status == 500
        assert body_500["error"]["message"] == EXPORT_UNEXPECTED_TEXT
        assert "INTERNAL_SECRET_TRACEBACK_DETAIL" not in json.dumps(body_500)
        assert "web_knowledge_export_unexpected_error" in caplog.text

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from custom_agents.skill_repository import build_skill_tree_manifest
from user_docs.published_sites import (
    SITE_INDEX_FILENAME,
    PublishedSiteRecordV1,
    PublishedSiteStore,
    site_folder_parts,
)
from user_docs.service import (
    UserDocsService,
)


def _build_docs_site(tmp_path: Path) -> Path:
    site_dir = tmp_path / "site"
    subprocess.run(
        [
            sys.executable,
            "scripts/build_user_docs.py",
            "--site-dir",
            str(site_dir),
        ],
        check=True,
    )
    return site_dir


def _write_attested_managed_skill(
    *,
    managed_root: Path,
    attestations_root: Path,
    directory_name: str,
    skill_name: str,
    description: str,
) -> Path:
    managed_skill = managed_root / directory_name
    managed_skill.mkdir(parents=True)
    attestations_root.mkdir(parents=True, exist_ok=True)
    (managed_skill / "SKILL.md").write_text(
        f"---\nname: {skill_name}\ndescription: {description}\n---\n\n# Managed\n",
        encoding="utf-8",
    )
    manifest = build_skill_tree_manifest(managed_skill)
    (attestations_root / f"{directory_name}.json").write_text(
        json.dumps(
            {
                "skill_name": directory_name,
                "installed_path": str(managed_skill.resolve()),
                "tree_sha256": manifest.tree_sha256,
            }
        ),
        encoding="utf-8",
    )
    return managed_skill


@pytest.mark.asyncio
async def test_user_docs_service_separates_attested_managed_skills(
    tmp_path: Path,
) -> None:
    workspace_root = tmp_path / "workspace-skills"
    workspace_skill = workspace_root / "workspace-demo"
    workspace_skill.mkdir(parents=True)
    (workspace_skill / "SKILL.md").write_text(
        "---\nname: workspace-demo\ndescription: Workspace source.\n---\n\n# Workspace\n",
        encoding="utf-8",
    )

    managed_root = tmp_path / "runtime" / "skill-installation" / "installed"
    attestations_root = tmp_path / "runtime" / "skill-installation" / "attestations"
    _write_attested_managed_skill(
        managed_root=managed_root,
        attestations_root=attestations_root,
        directory_name="managed-demo",
        skill_name="managed-demo",
        description="Reviewed source.",
    )

    service = UserDocsService(
        skills_dir=workspace_root,
        managed_skills_dir=managed_root,
        managed_skill_attestations_dir=attestations_root,
    )
    async with TestClient(TestServer(service.build_app())) as client:
        index_response = await client.get("/docs/skills/")
        managed_response = await client.get("/docs/skills/managed-demo?source=managed")
        index_text = await index_response.text()
        managed_text = await managed_response.text()

    assert index_response.status == 200
    assert '<section id="workspace-skills"' in index_text
    assert '<section id="managed-installed-skills"' in index_text
    assert "workspace-demo" in index_text
    assert "managed-demo" in index_text
    assert 'href="/docs/skills/managed-demo?source=managed"' in index_text
    assert "Managed installed skill" in managed_text
    assert "Reviewed source." in managed_text


@pytest.mark.asyncio
async def test_user_docs_service_omits_managed_skill_when_attestation_drifts(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    managed_root = tmp_path / "runtime" / "skill-installation" / "installed"
    attestations_root = tmp_path / "runtime" / "skill-installation" / "attestations"
    managed_skill = _write_attested_managed_skill(
        managed_root=managed_root,
        attestations_root=attestations_root,
        directory_name="drifted-demo",
        skill_name="drifted-demo",
        description="Original.",
    )
    skill_file = managed_skill / "SKILL.md"
    skill_file.write_text(
        "---\nname: drifted-demo\ndescription: Changed.\n---\n\n# Changed\n",
        encoding="utf-8",
    )

    service = UserDocsService(
        skills_dir=tmp_path / "workspace-skills",
        managed_skills_dir=managed_root,
        managed_skill_attestations_dir=attestations_root,
    )
    with caplog.at_level("WARNING", logger="user_docs.service"):
        async with TestClient(TestServer(service.build_app())) as client:
            index_response = await client.get("/docs/skills/")
            detail_response = await client.get("/docs/skills/drifted-demo")
            index_text = await index_response.text()

    assert index_response.status == 200
    assert detail_response.status == 404
    assert "drifted-demo" not in index_text
    assert "managed_skill_docs_integrity_failed" in caplog.text


def _publish(store: PublishedSiteStore, site_id: str, owner: str | None, title: str) -> Path:
    """Write a page and its record the way publish_single_page_site does."""

    parts = site_folder_parts(owner, site_id)
    digests = store.write_files(parts, {SITE_INDEX_FILENAME: f"<!doctype html><title>{title}</title>".encode()})
    store.save(
        PublishedSiteRecordV1(
            site_id=site_id,
            folder="/".join(parts),
            owner_person_id=owner,
            title=title,
            site_kind="article",
            created_at="2026-09-25T00:00:00+00:00",
            updated_at="2026-09-25T00:00:00+00:00",
            files=digests,
        )
    )
    return store.workspaces_dir.joinpath(*parts)


@pytest.mark.asyncio
async def test_user_docs_service_serves_generated_sites_and_optional_chat(tmp_path: Path) -> None:
    store = PublishedSiteStore(records_dir=tmp_path / "state" / "published_sites", workspaces_dir=tmp_path / "workspaces")
    _publish(store, "demo-site-1a2b3c4d", "alice", "Generated Demo")
    _publish(store, "bob-site-5e6f7a8b", "bob", "Bob Private Plan")
    # A folder without a record (as an agent could create) is never served.
    planted = tmp_path / "workspaces" / "users" / "alice" / "sites" / "planted"
    planted.mkdir(parents=True)
    (planted / SITE_INDEX_FILENAME).write_text("<p>planted</p>", encoding="utf-8")

    async def fake_chat(_request):
        return web.json_response({"reply": "ok"})

    def viewer(request: web.Request) -> str | None:
        return request.headers.get("X-Test-Person")

    service = UserDocsService(
        published_sites=store,
        generated_site_chat_handler=fake_chat,
        generated_site_viewer=viewer,
        service_base_url="http://127.0.0.1:18500",
    )
    async with TestClient(TestServer(service.build_app())) as client:
        anonymous_index = await (await client.get("/docs/sites/")).text()
        alice_index_response = await client.get("/docs/sites/", headers={"X-Test-Person": "alice"})
        alice_index = await alice_index_response.text()
        site_response = await client.get("/docs/sites/demo-site-1a2b3c4d/")
        site_text = await site_response.text()
        planted_response = await client.get("/docs/sites/planted/")
        chat_response = await client.post("/api/sites/demo-site-1a2b3c4d/chat", json={"message": "hello"})
        chat_payload = await chat_response.json()
        missing_chat = await client.post("/api/sites/planted/chat", json={"message": "hello"})
        missing_response = await client.get("/docs/sites/bad!id/")

    assert "Sign in to" in anonymous_index
    assert "Generated Demo" not in anonymous_index
    assert alice_index_response.status == 200
    assert "<h3>Generated Demo</h3>" in alice_index
    assert 'href="/docs/sites/demo-site-1a2b3c4d/"' in alice_index
    assert "Bob Private Plan" not in alice_index
    assert "Table of contents" in alice_index
    assert "top-tabs" not in alice_index
    assert site_response.status == 200
    assert "Generated Demo" in site_text
    assert planted_response.status == 404
    assert chat_response.status == 200
    assert chat_payload["reply"] == "ok"
    assert missing_chat.status == 404
    assert missing_response.status == 404

    service_without_chat = UserDocsService(published_sites=store)
    async with TestClient(TestServer(service_without_chat.build_app())) as client:
        no_chat_response = await client.post("/api/sites/demo-site-1a2b3c4d/chat", json={"message": "hello"})

    assert no_chat_response.status == 503


@pytest.mark.asyncio
async def test_generated_site_is_not_served_after_its_file_changes_or_becomes_a_link(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = PublishedSiteStore(records_dir=tmp_path / "state" / "published_sites", workspaces_dir=tmp_path / "workspaces")
    site_dir = _publish(store, "guide-0a1b2c3d", "alice", "Guide")
    secret = tmp_path / "secret.txt"
    secret.write_text("control file", encoding="utf-8")
    service = UserDocsService(published_sites=store)
    page = site_dir / SITE_INDEX_FILENAME

    async with TestClient(TestServer(service.build_app())) as client:
        page.write_text("<script>changed()</script>", encoding="utf-8")
        with caplog.at_level("WARNING"):
            changed = await client.get("/docs/sites/guide-0a1b2c3d/")
        page.unlink()
        page.symlink_to(secret)
        linked = await client.get("/docs/sites/guide-0a1b2c3d/")
        linked_text = await linked.text()

    assert changed.status == 404
    assert "event=generated_site_changed site_id=guide-0a1b2c3d" in caplog.text
    assert linked.status == 404
    assert "control file" not in linked_text


def test_a_site_record_cannot_point_outside_its_owners_sites_folder() -> None:
    with pytest.raises(ValueError):
        PublishedSiteRecordV1(
            site_id="guide",
            folder="users/bob/sites/guide",
            owner_person_id="alice",
            title="Guide",
            site_kind="article",
            created_at="2026-09-25T00:00:00+00:00",
            updated_at="2026-09-25T00:00:00+00:00",
            files={SITE_INDEX_FILENAME: "0" * 64},
        )


@pytest.mark.asyncio
async def test_bundled_skill_docs_keep_workspace_override_and_explicit_source(tmp_path):
    root = tmp_path / "skills"
    skill = root / "runtime-operations-workflows"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: runtime-operations-workflows\ndescription: Workspace override\n---\nWorkspace-only instructions."
    )
    service = UserDocsService(skills_dir=root)
    async with TestClient(TestServer(service.build_app())) as client:
        default = await client.get("/docs/skills/runtime-operations-workflows")
        assert "Workspace-only instructions" in await default.text()
        bundled = await client.get(
            "/docs/skills/runtime-operations-workflows?source=bundled"
        )
        text = await bundled.text()
        assert bundled.status == 200
        assert "Built-in runtime skill" in text
        assert "submit_access_workflow" in text
        assert "Workspace-only instructions" not in text
        absent = await client.get(
            "/docs/skills/runtime-operations-workflows?source=managed"
        )
        assert absent.status == 404


@pytest.mark.asyncio
async def test_user_docs_service_serves_visual_language_stylesheet_and_local_fonts() -> None:
    """A3 & A7: UserDocsService serves ua-visual-language.css and every bundled .woff2 font locally."""

    import re

    service = UserDocsService()
    async with TestClient(TestServer(service.build_app())) as client:
        css_resp = await client.get("/docs/assets/ua-visual-language.css")
        css_text = await css_resp.text()
        assert css_resp.status == 200
        assert css_resp.content_type == "text/css"
        assert '[data-vl-style="blueprint"]' in css_text
        assert '[data-vl-component="callout"]' in css_text

        font_urls = re.findall(r'url\("\./fonts/([^"]+)"\)', css_text)
        assert len(font_urls) >= 10
        for font_name in sorted(set(font_urls)):
            font_resp = await client.get(f"/docs/assets/fonts/{font_name}")
            font_bytes = await font_resp.read()
            assert font_resp.status == 200, font_name
            assert font_resp.content_type == "font/woff2", font_name
            assert font_resp.headers.get("Cache-Control") == "public, max-age=86400", font_name
            assert "immutable" not in (font_resp.headers.get("Cache-Control") or ""), font_name
            assert "ETag" in font_resp.headers or "Last-Modified" in font_resp.headers, font_name
            assert font_bytes[:4] == b"wOF2", font_name

        # Non-woff2 files and path traversal are refused with 404.
        for bad_path in (
            "/docs/assets/fonts/LICENSES.txt",
            "/docs/assets/fonts/does-not-exist.woff2",
            "/docs/assets/fonts/..%2Fdesign.py",
        ):
            bad_resp = await client.get(bad_path)
            assert bad_resp.status == 404, bad_path


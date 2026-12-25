from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from access_catalog.skill_manifest import build_skill_tree_manifest
from tests.browser_probe import requires_chromium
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


def _parse_css_color(raw: str, backdrop: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    import re

    val = raw.strip().lower()
    if val.startswith("#"):
        hex_str = val[1:]
        if len(hex_str) == 3:
            hex_str = "".join(ch * 2 for ch in hex_str)
        return (int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))
    m = re.match(r"rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)", val)
    assert m is not None, f"Unsupported CSS color: {raw}"
    r, g, b = float(m.group(1)), float(m.group(2)), float(m.group(3))
    a = 1.0 if m.group(4) is None else float(m.group(4))
    return (
        round(r * a + backdrop[0] * (1.0 - a)),
        round(g * a + backdrop[1] * (1.0 - a)),
        round(b * a + backdrop[2] * (1.0 - a)),
    )


def _contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    def _lum(rgb: tuple[int, int, int]) -> float:
        lin = [
            (c / 255.0) / 12.92 if (c / 255.0) <= 0.03928 else (((c / 255.0) + 0.055) / 1.055) ** 2.4
            for c in rgb
        ]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    l1, l2 = _lum(fg), _lum(bg)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def _extract_root_vars(css_text: str, selector: str) -> dict[str, str]:
    import re

    pattern = re.compile(re.escape(selector) + r"\s*\{([^{}]*)\}")
    match = pattern.search(css_text)
    assert match is not None, f"Missing CSS block for {selector}"
    return {k: v.strip() for k, v in re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", match.group(1))}


def test_docs_links_meet_wcag_aa_in_light_and_dark_modes(tmp_path: Path) -> None:
    """A5: MkDocs extra.css and dynamic user_docs styles.css links meet WCAG AA (>= 4.5:1) in light and dark modes."""

    repo_root = Path(__file__).resolve().parents[1]
    extra_css = (repo_root / "user_docs_source" / "assets" / "extra.css").read_text(encoding="utf-8")
    dynamic_css = (repo_root / "user_docs" / "assets" / "styles.css").read_text(encoding="utf-8")

    # 1. MkDocs extra.css (.md-typeset a) in light and dark modes.
    assert ".md-typeset a," in extra_css and "color: var(--ua-doc-link);" in extra_css
    assert ".md-typeset a:hover," in extra_css and "color: var(--ua-doc-link-hover);" in extra_css
    extra_light = _extract_root_vars(extra_css, ":root")
    extra_dark = _extract_root_vars(extra_css, ':root[data-color-mode="dark"]')

    light_surface = _parse_css_color(extra_light["--ua-doc-panel-strong"], _parse_css_color("#f8faf7"))
    dark_surface = _parse_css_color(extra_dark["--ua-doc-panel-strong"], _parse_css_color("#007007"))

    for label, fg_hex, bg_rgb in (
        ("extra.css light resting link", extra_light["--ua-doc-link"], light_surface),
        ("extra.css light hover link", extra_light["--ua-doc-link-hover"], light_surface),
        ("extra.css dark resting link", extra_dark["--ua-doc-link"], dark_surface),
        ("extra.css dark hover link", extra_dark["--ua-doc-link-hover"], dark_surface),
    ):
        ratio = _contrast_ratio(_parse_css_color(fg_hex), bg_rgb)
        assert ratio >= 4.5, f"{label} contrast {ratio:.2f}:1 < 4.5:1"

    # 2. Dynamic user_docs/assets/styles.css links in light and dark modes.
    dyn_light = _extract_root_vars(dynamic_css, ":root")
    dyn_dark = _extract_root_vars(dynamic_css, ':root[data-color-mode="dark"]')
    dyn_light_surface = _parse_css_color(dyn_light["--surface"], _parse_css_color(dyn_light["--bg"]))
    dyn_dark_surface = _parse_css_color(dyn_dark["--surface"], _parse_css_color("#007007"))
    for label, fg_hex, bg_rgb in (
        ("styles.css light link", dyn_light["--accent-high"], dyn_light_surface),
        ("styles.css light hover", dyn_light["--text-strong"], dyn_light_surface),
        ("styles.css dark link", dyn_dark["--accent-high"], dyn_dark_surface),
        ("styles.css dark hover", dyn_dark["--text-strong"], dyn_dark_surface),
    ):
        ratio = _contrast_ratio(_parse_css_color(fg_hex), bg_rgb)
        assert ratio >= 4.5, f"{label} contrast {ratio:.2f}:1 < 4.5:1"

    # 3. Verify built MkDocs site ships the updated extra.css.
    site_dir = _build_docs_site(tmp_path)
    built_extra = (site_dir / "assets" / "extra.css").read_text(encoding="utf-8")
    assert "--ua-doc-link: #8fc7e8;" in built_extra
    assert "color: var(--ua-doc-link);" in built_extra
    assert "body .md-typeset a code" in built_extra


@requires_chromium
@pytest.mark.asyncio
@pytest.mark.timeout(90)
async def test_docs_links_contrast_in_chromium(tmp_path: Path) -> None:
    """A5 (C14): Verify plain links, inline-code links (resting + hover), and dynamic /docs/skills/ links meet WCAG AA in real Chromium."""

    site_dir = _build_docs_site(tmp_path)
    workspace_skills = tmp_path / "workspace-skills"
    demo_skill = workspace_skills / "demo-skill"
    demo_skill.mkdir(parents=True)
    (demo_skill / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo skill.\n---\n\n# Demo\n",
        encoding="utf-8",
    )
    service = UserDocsService(docs_root=site_dir, skills_dir=workspace_skills)
    runner = web.AppRunner(service.build_app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = int(site._server.sockets[0].getsockname()[1])  # type: ignore[union-attr]
        base_url = f"http://127.0.0.1:{port}"
        probe = Path(__file__).with_name("ui_contrast_browser_probe.mjs")
        cmd = (
            ["rtk", "proxy", "node", str(probe), "docs-links", base_url]
            if shutil.which("rtk")
            else ["node", str(probe), "docs-links", base_url]
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=70)
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        assert proc.returncode == 0, stdout + stderr
        payload = json.loads(stdout.strip().splitlines()[-1])
        assert payload["ok"] is True
        assert payload["mode"] == "docs-links"
    finally:
        await runner.cleanup()


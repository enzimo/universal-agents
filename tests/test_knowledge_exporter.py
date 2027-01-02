"""Tests for the open-format Knowledge Base exporter (A1, C06–C19, C21–C36)."""

from __future__ import annotations

from html.parser import HTMLParser
import io
import json
import logging
import os
import sqlite3
import stat
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from runtime_settings.instance_config import GatewayInstanceConfig, INSTANCE_CONFIG_SCHEMA_VERSION
from knowledge_base.export_html import is_safe_export_url, render_markdown_to_static_html
from knowledge_base.export_links import MarkdownBlockLayout, extract_wikilinks, protect_table_wikilinks
from assistant_gateway.knowledge_export_cli import load_knowledge_export_source
from knowledge_base.export_offline import (
    EXPORT_MARKER_FILENAME,
    collect_export_bundle_from_storage,
    export_knowledge_offline,
    write_export_directory,
    write_export_zip_file,
)
from knowledge_base.exporter import (
    ExportBundle,
    ExportFormat,
    ExportOptions,
    ExportPage,
    ExportSizeLimitError,
    ExportSpace,
    KnowledgeExportError,
    build_export_zip_bytes,
    format_editor_label,
    render_export_files,
)
from custom_messages.records.knowledge import KnowledgeActor
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ActorKind, KnowledgeSpace, NoteStatus, PageStatus
from runtime_settings.knowledge import KnowledgeSettings
from storage.config import resolve_storage_settings
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import NOW, TEAM, agent, person

REPO_ROOT = Path(__file__).resolve().parent.parent
WIKILINK_FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "knowledge_wikilinks.json"
MATH_FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "knowledge_math.json"


def _write_instance_config(
    instance_root: Path,
    *,
    team_id: str = TEAM,
    schema_version: int = INSTANCE_CONFIG_SCHEMA_VERSION,
) -> Path:
    instance_root.mkdir(parents=True, exist_ok=True)
    config_path = instance_root / "instance_config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": schema_version,
                "instance_name": "kb-export-test",
                "instance_root": str(instance_root),
                "gateway": {"team_id": team_id},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return config_path


def _populate_sample_store(storage_settings, *, now: datetime = NOW) -> None:
    """Populate a realistic knowledge store with team, personal, archived, merged, notes, and revisions."""

    repo = create_knowledge_repository(storage_settings)
    service = KnowledgeService(repo, settings=KnowledgeSettings(), clock=lambda: now)
    alice = person("person_alice_secret_id")
    bob = person("person_bob_secret_id")
    researcher = agent("agent_researcher_99", agent_type="Researcher")
    other_team_person = KnowledgeActor(
        kind=ActorKind.PERSON,
        actor_id="person_other_team",
        team_id="team_other",
        work_person_id="person_other_team",
    )

    # 1. Active team pages, including free-text title, code blocks, callouts, math, Mermaid, and links.
    service.write(
        researcher,
        "team/github-release-process",
        DraftInput(
            title='GitHub Release Process: "v2" --- Checklist',
            page_type="how-to",
            summary="Steps for tagging releases: check CI & notes",
            tags=("release", "ci:ops"),
            body=(
                "Follow [[Roadmap]] and check `[[code-span-ignored]]`.\n\n"
                "```markdown\n[[fenced-code-ignored]]\n```\n\n"
                "> [!WARNING]\n> Confirm tags before pushing.\n\n"
                "- [x] Run tests\n- [ ] Cut tag\n\n"
                "Inline math $E=mc^2$ and block:\n\n"
                "$$\n\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}\n$$\n\n"
                "```mermaid\ngraph LR\n  A[Build] --> B[Release]\n```\n\n"
                "Missing link: [[missing-runbook]] and archived [[retired-guide]]."
            ),
        ),
        base_revision=0,
        change_summary="Initial release process",
    )
    # Second revision so history export has >1 revision.
    later_service = KnowledgeService(
        repo, settings=KnowledgeSettings(), clock=lambda: now + timedelta(hours=2)
    )
    later_service.write(
        alice,
        "team/github-release-process",
        DraftInput(
            title='GitHub Release Process: "v2" --- Checklist',
            page_type="how-to",
            summary="Steps for tagging releases: check CI & notes",
            tags=("release", "ci:ops"),
            body=(
                "Follow [[Roadmap]] and old [[legacy-release]] and check `[[code-span-ignored]]`.\n\n"
                "```markdown\n[[fenced-code-ignored]]\n```\n\n"
                "> [!WARNING]\n> Confirm tags before pushing.\n\n"
                "- [x] Run tests\n- [ ] Cut tag\n\n"
                "Inline math $E=mc^2$ and block:\n\n"
                "$$\n\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}\n$$\n\n"
                "```mermaid\ngraph LR\n  A[Build] --> B[Release]\n```\n\n"
                "Missing link: [[missing-runbook]] and archived [[retired-guide]]."
            ),
        ),
        base_revision=1,
        change_summary="Added redirect reference",
    )
    service.write(
        alice,
        "team/roadmap",
        DraftInput(
            title="Team Roadmap",
            page_type="reference",
            summary="Shared quarterly milestones",
            tags=("planning",),
            body="See [[GitHub Release Process]] for shipping details.",
        ),
        base_revision=0,
    )

    # 2. Merged page creating a redirect legacy-release -> github-release-process.
    service.write(
        alice,
        "team/legacy-release",
        DraftInput(
            title="Legacy Release",
            page_type="reference",
            summary="Old checklist",
            tags=(),
            body="Old notes.",
        ),
        base_revision=0,
    )
    service.merge(
        alice,
        "team/legacy-release",
        "team/github-release-process",
        DraftInput(
            title='GitHub Release Process: "v2" --- Checklist',
            page_type="how-to",
            summary="Steps for tagging releases: check CI & notes",
            tags=("release", "ci:ops"),
            body=(
                "Follow [[Roadmap]] and old [[legacy-release]] and check `[[code-span-ignored]]`.\n\n"
                "```markdown\n[[fenced-code-ignored]]\n```\n\n"
                "> [!WARNING]\n> Confirm tags before pushing.\n\n"
                "- [x] Run tests\n- [ ] Cut tag\n\n"
                "Inline math $E=mc^2$ and block:\n\n"
                "$$\n\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}\n$$\n\n"
                "```mermaid\ngraph LR\n  A[Build] --> B[Release]\n```\n\n"
                "Missing link: [[missing-runbook]] and archived [[retired-guide]]."
            ),
        ),
        base_revision=2,
        source_revision=1,
    )

    # 3. Archived team page.
    service.write(
        alice,
        "team/retired-guide",
        DraftInput(
            title="Retired Guide",
            page_type="reference",
            summary="No longer active",
            tags=(),
            body="Archived content.",
        ),
        base_revision=0,
    )
    service.archive(alice, "team/retired-guide", base_revision=1, reason="Superseded")

    # 4. Open note + resolved note on github-release-process.
    service.add_note(
        researcher,
        "team/github-release-process",
        "Verify macOS signing certificate before 0.11.",
    )
    resolved_result = service.add_note(
        alice,
        "team/github-release-process",
        "Already resolved note should not appear in export.",
    )
    assert resolved_result.note is not None
    repo.resolve_note(
        resolved_result.note.note_id,
        team_id=TEAM,
        status=NoteStatus.RESOLVED,
        actor=alice,
        now=now,
    )

    # 5. Pending contribution (private draft proposal — must NEVER appear in export).
    agent_for_alice = agent("agent_worker_7", person="person_alice_secret_id", agent_type="Writer")
    service.write(
        agent_for_alice,
        "team/secret-pending-proposal",
        DraftInput(
            title="Pending Proposal Secret",
            page_type="reference",
            summary="Unpublished draft",
            tags=(),
            body="UNPUBLISHED_CONTRIBUTION_MARKER",
        ),
        base_revision=0,
    )

    # 6. Personal pages for Alice and Bob (including same slug 'roadmap' as team space).
    service.write(
        alice,
        "personal/roadmap",
        DraftInput(
            title="Alice Personal Roadmap",
            page_type="reference",
            summary="Personal goals",
            tags=("personal",),
            body="My [[roadmap]] links to personal; team is [[team/roadmap|Team Roadmap]] and [[team/legacy-release]].",
        ),
        base_revision=0,
    )
    service.write(
        bob,
        "personal/bob-private-notes",
        DraftInput(
            title="Bob Secret Page",
            page_type="reference",
            summary="Private to Bob",
            tags=(),
            body="BOB_PRIVATE_BODY_NEVER_LEAK",
        ),
        base_revision=0,
    )

    # 7. Another team's page in the same DB (must NEVER appear in TEAM's export).
    service.write(
        other_team_person,
        "team/other-team-doc",
        DraftInput(
            title="Other Team Doc",
            page_type="reference",
            summary="Different team",
            tags=(),
            body="OTHER_TEAM_BODY_NEVER_LEAK",
        ),
        base_revision=0,
    )


def _split_front_matter(markdown_text: str) -> tuple[dict, str]:
    assert markdown_text.startswith("---\n")
    end = markdown_text.index("\n---\n", 4)
    meta = yaml.safe_load(markdown_text[4:end])
    body = markdown_text[end + 5 :]
    return meta, body


# -- Shared wikilink fixture tests (C09, C14) ----------------------------------


def test_shared_wikilink_and_math_fixture_cases() -> None:
    payload = json.loads(WIKILINK_FIXTURE_PATH.read_text(encoding="utf-8"))
    assert payload["cases"], "Shared wikilink fixture must contain test cases"
    for case in payload["cases"]:
        source_space = KnowledgeSpace(case["source_space"])
        actual = [
            {
                "raw": item.raw,
                "raw_target": item.raw_target,
                "label": item.label,
                "target_space": item.target_space.value,
                "target_slug": item.target_slug,
            }
            for item in extract_wikilinks(source_space, case["text"])
        ]
        assert actual == case["expected_links"], f"Mismatch in shared fixture case {case['name']!r}"

    class _MathExtractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self._capture = False
            self._buf: list[str] = []
            self.items: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_map = dict(attrs)
            if tag == "code" and "offline-inline-math" in (attr_map.get("class") or ""):
                self._capture = True
                self._buf = []

        def handle_endtag(self, tag: str) -> None:
            if tag == "code" and self._capture:
                self.items.append("".join(self._buf))
                self._capture = False

        def handle_data(self, data: str) -> None:
            if self._capture:
                self._buf.append(data)

    math_payload = json.loads(MATH_FIXTURE_PATH.read_text(encoding="utf-8"))
    assert math_payload["cases"]
    for case in math_payload["cases"]:
        rendered = render_markdown_to_static_html(
            case["text"],
            source_space=KnowledgeSpace.TEAM,
            current_rel="pages/team/sample.html",
            html_paths={},
            redirects={},
        )
        extractor = _MathExtractor()
        extractor.feed(rendered)
        assert extractor.items == case["expected_inline_math"], (
            f"Inline math mismatch in case {case['name']!r}: rendered={rendered!r}"
        )


# -- Markdown vault export, wikilinks, redirects, notes, history (A1, C08, C09) -


def test_markdown_vault_export_wikilinks_front_matter_notes_and_history(tmp_path: Path) -> None:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "kb.db")}})
    _populate_sample_store(storage)

    bundle = collect_export_bundle_from_storage(
        storage,
        team_id=TEAM,
        space=ExportSpace.ALL,
        person_id="person_alice_secret_id",
        include_archived=False,
        include_notes=True,
        include_history=True,
        exported_at_utc="2026-10-10T12:00:00Z",
    )
    files = render_export_files(bundle, ExportOptions(format=ExportFormat.MARKDOWN, space=ExportSpace.ALL))

    # Expected files: team pages + alice personal page + history + README + manifest; no archived, no bob, no other team.
    assert "README.md" in files
    assert "manifest.json" in files
    assert "team/github-release-process.md" in files
    assert "team/roadmap.md" in files
    assert "personal/roadmap.md" in files
    assert "archived/team/retired-guide.md" not in files
    assert "personal/bob-private-notes.md" not in files
    assert "team/other-team-doc.md" not in files
    assert "team/secret-pending-proposal.md" not in files
    assert "_history/team/github-release-process/rev-0001.md" in files
    assert "_history/team/github-release-process/rev-0002.md" in files
    assert "_history/team/github-release-process/rev-0003.md" in files

    # No private IDs, pending proposals, Bob's text, or other team's text anywhere in the export.
    joined_all = "\n".join(content.decode("utf-8") for content in files.values())
    for forbidden in (
        "person_alice_secret_id",
        "person_bob_secret_id",
        "agent_researcher_99",
        "BOB_PRIVATE_BODY_NEVER_LEAK",
        "OTHER_TEAM_BODY_NEVER_LEAK",
        "UNPUBLISHED_CONTRIBUTION_MARKER",
        "Already resolved note should not appear",
    ):
        assert forbidden not in joined_all

    # YAML front matter safely round-trips quotes, colons, and '---'.
    release_md = files["team/github-release-process.md"].decode("utf-8")
    meta, body = _split_front_matter(release_md)
    assert meta["title"] == 'GitHub Release Process: "v2" --- Checklist'
    assert meta["slug"] == "github-release-process"
    assert meta["space"] == "team"
    assert meta["tags"] == ["release", "ci-ops"]
    assert meta["updated_by"] == "Person"

    # Wikilink rewriting (C09): free-text, redirect, code-block preservation, unresolved links.
    assert "[[team/roadmap|Roadmap]]" in body
    assert "[[team/github-release-process|legacy-release]]" in body
    assert "`[[code-span-ignored]]`" in body
    assert "```markdown\n[[fenced-code-ignored]]\n```" in body
    assert "[[missing-runbook]]" in body
    assert "[[retired-guide]]" in body  # archived excluded -> stays unresolved

    # Open note appended with portable author label (Researcher).
    assert "## Open notes" in body
    assert "**Researcher**" in body
    assert "Verify macOS signing certificate before 0.11." in body

    # Personal page disambiguates bare [[roadmap]] vs [[team/roadmap|Team Roadmap]] + team redirect.
    personal_md = files["personal/roadmap.md"].decode("utf-8")
    _, personal_body = _split_front_matter(personal_md)
    assert "[[personal/roadmap|roadmap]]" in personal_body
    assert "[[team/roadmap|Team Roadmap]]" in personal_body
    assert "[[team/github-release-process|team/legacy-release]]" in personal_body

    # Team page free-text wikilink to GitHub Release Process.
    team_roadmap_md = files["team/roadmap.md"].decode("utf-8")
    assert "[[team/github-release-process|GitHub Release Process]]" in team_roadmap_md

    # Manifest & README report scope, page count, and truncation status.
    manifest = json.loads(files["manifest.json"].decode("utf-8"))
    assert manifest["scope"] == "all"
    assert manifest["page_count"] == 3
    assert manifest["truncated"] is False


def test_markdown_vault_includes_archived_and_respects_no_notes_and_truncation_manifest(tmp_path: Path) -> None:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "kb.db")}})
    _populate_sample_store(storage)

    bundle = collect_export_bundle_from_storage(
        storage,
        team_id=TEAM,
        space=ExportSpace.TEAM,
        include_archived=True,
        include_notes=False,
        include_history=False,
        exported_at_utc="2026-10-10T12:00:00Z",
    )
    # Mark truncated to verify README/manifest warning (C08).
    truncated_bundle = ExportBundle(
        team_id=bundle.team_id,
        space=bundle.space,
        exported_at_utc=bundle.exported_at_utc,
        pages=bundle.pages,
        redirects=bundle.redirects,
        include_archived=bundle.include_archived,
        include_notes=bundle.include_notes,
        include_history=bundle.include_history,
        truncated=True,
        page_limit=200,
        total_available_pages=260,
    )
    files = render_export_files(truncated_bundle, ExportOptions(format=ExportFormat.MARKDOWN))

    assert "archived/team/retired-guide.md" in files
    assert "archived/team/legacy-release.md" not in files  # merged source is a redirect, not a standalone archived file
    assert "personal/roadmap.md" not in files
    release_md = files["team/github-release-process.md"].decode("utf-8")
    assert "[[archived/team/retired-guide|retired-guide]]" in release_md
    assert "## Open notes" not in release_md

    readme = files["README.md"].decode("utf-8")
    manifest = json.loads(files["manifest.json"].decode("utf-8"))
    assert "200-page limit" in readme
    assert "260 available" in readme
    assert manifest["truncated"] is True
    assert manifest["page_limit"] == 200
    assert manifest["total_available_pages"] == 260


def test_personal_export_requires_person_id_and_editor_labels_are_portable(tmp_path: Path) -> None:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "kb.db")}})
    _populate_sample_store(storage)

    with pytest.raises(KnowledgeExportError, match="--person-id is required"):
        collect_export_bundle_from_storage(storage, team_id=TEAM, space=ExportSpace.PERSONAL)

    assert format_editor_label("agent", "Researcher") == "Researcher"
    assert format_editor_label("agent", "") == "Agent"
    assert format_editor_label("person", "") == "Person"
    assert format_editor_label("system", "") == "System"
    assert format_editor_label("other", "") == "Unknown"


# -- Static HTML wiki export & hostile XSS escaping (A1, C09, C10) -------------


def test_static_html_export_renders_links_blocks_and_escapes_hostile_inputs(tmp_path: Path) -> None:
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "kb.db")}})
    _populate_sample_store(storage)

    # Add a page packed with hostile XSS payloads across every field.
    repo = create_knowledge_repository(storage)
    service = KnowledgeService(repo, settings=KnowledgeSettings(), clock=lambda: NOW)
    alice = person("person_alice_secret_id")
    hostile_title = '</script><script>alert("title")</script><img src=x onerror=alert(1)>'
    service.write(
        alice,
        "team/xss-probe",
        DraftInput(
            title=hostile_title,
            page_type="reference",
            summary='Summary "</script><script>alert(2)</script>',
            tags=('tag"</script><script>alert(3)</script>',),
            body=(
                '<script>alert("body")</script>\n\n'
                '<img src="x" onerror="alert(4)">\n\n'
                '[bad link](javascript:alert(5))\n\n'
                '[bad data](data:text/html,<script>alert(6)</script>)\n\n'
                '![bad img](javascript:alert(7))\n\n'
                '![Architecture diagram](https://tracker.example.com/pixel.png)\n\n'
                '[![build](https://ci.example.com/badge.svg)](https://ci.example.com/run)\n\n'
                '[safe link](https://example.com/docs)\n\n'
                'Wikilink [[roadmap|<script>alert(8)</script>]] and missing [[<script>alert(9)</script>]].'
            ),
        ),
        base_revision=0,
        change_summary='<script>alert("rev")</script>',
    )
    service.add_note(alice, "team/xss-probe", '<script>alert("note")</script>')

    bundle = collect_export_bundle_from_storage(
        storage,
        team_id=TEAM,
        space=ExportSpace.ALL,
        person_id="person_alice_secret_id",
        include_archived=False,
        include_notes=True,
        include_history=True,
        exported_at_utc="2026-10-10T12:00:00Z",
    )
    files = render_export_files(bundle, ExportOptions(format=ExportFormat.HTML, space=ExportSpace.ALL))

    assert "index.html" in files
    assert "manifest.json" in files
    assert "assets/wiki.css" in files
    assert "assets/wiki.js" in files
    assert "pages/team/github-release-process.html" in files
    assert "pages/team/xss-probe.html" in files
    assert "pages/personal/roadmap.html" in files

    # assets/wiki.js is fixed static code with zero interpolated content.
    wiki_js = files["assets/wiki.js"].decode("utf-8")
    assert "xss-probe" not in wiki_js
    assert "alert(" not in wiki_js

    # No private IDs, pending proposals, Bob's text, or other team's text anywhere in the HTML export (C19).
    joined_html_all = "\n".join(content.decode("utf-8") for content in files.values())
    for forbidden in (
        "person_alice_secret_id",
        "person_bob_secret_id",
        "agent_researcher_99",
        "BOB_PRIVATE_BODY_NEVER_LEAK",
        "OTHER_TEAM_BODY_NEVER_LEAK",
        "UNPUBLISHED_CONTRIBUTION_MARKER",
        "Already resolved note should not appear",
    ):
        assert forbidden not in joined_html_all

    # Every HTML file carries a strict no-inline-script, img-src 'none' CSP meta tag and passes HTMLParser inspection.
    class _SafetyInspector(HTMLParser):
        def __init__(self, relpath: str) -> None:
            super().__init__()
            self.relpath = relpath
            self.scripts: list[dict[str, str | None]] = []
            self._link_depth = 0

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_map = dict(attrs)
            if tag == "a":
                self._link_depth += 1
                assert self._link_depth == 1, f"Nested <a> tag in {self.relpath}"
            if tag == "script":
                self.scripts.append(attr_map)
            if tag == "img":
                src = (attr_map.get("src") or "").strip().lower()
                assert not src.startswith(("http:", "https:")), f"Remote <img> {src!r} in {self.relpath}"
            for name, val in attrs:
                assert not name.lower().startswith("on"), f"Event handler {name} in {self.relpath}"
                assert name.lower() != "style", f"Inline style attribute blocked by CSP in {self.relpath}"
                if name.lower() in {"href", "src"} and val:
                    low = val.strip().lower()
                    assert not low.startswith(("javascript:", "vbscript:", "data:")), (
                        f"Unsafe URL {val!r} in {self.relpath}"
                    )

        def handle_endtag(self, tag: str) -> None:
            if tag == "a" and self._link_depth > 0:
                self._link_depth -= 1

    for relpath, raw_bytes in files.items():
        if not relpath.endswith(".html"):
            continue
        text = raw_bytes.decode("utf-8")
        assert 'http-equiv="Content-Security-Policy"' in text
        assert "img-src 'none'" in text
        assert "unsafe-inline" not in text
        assert "<script>alert(" not in text
        inspector = _SafetyInspector(relpath)
        inspector.feed(text)
        if relpath == "index.html":
            assert inspector.scripts == [{"src": "assets/wiki.js", "defer": None}]
        else:
            assert inspector.scripts == []

    # index.html stores filter metadata in escaped data-* attributes, never inline JSON script blocks.
    index_html = files["index.html"].decode("utf-8")
    assert '<script src="assets/wiki.js" defer></script>' in index_html
    assert 'data-space="team"' in index_html
    assert 'data-space="personal"' in index_html
    assert "&lt;/script&gt;&lt;script&gt;alert(&quot;title&quot;)&lt;/script&gt;" in index_html

    # Rich content on release process page: callout, task box without <input>, offline math & Mermaid blocks,
    # resolved relative links, redirect link, missing red-link, and backlinks from team/roadmap.
    release_html = files["pages/team/github-release-process.html"].decode("utf-8")
    assert 'class="callout callout-warning"' in release_html
    assert "LaTeX math (source)" in release_html
    assert "Mermaid diagram (source)" in release_html
    assert "offline-inline-math" in release_html
    assert "<input" not in release_html
    assert 'href="roadmap.html"' in release_html
    assert 'class="wikilink wikilink-missing"' in release_html
    assert "Linked from" in release_html
    assert "Team Roadmap" in release_html

    # Personal page links cleanly to team/roadmap and team redirect target via relative path.
    personal_html = files["pages/personal/roadmap.html"].decode("utf-8")
    assert 'href="../team/roadmap.html"' in personal_html
    assert 'href="../team/github-release-process.html"' in personal_html

    # External safe link and remote image both render as safe links with rel="noopener noreferrer" (C15).
    xss_html = files["pages/team/xss-probe.html"].decode("utf-8")
    assert 'href="https://example.com/docs" rel="noopener noreferrer"' in xss_html
    assert (
        '<a class="offline-image-link" href="https://tracker.example.com/pixel.png" rel="noopener noreferrer">'
        "Image: Architecture diagram</a>"
    ) in xss_html
    # Badge image wrapped in a link keeps the outer link target with no nested anchor (C24).
    assert (
        '<a href="https://ci.example.com/run" rel="noopener noreferrer">'
        '<span class="offline-image-inline">Image: build</span></a>'
    ) in xss_html
    assert "<img" not in xss_html

    # Markdown vault leaves remote image syntax unchanged (C15).
    md_files = render_export_files(bundle, ExportOptions(format=ExportFormat.MARKDOWN, space=ExportSpace.ALL))
    assert "![Architecture diagram](https://tracker.example.com/pixel.png)" in md_files["team/xss-probe.md"].decode("utf-8")

    # URL allowlist unit assertions.
    assert is_safe_export_url("https://example.com/a")
    assert is_safe_export_url("mailto:docs@example.com")
    assert is_safe_export_url("../team/roadmap.html")
    assert not is_safe_export_url("javascript:alert(1)")
    assert not is_safe_export_url("data:text/html,<script>alert(1)</script>")
    assert not is_safe_export_url("//evil.example.com/x")


# -- Offline config, read-only DB, and version refusal (C06) -------------------


def test_offline_cli_and_script_use_config_and_leave_sqlite_untouched(tmp_path: Path) -> None:
    instance_root = tmp_path / "instance"
    config_path = _write_instance_config(instance_root)
    config = GatewayInstanceConfig.load_for_process(config_path)
    _populate_sample_store(config.manager_storage_settings)

    db_path = Path(config.manager_storage_settings.sqlite_path)
    assert db_path.is_file()
    before_mtime = db_path.stat().st_mtime_ns
    before_size = db_path.stat().st_size

    out_dir = tmp_path / "vault_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "assistant_cli.py"),
            "knowledge",
            "export",
            "--config",
            str(config_path),
            "--output",
            str(out_dir),
            "--format",
            "markdown",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "team" / "github-release-process.md").is_file()
    assert (out_dir / EXPORT_MARKER_FILENAME).is_file()
    assert db_path.stat().st_mtime_ns == before_mtime
    assert db_path.stat().st_size == before_size

    # Standalone script writes static HTML ZIP with 0600 permissions.
    zip_out = tmp_path / "wiki.zip"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_knowledge.py"),
            "--config",
            str(config_path),
            "--output",
            str(zip_out),
            "--format",
            "html",
            "--zip",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert zip_out.is_file()
    assert stat.S_IMODE(zip_out.stat().st_mode) == 0o600
    with zipfile.ZipFile(zip_out, "r") as zf:
        names = set(zf.namelist())
        assert {"index.html", "manifest.json", "assets/wiki.css", "assets/wiki.js"} <= names


def test_offline_exporter_refuses_older_config_and_older_database_schema(tmp_path: Path) -> None:
    from runtime_settings.upgrade_policy import MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION

    # Pre-0.10 instance_config -> upgrade-order refusal (never advises migrate-config).
    pre_010_root = tmp_path / "pre_010_config_instance"
    pre_010_cfg = _write_instance_config(pre_010_root, schema_version=12)
    with pytest.raises(KnowledgeExportError, match="Run upgrades in order") as pre_exc:
        load_knowledge_export_source(pre_010_cfg)
    assert "v0.10.0" in str(pre_exc.value)

    # Supported older 0.10.x instance_config -> advises starting once or running migrate-config.
    old_root = tmp_path / "old_config_instance"
    old_cfg = _write_instance_config(old_root, schema_version=MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION)
    with pytest.raises(KnowledgeExportError, match="older schema version"):
        load_knowledge_export_source(old_cfg)

    # Database with an outdated knowledge_pages table (missing columns) -> plain upgrade error, no mutation.
    stale_db = tmp_path / "stale.db"
    with sqlite3.connect(stale_db) as conn:
        conn.execute("CREATE TABLE knowledge_pages (page_id TEXT PRIMARY KEY, team_id TEXT NOT NULL)")
        conn.commit()
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(stale_db)}})
    with pytest.raises(KnowledgeExportError, match="missing or from an older release"):
        collect_export_bundle_from_storage(storage, team_id=TEAM)


# -- Directory staging, marker rule, permissions, and failure preservation (C11)


def test_write_export_directory_marker_permissions_and_failure_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Refuses non-empty unrelated directory both with and without --overwrite.
    unrelated = tmp_path / "home_like_dir"
    unrelated.mkdir()
    important = unrelated / "important.txt"
    important.write_text("keep me", encoding="utf-8")

    with pytest.raises(KnowledgeExportError, match="not empty"):
        write_export_directory({"README.md": b"hi"}, unrelated, overwrite=False)
    with pytest.raises(KnowledgeExportError, match="knowledge export marker"):
        write_export_directory({"README.md": b"hi"}, unrelated, overwrite=True)
    assert important.read_text(encoding="utf-8") == "keep me"

    # 2. Refuses symbolic link target.
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir)
    with pytest.raises(KnowledgeExportError, match="symbolic link"):
        write_export_directory({"README.md": b"hi"}, link_dir, overwrite=True)

    # 3. Initial export creates 0700 directories and 0600 files.
    export_dir = tmp_path / "export_vault"
    write_export_directory(
        {"README.md": b"v1", "team/old-page.md": b"old", "team/kept.md": b"kept-v1"},
        export_dir,
        overwrite=False,
    )
    assert stat.S_IMODE(export_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((export_dir / "team").stat().st_mode) == 0o700
    assert stat.S_IMODE((export_dir / "README.md").stat().st_mode) == 0o600
    assert stat.S_IMODE((export_dir / "team" / "old-page.md").stat().st_mode) == 0o600

    # 4. Failed overwrite midway leaves the previous export completely intact!
    import knowledge_base.export_offline as offline_mod

    real_write = offline_mod._write_staged_file
    calls = 0

    def _fail_second_file(root: Path, parts: tuple[str, ...], content: bytes) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated disk full")
        real_write(root, parts, content)

    monkeypatch.setattr(offline_mod, "_write_staged_file", _fail_second_file)
    with pytest.raises(OSError, match="simulated disk full"):
        write_export_directory(
            {"README.md": b"v2", "team/new-page.md": b"new"},
            export_dir,
            overwrite=True,
        )
    monkeypatch.undo()
    assert (export_dir / "README.md").read_bytes() == b"v1"
    assert (export_dir / "team" / "old-page.md").read_bytes() == b"old"
    assert not (export_dir / "team" / "new-page.md").exists()

    # 5. Adding .obsidian settings is preserved across --overwrite (C17).
    obsidian_dir = export_dir / ".obsidian"
    obsidian_dir.mkdir()
    (obsidian_dir / "app.json").write_text('{"livePreview": true}\n', encoding="utf-8")

    # 6. Adding a personal note causes --overwrite to refuse and name the added file (C17).
    user_note = export_dir / "my-own-note.md"
    user_note.write_text("# My local note\n", encoding="utf-8")
    with pytest.raises(KnowledgeExportError, match="my-own-note.md"):
        write_export_directory(
            {"README.md": b"v2", "team/kept.md": b"kept-v2"},
            export_dir,
            overwrite=True,
        )
    assert user_note.read_text(encoding="utf-8") == "# My local note\n"
    assert (obsidian_dir / "app.json").is_file()

    # 7. OS metadata files (.DS_Store, Thumbs.db, desktop.ini) do not block --overwrite and are not carried over (C26).
    user_note.unlink()
    (export_dir / ".DS_Store").write_bytes(b"finder")
    (export_dir / "team" / "Thumbs.db").write_bytes(b"thumbs")
    (export_dir / "desktop.ini").write_bytes(b"desktop")
    write_export_directory(
        {"README.md": b"v2", "team/kept.md": b"kept-v2"},
        export_dir,
        overwrite=True,
    )
    assert (export_dir / "README.md").read_bytes() == b"v2"
    assert (export_dir / "team" / "kept.md").read_bytes() == b"kept-v2"
    assert not (export_dir / "team" / "old-page.md").exists()
    assert not (export_dir / ".DS_Store").exists()
    assert not (export_dir / "team" / "Thumbs.db").exists()
    assert not (export_dir / "desktop.ini").exists()
    assert (export_dir / ".obsidian" / "app.json").read_text(encoding="utf-8") == '{"livePreview": true}\n'

    # Symlink disguised with an OS metadata filename is still refused.
    (export_dir / ".DS_Store").symlink_to(export_dir / "README.md")
    with pytest.raises(KnowledgeExportError, match=".DS_Store"):
        write_export_directory({"README.md": b"v3"}, export_dir, overwrite=True)

    # 8. Fresh destination folder holding only .DS_Store is treated as empty (C31),
    # while a folder holding only a symlink named .DS_Store is still refused.
    finder_only = tmp_path / "finder_only"
    finder_only.mkdir()
    (finder_only / ".DS_Store").write_bytes(b"finder")
    write_export_directory({"README.md": b"first"}, finder_only, overwrite=False)
    assert (finder_only / "README.md").read_bytes() == b"first"
    assert not (finder_only / ".DS_Store").exists()

    finder_only_overwrite = tmp_path / "finder_only_overwrite"
    finder_only_overwrite.mkdir()
    (finder_only_overwrite / ".DS_Store").write_bytes(b"finder")
    write_export_directory({"README.md": b"first"}, finder_only_overwrite, overwrite=True)
    assert (finder_only_overwrite / "README.md").read_bytes() == b"first"
    assert not (finder_only_overwrite / ".DS_Store").exists()

    symlink_only = tmp_path / "symlink_only"
    symlink_only.mkdir()
    (symlink_only / ".DS_Store").symlink_to(finder_only / "README.md")
    with pytest.raises(KnowledgeExportError, match="not empty"):
        write_export_directory({"README.md": b"nope"}, symlink_only, overwrite=False)


def test_zip_writer_rejects_bad_slugs_size_cap_and_symlinks(tmp_path: Path) -> None:
    bad_page = ExportPage(
        space=KnowledgeSpace.TEAM,
        slug="../escape",
        title="Bad",
        page_type="reference",
        summary="",
        tags=(),
        body="x",
        status=PageStatus.ACTIVE,
        revision=1,
        created_at_utc="2026-10-10T12:00:00Z",
        updated_at_utc="2026-10-10T12:00:00Z",
        updated_by="Person",
    )
    bad_bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(bad_page,),
    )
    with pytest.raises(KnowledgeExportError, match="Unsafe page slug"):
        build_export_zip_bytes(bad_bundle, ExportOptions())

    ok_page = ExportPage(
        space=KnowledgeSpace.TEAM,
        slug="large-page",
        title="Large",
        page_type="reference",
        summary="",
        tags=(),
        body="A" * 2048,
        status=PageStatus.ACTIVE,
        revision=1,
        created_at_utc="2026-10-10T12:00:00Z",
        updated_at_utc="2026-10-10T12:00:00Z",
        updated_by="Person",
    )
    ok_bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(ok_page,),
    )
    with pytest.raises(ExportSizeLimitError, match="maximum uncompressed size limit"):
        build_export_zip_bytes(ok_bundle, ExportOptions(max_uncompressed_bytes=512))

    zip_bytes = build_export_zip_bytes(ok_bundle, ExportOptions())
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert "team/large-page.md" in zf.namelist()

    target_zip = tmp_path / "out.zip"
    link_zip = tmp_path / "link.zip"
    target_zip.write_bytes(b"existing")
    link_zip.symlink_to(target_zip)
    with pytest.raises(KnowledgeExportError, match="symbolic link"):
        write_export_zip_file(zip_bytes, link_zip, overwrite=True)
    with pytest.raises(KnowledgeExportError, match="already exists"):
        write_export_zip_file(zip_bytes, target_zip, overwrite=False)
    write_export_zip_file(zip_bytes, target_zip, overwrite=True)
    assert stat.S_IMODE(target_zip.stat().st_mode) == 0o600


# -- Table wikilinks, alignment classes, CLI failure paths, modularity (C16, C18, C21, C22)


def test_table_wikilinks_and_column_alignment_in_vault_and_html() -> None:
    roadmap = ExportPage(
        space=KnowledgeSpace.TEAM,
        slug="roadmap",
        title="Roadmap",
        page_type="reference",
        summary="",
        tags=(),
        body="Milestones.",
        status=PageStatus.ACTIVE,
        revision=1,
        created_at_utc="2026-10-10T12:00:00Z",
        updated_at_utc="2026-10-10T12:00:00Z",
        updated_by="Person",
    )
    nested_list = "\n".join(f"{'  ' * depth}- Level {depth} [[Roadmap]]" for depth in range(12))
    index_page = ExportPage(
        space=KnowledgeSpace.TEAM,
        slug="index-table",
        title="Index Table",
        page_type="reference",
        summary="",
        tags=(),
        body=(
            "| Page | Owner | Priority |\n"
            "| :--- | :---: | ---: |\n"
            "| [[Roadmap]] | ops | 1 |\n"
            "| [[roadmap|Team plan]] | ops | 2 |\n"
            "| [[roadmap\\|Escaped plan]] | ops | 3 |\n"
            "plain line\n"
            "| [[roadmap|After plain]] | ops | 4 |\n"
            "| use ` | [[roadmap|Across ticks]] | another ` |\n\n"
            "| [[roadmap|Header Plan]] | Note |\n"
            "| --- | --- |\n"
            "| item | ok |\n\n"
            "# List with `\n"
            "- use ` as quote\n"
            "- see [[Roadmap]]\n"
            "- another ` here\n\n"
            f"{nested_list}\n\n"
            "Math stays verbatim: $\\mathbb{Z}[[roadmap]]$ and block:\n\n"
            "$$\n[[Roadmap]]\n$$\n\n"
            "Indented code example:\n\n"
            "    | a | b |\n"
            "    | --- | --- |\n"
            "    | [[roadmap|Code literal]] | z |\n"
        ),
        status=PageStatus.ACTIVE,
        revision=1,
        created_at_utc="2026-10-10T12:00:00Z",
        updated_at_utc="2026-10-10T12:00:00Z",
        updated_by="Person",
    )
    bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(roadmap, index_page),
    )

    # Markdown vault escapes alias pipes on table rows (including after plain lines, headers,
    # and stray cell backticks), rewrites all 12 nested list levels, and leaves math & indented code untouched.
    vault_files = render_export_files(bundle, ExportOptions(format=ExportFormat.MARKDOWN))
    vault_md = vault_files["team/index-table.md"].decode("utf-8")
    assert "| [[team/roadmap\\|Roadmap]] | ops | 1 |" in vault_md
    assert "| [[team/roadmap\\|Team plan]] | ops | 2 |" in vault_md
    assert "| [[team/roadmap\\|Escaped plan]] | ops | 3 |" in vault_md
    assert "| [[team/roadmap\\|After plain]] | ops | 4 |" in vault_md
    assert "| use ` | [[team/roadmap\\|Across ticks]] | another ` |" in vault_md
    assert "| [[team/roadmap\\|Header Plan]] | Note |" in vault_md
    assert "- see [[team/roadmap|Roadmap]]" in vault_md
    for depth in range(12):
        assert f"- Level {depth} [[team/roadmap|Roadmap]]" in vault_md
    assert "$\\mathbb{Z}[[roadmap]]$" in vault_md
    assert "$$\n[[Roadmap]]\n$$" in vault_md
    assert "    | [[roadmap|Code literal]] | z |" in vault_md

    # Static HTML keeps exact cell counts, preserves all 12 nested list levels and math verbatim,
    # populates backlinks, and uses CSS classes instead of inline styles (C16, C21, C25, C29, C32).
    html_files = render_export_files(bundle, ExportOptions(format=ExportFormat.HTML))
    page_html = html_files["pages/team/index-table.html"].decode("utf-8")
    assert "style=" not in page_html
    assert 'class="align-left"' in page_html
    assert 'class="align-center"' in page_html
    assert 'class="align-right"' in page_html
    assert "| [[roadmap|Code literal]] | z |" in page_html
    assert "[[roadmap\\|Code literal]]" not in page_html
    for depth in range(12):
        assert f"Level {depth} " in page_html
    assert '<code class="offline-inline-math" title="LaTeX math">\\mathbb{Z}[[roadmap]]</code>' in page_html
    assert '<code class="language-latex">[[Roadmap]]</code>' in page_html
    roadmap_html = html_files["pages/team/roadmap.html"].decode("utf-8")
    assert "Index Table" in roadmap_html

    class _TableInspector(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.rows: list[int] = []
            self._current_cells: int | None = None
            self.wikilink_hrefs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_map = dict(attrs)
            if tag == "tr":
                self._current_cells = 0
            elif tag in {"th", "td"} and self._current_cells is not None:
                self._current_cells += 1
            elif tag == "a" and "wikilink" in (attr_map.get("class") or ""):
                self.wikilink_hrefs.append(attr_map.get("href") or "")

        def handle_endtag(self, tag: str) -> None:
            if tag == "tr" and self._current_cells is not None:
                self.rows.append(self._current_cells)
                self._current_cells = None

    inspector = _TableInspector()
    inspector.feed(page_html)
    assert inspector.rows == [3, 3, 3, 3, 3, 3, 3, 2, 2]
    assert inspector.wikilink_hrefs == ["roadmap.html"] * 19


def test_many_linked_images_in_one_paragraph_render_linearly_without_nested_anchors() -> None:
    """Linear linked-image tagging handles hundreds of images in one paragraph without quadratic cost (C30)."""

    count = 300
    body = " ".join(
        f"[![badge {i}](https://ci.example.com/b{i}.svg)](https://ci.example.com/r{i})"
        for i in range(count)
    )
    rendered = render_markdown_to_static_html(
        body,
        source_space=KnowledgeSpace.TEAM,
        current_rel="pages/team/badges.html",
        html_paths={},
        redirects={},
    )
    assert rendered.count('<span class="offline-image-inline">Image: badge ') == count
    assert "<img" not in rendered
    assert 'class="offline-image-link"' not in rendered


def test_trailing_whitespace_fences_and_page_render_error_wrapping(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Trailing-space/tab fences render cleanly and unexpected page errors name the page (C33)."""

    for opener in ("``` ", "```\t", "~~~ ", "~~~\t"):
        fence = opener[:3]
        page = ExportPage(
            space=KnowledgeSpace.TEAM,
            slug="fence-whitespace",
            title="Fence Whitespace",
            page_type="reference",
            summary="",
            tags=(),
            body=f"Install:\n\n{opener}\nline one\n{fence}\n\nDone.\n",
            status=PageStatus.ACTIVE,
            revision=1,
            created_at_utc="2026-10-10T12:00:00Z",
            updated_at_utc="2026-10-10T12:00:00Z",
            updated_by="Person",
        )
        bundle = ExportBundle(
            team_id=TEAM,
            space=ExportSpace.TEAM,
            exported_at_utc="2026-10-10T12:00:00Z",
            pages=(page,),
        )
        files = render_export_files(bundle, ExportOptions(format=ExportFormat.HTML))
        page_html = files["pages/team/fence-whitespace.html"].decode("utf-8")
        assert page_html.count("<pre>") == 1, f"Expected one <pre> for opener {opener!r}"
        assert "line one" in page_html

    # Unexpected exception during HTML rendering of one page is logged and wrapped with the page name.
    import knowledge_base.export_html as html_mod

    failing_page = ExportPage(
        space=KnowledgeSpace.TEAM,
        slug="broken-render-page",
        title="Broken Render",
        page_type="reference",
        summary="",
        tags=(),
        body="Hello",
        status=PageStatus.ACTIVE,
        revision=1,
        created_at_utc="2026-10-10T12:00:00Z",
        updated_at_utc="2026-10-10T12:00:00Z",
        updated_by="Person",
    )
    failing_bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(failing_page,),
    )
    monkeypatch.setattr(
        html_mod,
        "_render_page_html",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom in renderer")),
    )
    with caplog.at_level("ERROR", logger="knowledge_base.export_html"):
        with pytest.raises(KnowledgeExportError, match=r"Could not render team/broken-render-page: boom in renderer") as exc_info:
            render_export_files(failing_bundle, ExportOptions(format=ExportFormat.HTML))
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "knowledge_export_html_render_failed" in caplog.text
    assert "team/broken-render-page" in caplog.text
    monkeypatch.undo()

    # ExportSizeLimitError raised inside the wrapped render call propagates directly without re-wrapping (C39).
    monkeypatch.setattr(
        html_mod,
        "_render_page_html",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ExportSizeLimitError(64, "too big")),
    )
    with pytest.raises(ExportSizeLimitError, match="too big"):
        render_export_files(failing_bundle, ExportOptions(format=ExportFormat.HTML))
    monkeypatch.undo()

    # ExportSizeLimitError in _add also propagates directly.
    with pytest.raises(ExportSizeLimitError):
        render_export_files(
            failing_bundle,
            ExportOptions(format=ExportFormat.HTML, max_uncompressed_bytes=64),
        )

    # Markdown vault per-page render errors also wrap with '<space>/<slug>' (C39).
    import knowledge_base.exporter as exporter_mod

    monkeypatch.setattr(
        exporter_mod,
        "_render_markdown_page",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom in vault")),
    )
    with caplog.at_level("ERROR", logger="knowledge_base.exporter"):
        with pytest.raises(KnowledgeExportError, match=r"Could not render team/broken-render-page: boom in vault"):
            render_export_files(failing_bundle, ExportOptions(format=ExportFormat.MARKDOWN))
    assert "knowledge_export_vault_render_failed" in caplog.text
    monkeypatch.undo()


def test_html_export_line_endings_parity_and_stale_layout_guard(caplog: pytest.LogCaptureFixture) -> None:
    """LF, CR LF, and CR line endings render identical HTML structure, and stale layouts self-heal (C34)."""

    base_body = (
        "# Heading\n\n"
        "See [[roadmap|Plan]].\n\n"
        "| Page | Owner |\n"
        "| --- | --- |\n"
        "| [[roadmap|Row Link]] | ops |\n\n"
        "```python\n"
        "print('hello')\n"
        "```\n\n"
        "```\n"
        "plain block\n"
        "```\n\n"
        "- first item\n"
        "- second item\n"
    )
    roadmap = ExportPage(
        space=KnowledgeSpace.TEAM,
        slug="roadmap",
        title="Roadmap",
        page_type="reference",
        summary="",
        tags=(),
        body="Milestones.",
        status=PageStatus.ACTIVE,
        revision=1,
        created_at_utc="2026-10-10T12:00:00Z",
        updated_at_utc="2026-10-10T12:00:00Z",
        updated_by="Person",
    )

    observed: dict[str, tuple[int, int, int, int, int]] = {}
    for label, sep in (("lf", "\n"), ("crlf", "\r\n"), ("cr", "\r")):
        page = ExportPage(
            space=KnowledgeSpace.TEAM,
            slug="line-endings",
            title="Line Endings",
            page_type="reference",
            summary="",
            tags=(),
            body=base_body.replace("\n", sep),
            status=PageStatus.ACTIVE,
            revision=1,
            created_at_utc="2026-10-10T12:00:00Z",
            updated_at_utc="2026-10-10T12:00:00Z",
            updated_by="Person",
        )
        bundle = ExportBundle(
            team_id=TEAM,
            space=ExportSpace.TEAM,
            exported_at_utc="2026-10-10T12:00:00Z",
            pages=(roadmap, page),
        )
        html_files = render_export_files(bundle, ExportOptions(format=ExportFormat.HTML))
        page_html = html_files["pages/team/line-endings.html"].decode("utf-8")
        observed[label] = (
            page_html.count("<table>"),
            page_html.count("<pre>"),
            page_html.count("<h1>Heading</h1>"),
            page_html.count("<li>"),
            page_html.count('href="roadmap.html"'),
        )
        assert "Line Endings" in html_files["pages/team/roadmap.html"].decode("utf-8")

    assert observed["lf"] == observed["crlf"] == observed["cr"] == (1, 2, 1, 2, 2)

    # Guard: a mismatched MarkdownBlockLayout logs a warning and re-classifies cleanly.
    stale_layout = MarkdownBlockLayout(line_count=99, inline_spans=(), table_lines=frozenset())
    table_text = "| Page | Owner |\n| --- | --- |\n| [[roadmap|Plan]] | ops |"
    with caplog.at_level("WARNING", logger="knowledge_base.export_links"):
        protected = protect_table_wikilinks(table_text, layout=stale_layout)
    assert "[[roadmap\\|Plan]]" in protected
    assert "markdown_block_layout_line_count_mismatch" in caplog.text


def test_wikilink_edge_cases_and_indexed_backtick_scanner_parity() -> None:
    """Currency labels, escaped links, single-link table headers, and many backtick runs agree everywhere (C35, C36)."""

    def _page(slug: str, title: str, body: str) -> ExportPage:
        return ExportPage(
            space=KnowledgeSpace.TEAM,
            slug=slug,
            title=title,
            page_type="reference",
            summary="",
            tags=(),
            body=body,
            status=PageStatus.ACTIVE,
            revision=1,
            created_at_utc="2026-10-10T12:00:00Z",
            updated_at_utc="2026-10-10T12:00:00Z",
            updated_by="Person",
        )

    pricing_us = _page("pricing-us", "US Pricing", "US list.")
    pricing_ca = _page("pricing-ca", "CA Pricing", "CA list.")
    roadmap = _page("roadmap", "Roadmap", "Milestones.")
    unmatched_ticks = "".join(("`" * n) + "x" for n in range(1, 201))

    currency_page = _page("currency-links", "Currency Links", "Prices: [[pricing-us|US$]] and [[pricing-ca|CA$]] lists.")
    escaped_page = _page("escaped-link", "Escaped Link", r"Write \[[roadmap]] to link a page.")
    header_link_page = _page("header-link", "Header Link", "[[roadmap|Plan]]\n| --- | --- |\n| a | b |")
    ticks_page = _page("many-ticks", "Many Ticks", f"{unmatched_ticks} see [[roadmap]].")
    dollars_page = _page("many-dollars", "Many Dollars", ("$ " * 5000) + "see [[roadmap]].")
    code_spans_page = _page("many-code-spans", "Many Code Spans", ("`a` " * 5000) + "see [[roadmap]].")
    escaped_ticks_page = _page("many-escaped-ticks", "Many Escaped Ticks", (r"\` " * 5000) + "see [[roadmap]].")
    table_even_slashes_page = _page(
        "table-even-slashes",
        "Table Even Slashes",
        "| Col |\n| --- |\n| `x \\\\| [[roadmap]]` |",
    )

    bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(
            pricing_us,
            pricing_ca,
            roadmap,
            currency_page,
            escaped_page,
            header_link_page,
            ticks_page,
            dollars_page,
            code_spans_page,
            escaped_ticks_page,
            table_even_slashes_page,
        ),
    )

    vault_files = render_export_files(bundle, ExportOptions(format=ExportFormat.MARKDOWN))
    html_files = render_export_files(bundle, ExportOptions(format=ExportFormat.HTML))

    # 1. Currency labels ending in '$' resolve in vault, HTML, and backlinks.
    assert "[[team/pricing-us|US$]]" in vault_files["team/currency-links.md"].decode("utf-8")
    assert "[[team/pricing-ca|CA$]]" in vault_files["team/currency-links.md"].decode("utf-8")
    currency_html = html_files["pages/team/currency-links.html"].decode("utf-8")
    assert '<a class="wikilink" href="pricing-us.html">US$</a>' in currency_html
    assert '<a class="wikilink" href="pricing-ca.html">CA$</a>' in currency_html
    assert "Currency Links" in html_files["pages/team/pricing-us.html"].decode("utf-8")
    assert "Currency Links" in html_files["pages/team/pricing-ca.html"].decode("utf-8")

    # 2. Escaped \[[roadmap]] stays literal in vault and HTML and does not appear in backlinks.
    assert r"Write \[[roadmap]] to link a page." in vault_files["team/escaped-link.md"].decode("utf-8")
    escaped_html = html_files["pages/team/escaped-link.html"].decode("utf-8")
    assert "Write [[roadmap]] to link a page." in escaped_html
    assert 'href="roadmap.html"' not in escaped_html
    roadmap_html = html_files["pages/team/roadmap.html"].decode("utf-8")
    assert "Escaped Link" not in roadmap_html

    # 3. Single aliased wikilink above '| --- | --- |' renders as a link (not a broken table) and links back.
    assert "[[team/roadmap|Plan]]" in vault_files["team/header-link.md"].decode("utf-8")
    header_html = html_files["pages/team/header-link.html"].decode("utf-8")
    assert "<table>" not in header_html
    assert '<a class="wikilink" href="roadmap.html">Plan</a>' in header_html
    assert "Header Link" in roadmap_html

    # 4. Many distinct backtick runs, repeated '$ ', '`a` ', and escaped backticks resolve trailing wikilink linearly (C36, C37).
    for slug, title in (
        ("many-ticks", "Many Ticks"),
        ("many-dollars", "Many Dollars"),
        ("many-code-spans", "Many Code Spans"),
        ("many-escaped-ticks", "Many Escaped Ticks"),
    ):
        assert "[[team/roadmap|roadmap]]" in vault_files[f"team/{slug}.md"].decode("utf-8")
        assert '<a class="wikilink" href="roadmap.html">roadmap</a>' in html_files[f"pages/team/{slug}.html"].decode("utf-8")
        assert title in roadmap_html

    # 5. Table row code span with two backslashes before pipe stays code with no link (C38).
    assert "`x \\\\| [[roadmap]]`" in vault_files["team/table-even-slashes.md"].decode("utf-8")
    table_even_html = html_files["pages/team/table-even-slashes.html"].decode("utf-8")
    assert 'href="roadmap.html"' not in table_even_html
    assert "Table Even Slashes" not in roadmap_html


def test_cli_failure_paths_plain_oserror_empty_match_and_max_size_mb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance_root = tmp_path / "instance"
    config_path = _write_instance_config(instance_root)
    config = GatewayInstanceConfig.load_for_process(config_path)
    _populate_sample_store(config.manager_storage_settings)

    # 1. Mistyped --person-id with --space personal exits non-zero, writes no folder, names args and '/user list' (C18).
    missing_out = tmp_path / "should_not_exist"
    proc_empty = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "assistant_cli.py"),
            "knowledge",
            "export",
            "--config",
            str(config_path),
            "--output",
            str(missing_out),
            "--space",
            "personal",
            "--person-id",
            "person_typo_does_not_exist",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_empty.returncode != 0
    assert not missing_out.exists()
    assert "person_typo_does_not_exist" in proc_empty.stderr
    assert "/user list" in proc_empty.stderr
    assert "Traceback" not in proc_empty.stderr

    # 1b. Mistyped --person-id with --space all reports per-space counts and warns on stderr (C23).
    all_typo_out = tmp_path / "all_typo_out"
    proc_all_typo = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "assistant_cli.py"),
            "knowledge",
            "export",
            "--config",
            str(config_path),
            "--output",
            str(all_typo_out),
            "--space",
            "all",
            "--person-id",
            "person_typo_does_not_exist",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_all_typo.returncode == 0
    assert "Exported 2 team and 0 personal page(s)" in proc_all_typo.stdout
    assert "person_typo_does_not_exist" in proc_all_typo.stderr
    assert "/user list" in proc_all_typo.stderr

    all_ok_out = tmp_path / "all_ok_out"
    proc_all_ok = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "assistant_cli.py"),
            "knowledge",
            "export",
            "--config",
            str(config_path),
            "--output",
            str(all_ok_out),
            "--space",
            "all",
            "--person-id",
            "person_alice_secret_id",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_all_ok.returncode == 0
    assert "Exported 2 team and 1 personal page(s)" in proc_all_ok.stdout
    assert proc_all_ok.stderr == ""

    # 1c. Output folder refusal fails before reading the database (C27).
    import knowledge_base.export_offline as offline_mod

    busy_dir = tmp_path / "already_occupied"
    busy_dir.mkdir()
    (busy_dir / "keep.txt").write_text("data", encoding="utf-8")
    monkeypatch.setattr(
        offline_mod,
        "collect_export_bundle_from_storage",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should fail before reading DB")),
    )
    with pytest.raises(KnowledgeExportError, match="not empty"):
        export_knowledge_offline(
            storage_settings=load_knowledge_export_source(config_path)[0],
            team_id="team-1",
            output_path=busy_dir,
            options=ExportOptions(),
            overwrite=False,
        )
    monkeypatch.undo()

    # 2. Unwritable parent directory and unreadable config report accurate plain errors with zero traceback (C18, C27).
    if os.geteuid() != 0:
        locked_parent = tmp_path / "locked_parent"
        locked_parent.mkdir(mode=0o500)
        try:
            proc_perm = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "assistant_cli.py"),
                    "knowledge",
                    "export",
                    "--config",
                    str(config_path),
                    "--output",
                    str(locked_parent / "vault_out"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc_perm.returncode != 0
            assert "Traceback" not in proc_perm.stderr
            assert "Cannot write export" in proc_perm.stderr
        finally:
            locked_parent.chmod(0o700)

        unreadable_cfg = tmp_path / "unreadable_config.yaml"
        unreadable_cfg.write_text("schema_version: 2\n", encoding="utf-8")
        unreadable_cfg.chmod(0o000)
        try:
            proc_read = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "assistant_cli.py"),
                    "knowledge",
                    "export",
                    "--config",
                    str(unreadable_cfg),
                    "--output",
                    str(tmp_path / "never_written"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc_read.returncode != 0
            assert "Traceback" not in proc_read.stderr
            assert "Cannot read" in proc_read.stderr
            assert "Cannot write" not in proc_read.stderr
        finally:
            unreadable_cfg.chmod(0o600)

        # 2b. Unreadable database file reports permission denied, not "not found yet" (C31).
        db_path = Path(config.manager_storage_settings.sqlite_path)
        db_mode_before = stat.S_IMODE(db_path.stat().st_mode)
        db_path.chmod(0o000)
        try:
            proc_db_perm = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "assistant_cli.py"),
                    "knowledge",
                    "export",
                    "--config",
                    str(config_path),
                    "--output",
                    str(tmp_path / "db_perm_out"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc_db_perm.returncode != 0
            assert "Traceback" not in proc_db_perm.stderr
            assert "permission denied" in proc_db_perm.stderr.lower()
            assert "not found yet" not in proc_db_perm.stderr.lower()
        finally:
            db_path.chmod(db_mode_before)

        # 2c. Cleanly stopped DB (no -wal/-shm side files) in a read-only folder gives actionable guidance (C31).
        stopped_dir = tmp_path / "stopped_readonly_dir"
        stopped_dir.mkdir()
        stopped_db = stopped_dir / "stopped.db"
        stopped_storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(stopped_db)}})
        _populate_sample_store(stopped_storage)
        with sqlite3.connect(stopped_db) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for suffix in ("-wal", "-shm"):
            side = Path(f"{stopped_db}{suffix}")
            if side.exists():
                side.unlink()
        stopped_dir.chmod(0o500)
        try:
            with pytest.raises(KnowledgeExportError, match="must be writable when the instance is stopped"):
                collect_export_bundle_from_storage(stopped_storage, team_id=TEAM)
        finally:
            stopped_dir.chmod(0o700)

    # 3. --max-size-mb enforces a configurable cap naming the flag, while offline CLI defaults to unlimited (C18).
    repo = create_knowledge_repository(config.manager_storage_settings)
    svc = KnowledgeService(repo, settings=KnowledgeSettings(), clock=lambda: NOW)
    alice = person("person_alice_secret_id")
    big_chunk = "B" * 20_000
    for idx in range(55):
        svc.write(
            alice,
            f"team/large-doc-{idx:02d}",
            DraftInput(title=f"Large Doc {idx}", page_type="reference", summary="", tags=(), body=big_chunk),
            base_revision=0,
        )

    capped_out = tmp_path / "capped_out"
    proc_cap = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "assistant_cli.py"),
            "knowledge",
            "export",
            "--config",
            str(config_path),
            "--output",
            str(capped_out),
            "--max-size-mb",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cap.returncode != 0
    assert "--max-size-mb" in proc_cap.stderr
    assert "Traceback" not in proc_cap.stderr
    assert not capped_out.exists()

    unlimited_out = tmp_path / "unlimited_out"
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "assistant_cli.py"),
            "knowledge",
            "export",
            "--config",
            str(config_path),
            "--output",
            str(unlimited_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert (unlimited_out / "team" / "large-doc-00.md").is_file()


def test_exporter_prechecks_raw_size_before_rendering(monkeypatch: pytest.MonkeyPatch) -> None:
    """Oversized bundles fail with ExportSizeLimitError before invoking Markdown or HTML renderers (C45)."""

    import knowledge_base.exporter as exporter_mod

    def _forbid_render(*_args, **_kwargs):
        raise AssertionError("Renderer must not run when raw page bytes already exceed the size limit.")

    monkeypatch.setattr(exporter_mod, "render_markdown_vault_files", _forbid_render)
    monkeypatch.setattr(exporter_mod, "render_static_html_files", _forbid_render)

    big_page = ExportPage(
        space=KnowledgeSpace.TEAM,
        slug="huge",
        title="Huge",
        page_type="reference",
        summary="",
        tags=(),
        body="X" * 4096,
        status=PageStatus.ACTIVE,
        revision=1,
        created_at_utc="2026-10-10T12:00:00Z",
        updated_at_utc="2026-10-10T12:00:00Z",
        updated_by="Person",
    )
    bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(big_page,),
    )
    for fmt in (ExportFormat.MARKDOWN, ExportFormat.HTML):
        with pytest.raises(ExportSizeLimitError):
            render_export_files(
                bundle,
                ExportOptions(format=fmt, max_uncompressed_bytes=1024),
            )


def test_exporter_core_module_avoids_offline_storage_and_cli_imports() -> None:
    import ast

    source = (REPO_ROOT / "knowledge_base" / "exporter.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & {"sqlite3", "argparse", "storage", "assistant_gateway", "shutil", "tempfile"})


def test_static_html_and_wikilink_extraction_handle_footnotes_consistently() -> None:
    """Footnotes match ids to definitions, deduplicate repeats, link anchors, and match browser parser (C57, C63)."""

    from knowledge_base.export_html import _STATIC_WIKI_CSS, render_markdown_to_static_html
    from knowledge_base.export_links import extract_wikilinks

    body = (
        "Claim two.[^src] Claim one.[^1] Claim three.[^3] Missing.[^missing]\n\n"
        "[^1]: https://example.test/source\n"
        "[^src]: [[roadmap]]\n"
        "[^3]: See the [[roadmap|Roadmap]] for details.\n"
        "[^1]: Duplicate ignored.\n"
    )
    links = extract_wikilinks(KnowledgeSpace.TEAM, body)
    assert [(link.target_slug, link.label) for link in links] == [
        ("roadmap", "roadmap"),
        ("roadmap", "Roadmap"),
    ]

    rendered = render_markdown_to_static_html(
        body,
        source_space=KnowledgeSpace.TEAM,
        current_rel="pages/team/overview.html",
        html_paths={(KnowledgeSpace.TEAM, "roadmap"): "pages/team/roadmap.html"},
        redirects={},
    )
    assert '<sup class="footnote-ref"><a href="#fn-1">[1]</a></sup>' in rendered
    assert '<sup class="footnote-ref"><a href="#fn-src">[src]</a></sup>' in rendered
    assert '<sup class="footnote-ref"><a href="#fn-3">[3]</a></sup>' in rendered
    assert '<sup class="footnote-ref footnote-ref-missing">[missing]</sup>' in rendered
    assert '<section class="offline-footnotes"><ul class="footnote-list">' in rendered
    assert 'id="fn-1" data-footnote-def="1"><span class="footnote-label">[1]</span> https://example.test/source</li>' in rendered
    assert 'id="fn-src" data-footnote-def="src"><span class="footnote-label">[src]</span> <a class="wikilink" href="roadmap.html">roadmap</a></li>' in rendered
    assert 'id="fn-3" data-footnote-def="3"><span class="footnote-label">[3]</span> See the <a class="wikilink" href="roadmap.html">Roadmap</a> for details.</li>' in rendered
    assert "Duplicate ignored." not in rendered
    assert "%5B%5Broadmap%5D%5D" not in rendered
    assert ".offline-footnotes" in _STATIC_WIKI_CSS and ".footnote-label" in _STATIC_WIKI_CSS


def test_static_html_data_images_use_placeholder_and_unfinished_footnotes_render_literally() -> None:
    """data: images emit compact placeholders, data: links emit no anchor, and unfinished [^ stays literal (C62, C63, C67)."""

    from knowledge_base.export_html import render_markdown_to_static_html

    payload = "A" * 2048
    body = (
        f"![Chart](data:image/png;base64,{payload})\n\n"
        f"![Svg](data:image/svg+xml;base64,{payload})\n\n"
        f"[BadLink](data:image/png;base64,{payload})\n\n"
        "[BadHtml](data:text/html,<script>alert(1)</script>)\n"
    )
    rendered = render_markdown_to_static_html(
        body,
        source_space=KnowledgeSpace.TEAM,
        current_rel="pages/team/images.html",
        html_paths={},
        redirects={},
    )
    assert '<span class="offline-image-blocked">Image: Chart</span>' in rendered
    assert '<span class="offline-image-blocked">Image: Svg</span>' in rendered
    assert payload not in rendered
    assert "<a " not in rendered
    assert "<script>" not in rendered

    unfinished = render_markdown_to_static_html(
        "[^" * 2_000,
        source_space=KnowledgeSpace.TEAM,
        current_rel="pages/team/perf.html",
        html_paths={},
        redirects={},
    )
    assert "[^" * 2_000 in unfinished
    assert "<sup " not in unfinished


def test_is_safe_export_url_rejects_backslash_prefixes() -> None:
    """F15: Static HTML URL allowlist rejects protocol-relative and backslash-prefixed URLs."""

    assert is_safe_export_url("https://example.test/docs") is True
    assert is_safe_export_url("pages/team/home.html") is True
    assert is_safe_export_url("//evil.example/x") is False
    assert is_safe_export_url("/\\evil.example/x") is False
    assert is_safe_export_url("\\evil.example/x") is False
    assert is_safe_export_url("\\\\evil.example\\share") is False


def test_overwrite_retains_backup_on_concurrent_user_note_and_carries_latest_obsidian(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """F11: --overwrite copies .obsidian after the swap and keeps backup when a note appears during staging."""

    import knowledge_base.export_offline as offline_mod

    vault_dir = tmp_path / "vault"
    initial_files = {"team/home.md": b"# Home v1\n", "README.md": b"v1\n"}
    offline_mod.write_export_directory(initial_files, vault_dir, overwrite=False)

    obs_dir = vault_dir / ".obsidian"
    obs_dir.mkdir(mode=0o700)
    (obs_dir / "workspace.json").write_text('{"state": "before-staging"}', encoding="utf-8")

    # Case 1: Only .obsidian/workspace.json changes during staging -> latest .obsidian copied, backup removed.
    real_write = offline_mod._write_staged_file
    injected = {"done": False}

    def _update_obsidian_mid_staging(root: Path, parts: tuple[str, ...], content: bytes) -> None:
        real_write(root, parts, content)
        if not injected["done"] and parts == ("team", "home.md"):
            injected["done"] = True
            (obs_dir / "workspace.json").write_text('{"state": "updated-during-staging"}', encoding="utf-8")

    monkeypatch.setattr(offline_mod, "_write_staged_file", _update_obsidian_mid_staging)
    offline_mod.write_export_directory({"team/home.md": b"# Home v2\n", "README.md": b"v2\n"}, vault_dir, overwrite=True)
    monkeypatch.undo()

    assert (vault_dir / "team" / "home.md").read_text(encoding="utf-8") == "# Home v2\n"
    assert (vault_dir / ".obsidian" / "workspace.json").read_text(encoding="utf-8") == '{"state": "updated-during-staging"}'
    leftover_backups = [p for p in tmp_path.iterdir() if ".ua-export-old-" in p.name]
    assert leftover_backups == []

    # Case 2: User adds a new note AND Obsidian updates workspace.json during staging -> backup kept + warned!
    injected_note = {"done": False}

    def _add_note_mid_staging(root: Path, parts: tuple[str, ...], content: bytes) -> None:
        real_write(root, parts, content)
        if not injected_note["done"] and parts == ("team", "home.md"):
            injected_note["done"] = True
            (vault_dir / "my-unsaved-note.md").write_text("Important user draft", encoding="utf-8")
            (vault_dir / ".obsidian" / "workspace.json").write_text('{"state": "latest-v3"}', encoding="utf-8")

    monkeypatch.setattr(offline_mod, "_write_staged_file", _add_note_mid_staging)
    with caplog.at_level(logging.WARNING, logger="knowledge_base.export_offline"):
        offline_mod.write_export_directory(
            {"team/home.md": b"# Home v3\n", "README.md": b"v3\n"}, vault_dir, overwrite=True
        )
    monkeypatch.undo()

    assert (vault_dir / "team" / "home.md").read_text(encoding="utf-8") == "# Home v3\n"
    assert (vault_dir / ".obsidian" / "workspace.json").read_text(encoding="utf-8") == '{"state": "latest-v3"}'
    backups = [p for p in tmp_path.iterdir() if ".ua-export-old-" in p.name]
    assert len(backups) == 1
    assert (backups[0] / "my-unsaved-note.md").read_text(encoding="utf-8") == "Important user draft"
    assert "knowledge_export_backup_retained" in caplog.text
    assert "my-unsaved-note.md" in caplog.text
    assert "Move any files you want to keep into" in caplog.text
    assert f"then delete {backups[0]}" in caplog.text


def test_markdown_vault_export_merges_design_front_matter_into_single_block() -> None:
    """A9 + C23: Markdown export keeps one front-matter block, preserves design & unreadable comments, and keeps prose."""

    from knowledge_base.exporter import ExportRevision
    from visual_language import parse_front_matter

    designed_body = (
        "---\n"
        "title: Author title should be overridden\n"
        "owner: Platform\n"
        "design:\n"
        "  style: blueprint\n"
        "  accent: cyan\n"
        "  cover: grid\n"
        "  type: technical\n"
        "  layout: reference\n"
        "---\n\n"
        "# Network\n\nSee [[Target Page]]."
    )
    unreadable_body = "---\ntags: &t [alpha, beta]\naliases: *t\n---\n\nUnreadable fm body."
    prose_with_u2028 = (
        "---\n"
        "Intro paragraph with stray\u2028char.\n\n"
        "Second paragraph.\n"
        "---\n"
        "Rest of page."
    )
    bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        include_history=True,
        pages=(
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="network",
                title="Authoritative Network Title",
                page_type="reference",
                summary="Topology",
                tags=("ops",),
                body=designed_body,
                status=PageStatus.ACTIVE,
                revision=2,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Person",
                revisions=(
                    ExportRevision(
                        revision=1,
                        title="Authoritative Network Title",
                        page_type="reference",
                        summary="Initial",
                        tags=("ops",),
                        body=designed_body,
                        status=PageStatus.ACTIVE,
                        change_kind="create",
                        change_summary="Initial",
                        author="Person",
                        created_at_utc="2026-10-09T12:00:00Z",
                    ),
                ),
            ),
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="target-page",
                title="Target Page",
                page_type="reference",
                summary="",
                tags=(),
                body="Target body.",
                status=PageStatus.ACTIVE,
                revision=1,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Person",
            ),
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="legacy-anchor",
                title="Legacy Anchor",
                page_type="note",
                summary="",
                tags=(),
                body=unreadable_body,
                status=PageStatus.ACTIVE,
                revision=1,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Person",
            ),
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="stray-prose",
                title="Stray Prose",
                page_type="note",
                summary="",
                tags=(),
                body=prose_with_u2028,
                status=PageStatus.ACTIVE,
                revision=1,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Person",
            ),
        ),
    )
    files = render_export_files(bundle, ExportOptions(format=ExportFormat.MARKDOWN, include_history=True))

    # 1. Designed page & history revision each have exactly one front-matter block keeping design + author keys,
    #    with exporter-replaced page keys preserved as YAML comments (C30).
    for relpath in ("team/network.md", "_history/team/network/rev-0001.md"):
        md_text = files[relpath].decode("utf-8")
        assert md_text.startswith("---\n")
        assert md_text.count("\n---\n") == 1
        md_header = md_text.split("\n---\n", 1)[0]
        assert "# page front matter keys replaced by the export:" in md_header
        assert "# title: Author title should be overridden" in md_header
        parsed = parse_front_matter(md_text)
        assert parsed.has_front_matter and parsed.unreadable_reason is None
        assert parsed.data["title"] == "Authoritative Network Title"
        assert parsed.data["owner"] == "Platform"
        assert parsed.data["design"] == {
            "style": "blueprint",
            "accent": "cyan",
            "cover": "grid",
            "type": "technical",
            "layout": "reference",
        }
        assert "[[team/target-page|Target Page]]" in parsed.body

    # 2. Unreadable YAML mapping front matter is preserved as YAML comments inside the single block (C23).
    legacy_md = files["team/legacy-anchor.md"].decode("utf-8")
    assert legacy_md.count("\n---\n") == 1
    header = legacy_md.split("\n---\n", 1)[0]
    assert "# original front matter, not readable by this version:" in header
    assert "# tags: &t [alpha, beta]" in header
    assert "# aliases: *t" in header
    assert "Unreadable fm body." in legacy_md

    # 3. Ordinary prose between horizontal rules with a stray U+2028 is never dropped (C23).
    prose_md = files["team/stray-prose.md"].decode("utf-8")
    assert "Intro paragraph with stray\u2028char." in prose_md
    assert "Rest of page." in prose_md


def test_static_html_export_strips_design_front_matter_and_renders_ua_components() -> None:
    """A9: Offline HTML never shows design front matter as text and renders ua-* components safely offline."""

    designed_body = (
        "---\n"
        "related: \"[[target-page]]\"\n"
        "design:\n"
        "  style: editorial\n"
        "  accent: vermilion\n"
        "---\n\n"
        "# Editorial Note\n\n"
        "```ua-callout\n"
        "tone: tip\n"
        "title: Offline safe\n"
        "body: Rendered without inline scripts.\n"
        "```\n\n"
        "```ua-figure\n"
        "src: data:image/png;base64,iVBORw0KGgo=\n"
        "alt: Architecture diagram\n"
        "caption: Offline figure placeholder\n"
        "```\n\n"
        "```ua-unknown\n"
        "body: falls back to code block\n"
        "```\n"
    )
    bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="editorial-note",
                title="Editorial Note",
                page_type="guide",
                summary="",
                tags=(),
                body=designed_body,
                status=PageStatus.ACTIVE,
                revision=1,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Person",
            ),
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="target-page",
                title="Target Page",
                page_type="note",
                summary="",
                tags=(),
                body="Target body.",
                status=PageStatus.ACTIVE,
                revision=1,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Person",
            ),
        ),
    )
    files = render_export_files(bundle, ExportOptions(format=ExportFormat.HTML))
    page_html = files["pages/team/editorial-note.html"].decode("utf-8")
    target_html = files["pages/team/target-page.html"].decode("utf-8")

    # Design and metadata front matter are never displayed as text.
    assert "style: editorial" not in page_html
    assert "accent: vermilion" not in page_html
    assert "related:" not in page_html
    # Valid ua-callout and ua-figure render cleanly; offline figure emits no <img> under img-src 'none'.
    assert 'data-vl-component="callout"' in page_html
    assert "Offline safe" in page_html
    assert 'data-vl-component="figure"' in page_html
    assert "Offline figure placeholder" in page_html
    assert "<img" not in page_html.lower()
    # Unknown ua-* block falls back cleanly to an escaped code block.
    assert "falls back to code block" in page_html
    # C31: Front-matter [[target-page]] still counts as a backlink on target-page
    # while staying hidden in editorial-note's rendered HTML.
    assert "Editorial Note" in target_html


def test_static_html_export_renders_checklist_and_status_in_text_with_valid_css_parts() -> None:
    """C29: Offline HTML checklist/timeline/infobox preserve state in plain text and wiki.css matches emitted parts."""
    import re as _re

    component_body = (
        "```ua-checklist\n"
        "title: Launch gate\n"
        "items:\n"
        "  - text: Verify backup\n"
        "    checked: true\n"
        "  - text: Announce rollout\n"
        "    checked: false\n"
        "```\n\n"
        "```ua-timeline\n"
        "title: Rollout\n"
        "items:\n"
        "  - date: 2026-10-09\n"
        "    title: Canary\n"
        "    status: done\n"
        "  - date: 2026-10-10\n"
        "    title: Full release\n"
        "    status: current\n"
        "```\n\n"
        "```ua-infobox\n"
        "title: Service\n"
        "rows:\n"
        "  - label: Release\n"
        "    value: v2.4\n"
        "    status: warning\n"
        "```\n\n"
        "```ua-stats\n"
        "columns: 2\n"
        "items:\n"
        "  - label: Latency\n"
        "    value: 14ms\n"
        "    detail: -3ms\n"
        "    trend: down\n"
        "```\n"
    )
    bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="launch-gate",
                title="Launch Gate",
                page_type="guide",
                summary="",
                tags=(),
                body=component_body,
                status=PageStatus.ACTIVE,
                revision=1,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Person",
            ),
        ),
    )
    files = render_export_files(bundle, ExportOptions(format=ExportFormat.HTML))
    page_html = files["pages/team/launch-gate.html"].decode("utf-8")
    wiki_css = files["assets/wiki.css"].decode("utf-8")

    # Strip tags to check plain text / screen-reader / copy-paste state preservation.
    plain_text = _re.sub(r"<[^>]+>", " ", page_html)
    assert "✓" in plain_text and "Done" in plain_text
    assert "☐" in plain_text and "Not done" in plain_text
    assert "Verify backup" in plain_text and "Announce rollout" in plain_text
    assert "Current" in plain_text and "Warning" in plain_text

    # Checked and unchecked items have distinct rendered text.
    items = _re.findall(r'<li data-vl-part="item"[^>]*>.*?</li>', page_html, _re.DOTALL)
    assert len(items) == 2
    checked_text = _re.sub(r"<[^>]+>", " ", items[0])
    unchecked_text = _re.sub(r"<[^>]+>", " ", items[1])
    assert "✓" in checked_text and "Done" in checked_text
    assert "☐" in unchecked_text and "Not done" in unchecked_text
    assert checked_text != unchecked_text

    # Offline CSS targets real parts and attribute states (no stale tile/check/meta selectors).
    for stale in ('data-vl-part="tile"', 'data-vl-part="check"', 'data-vl-part="meta"'):
        assert stale not in wiki_css
    for expected in ('data-vl-checked="true"', 'data-vl-status="warning"', 'data-vl-trend="down"', 'data-vl-cols="2"'):
        assert expected in wiki_css


def test_markdown_export_rewrites_front_matter_wikilinks_and_preserves_comments() -> None:
    """F18: Markdown export rewrites wikilinks in readable front matter and preserves YAML comments."""

    from knowledge_base.exporter import ExportRevision

    page_body = (
        "---\n"
        "# reviewed quarterly\n"
        'related: "[[old-release]]" # redirect target\n'
        "see_also:\n"
        '  - "[[old-release|Old Release]]"\n'
        "---\n\n"
        "See [[old-release]].\n"
    )
    bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-10-10T12:00:00Z",
        pages=(
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="deploy",
                title="Deploy",
                page_type="guide",
                summary="",
                tags=(),
                body=page_body,
                status=PageStatus.ACTIVE,
                revision=2,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Alice",
                revisions=(
                    ExportRevision(
                        revision=1,
                        title="Deploy",
                        page_type="guide",
                        summary="",
                        tags=(),
                        body=page_body,
                        status=PageStatus.ACTIVE,
                        author="Alice",
                        change_kind="create",
                        change_summary="Initial",
                        created_at_utc="2026-10-09T12:00:00Z",
                    ),
                ),
            ),
            ExportPage(
                space=KnowledgeSpace.TEAM,
                slug="release",
                title="Release",
                page_type="guide",
                summary="",
                tags=(),
                body="Current release page.\n",
                status=PageStatus.ACTIVE,
                revision=1,
                created_at_utc="2026-10-09T12:00:00Z",
                updated_at_utc="2026-10-10T12:00:00Z",
                updated_by="Alice",
            ),
        ),
        redirects={(KnowledgeSpace.TEAM, "old-release"): (KnowledgeSpace.TEAM, "release")},
        include_history=True,
    )

    files = render_export_files(
        bundle,
        ExportOptions(format=ExportFormat.MARKDOWN, include_history=True),
    )
    for key in ("team/deploy.md", "_history/team/deploy/rev-0001.md"):
        rendered = files[key].decode("utf-8")
        meta, body = _split_front_matter(rendered)
        assert meta["related"] == "[[team/release|old-release]]"
        assert meta["see_also"] == ["[[team/release|Old Release]]"]
        assert "[[team/release|old-release]]" in body
        front_block = rendered.split("\n---\n", 1)[0]
        assert "# reviewed quarterly" in front_block
        assert "# redirect target" in front_block

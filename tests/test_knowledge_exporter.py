"""Tests for the open-format Knowledge Base exporter (A1, C06, C08, C09, C10, C11, C14)."""

from __future__ import annotations

from html.parser import HTMLParser
import io
import json
import os
import sqlite3
import stat
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from assistant_gateway.config import GatewayInstanceConfig, INSTANCE_CONFIG_SCHEMA_VERSION
from knowledge_base.export_html import is_safe_export_url
from knowledge_base.export_links import extract_wikilinks
from knowledge_base.exporter import (
    EXPORT_MARKER_FILENAME,
    ExportBundle,
    ExportFormat,
    ExportOptions,
    ExportPage,
    ExportSpace,
    KnowledgeExportError,
    build_export_zip_bytes,
    collect_export_bundle_from_storage,
    collect_offline_export_bundle,
    export_knowledge_offline,
    format_editor_label,
    render_export_files,
    write_export_directory,
    write_export_zip_file,
)
from knowledge_base.records import KnowledgeActor
from knowledge_base.service import DraftInput, KnowledgeService
from knowledge_base.vocabulary import ActorKind, KnowledgeSpace, NoteStatus, PageStatus
from runtime_settings.knowledge import KnowledgeSettings
from storage.config import resolve_storage_settings
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import NOW, TEAM, agent, person

REPO_ROOT = Path(__file__).resolve().parent.parent
WIKILINK_FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "knowledge_wikilinks.json"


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


def test_shared_wikilink_fixture_cases() -> None:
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

    # Every HTML file carries a strict no-inline-script CSP meta tag and passes DOM-level HTMLParser inspection.
    class _SafetyInspector(HTMLParser):
        def __init__(self, relpath: str) -> None:
            super().__init__()
            self.relpath = relpath
            self.scripts: list[dict[str, str | None]] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_map = dict(attrs)
            if tag == "script":
                self.scripts.append(attr_map)
            for name, val in attrs:
                assert not name.lower().startswith("on"), f"Event handler {name} in {self.relpath}"
                if name.lower() in {"href", "src"} and val:
                    low = val.strip().lower()
                    assert not low.startswith(("javascript:", "vbscript:", "data:")), (
                        f"Unsafe URL {val!r} in {self.relpath}"
                    )

    for relpath, raw_bytes in files.items():
        if not relpath.endswith(".html"):
            continue
        text = raw_bytes.decode("utf-8")
        assert 'http-equiv="Content-Security-Policy"' in text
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

    # External safe link gets rel="noopener noreferrer".
    xss_html = files["pages/team/xss-probe.html"].decode("utf-8")
    assert 'href="https://example.com/docs" rel="noopener noreferrer"' in xss_html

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
    old_root = tmp_path / "old_config_instance"
    old_cfg = _write_instance_config(old_root, schema_version=1)
    with pytest.raises(KnowledgeExportError, match="older schema version"):
        collect_offline_export_bundle(old_cfg)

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
    import knowledge_base.exporter as exporter_mod

    real_write = exporter_mod._write_staged_file
    calls = 0

    def _fail_second_file(root: Path, parts: tuple[str, ...], content: bytes) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated disk full")
        real_write(root, parts, content)

    monkeypatch.setattr(exporter_mod, "_write_staged_file", _fail_second_file)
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

    # 5. Successful --overwrite replaces the previous export and removes deleted pages.
    write_export_directory(
        {"README.md": b"v2", "team/kept.md": b"kept-v2"},
        export_dir,
        overwrite=True,
    )
    assert (export_dir / "README.md").read_bytes() == b"v2"
    assert (export_dir / "team" / "kept.md").read_bytes() == b"kept-v2"
    assert not (export_dir / "team" / "old-page.md").exists()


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
    with pytest.raises(KnowledgeExportError, match="maximum uncompressed size limit"):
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

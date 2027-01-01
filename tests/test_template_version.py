"""Tests for scripts/template_version.py.

Uses only the standard library and local temporary Git repositories, so it
runs offline with `python3 -m unittest` (and pytest collects it too).
"""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "template_version.py"

_spec = importlib.util.spec_from_file_location("template_version", SCRIPT)
tv = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tv
_spec.loader.exec_module(tv)

AT = "@"
TEST_AUTHOR = "example-owner"
TEST_EMAIL = f"1000+example-owner{AT}users.noreply.github.com"


def _git(cwd: Path, *args: str) -> str:
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = TEST_AUTHOR
    env["GIT_AUTHOR_EMAIL"] = TEST_EMAIL
    env["GIT_COMMITTER_NAME"] = TEST_AUTHOR
    env["GIT_COMMITTER_EMAIL"] = TEST_EMAIL
    env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout.decode("utf-8").strip()


def _init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    _git(path, "config", "user.name", TEST_AUTHOR)
    _git(path, "config", "user.email", TEST_EMAIL)
    _git(path, "config", "commit.gpgSign", "false")
    _git(path, "config", "tag.gpgSign", "false")


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class UnitTests(unittest.TestCase):
    def test_semver_parsing_and_ordering(self) -> None:
        ordered = [
            "0.1.0",
            "1.0.0-alpha.1",
            "1.0.0-alpha.2",
            "1.0.0-alpha.10",
            "1.0.0-beta",
            "1.0.0",
            "v1.0.1",
            "1.2.0",
            "2.0.0",
        ]
        parsed = [tv.SemVer.parse(v) for v in ordered]
        self.assertEqual(parsed, sorted(parsed))
        self.assertEqual(str(tv.SemVer.parse("v1.2.3+build.9")), "1.2.3")

        for bad in ("", "1.2", "v1.2.3.4", "01.0.0", "latest"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tv.SemVer.parse(bad)

    def test_normalize_repo_url(self) -> None:
        expected = "github.com/example-owner/template-repo"
        variants = [
            "https://github.com/example-owner/template-repo",
            "https://github.com/example-owner/template-repo/",
            "https://github.com/example-owner/template-repo.git",
            f"git{AT}github.com:example-owner/template-repo.git",
            f"ssh://git{AT}github.com/example-owner/template-repo.git",
            "HTTPS://GitHub.com/Example-Owner/Template-Repo.git",
        ]
        for url in variants:
            with self.subTest(url=url):
                self.assertEqual(tv.normalize_repo_url(url), expected)

    def test_extract_changelog_between(self) -> None:
        changelog = (
            "# Template Changelog\n\n"
            "## [1.2.0] - 2026-12-20\n"
            "- Added foo\n\n"
            "## [1.1.0] - 2026-12-19\n"
            "- Added bar\n\n"
            "## [1.0.0] - 2026-12-18\n"
            "- Initial release\n"
        )
        between = tv.extract_changelog_between(changelog, "1.0.0", "1.2.0")
        self.assertIn("Added foo", between)
        self.assertIn("Added bar", between)
        self.assertNotIn("Initial release", between)
        self.assertTrue(tv.changelog_has_version(changelog, "1.1.0"))
        self.assertFalse(tv.changelog_has_version(changelog, "2.0.0"))

    def test_manifest_rejects_boolean_and_non_finite_numeric_fields(self) -> None:
        base = {
            "schema_version": 1,
            "template_version": "1.0.0",
            "template_repo": "https://github.com/example-owner/template-repo",
            "template_branch": "main",
            "check_interval_hours": 48,
            "files": {"managed": [], "hybrid": [], "starter": []},
        }
        for field, bad_value in (
            ("schema_version", True),
            ("check_interval_hours", True),
            ("check_interval_hours", float("nan")),
            ("check_interval_hours", float("inf")),
        ):
            payload = dict(base, **{field: bad_value})
            with self.subTest(field=field, bad_value=bad_value), self.assertRaises(tv.TemplateVersionError):
                tv.Manifest.from_dict(payload)

    def test_merge_three_way_raises_on_fatal_git_exit_codes(self) -> None:
        for error_code in (128, 255, -9):
            fake_proc = subprocess.CompletedProcess(
                args=["git", "merge-file"],
                returncode=error_code,
                stdout=b"",
                stderr=b"error: merge-file failed\n",
            )
            with self.subTest(error_code=error_code), unittest.mock.patch.object(
                subprocess, "run", return_value=fake_proc
            ):
                with self.assertRaises(tv.TemplateVersionError):
                    tv.merge_three_way(b"ours\n", b"base\n", b"theirs\n")


class GitIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="tv-test-")
        self.root = Path(self.tmp.name)
        self.bare_upstream = self.root / "upstream.git"
        self.template_work = self.root / "template-work"
        self.downstream = self.root / "downstream"

        self.bare_upstream.mkdir()
        _git(self.bare_upstream, "init", "--bare", "-b", "main")
        _init_repo(self.template_work)
        _git(self.template_work, "remote", "add", "origin", str(self.bare_upstream))

        self._write_template_v1()
        self.v1_sha = _git(self.template_work, "rev-parse", "HEAD")

        # Create downstream repo copying v1 files (no shared git history, matching CONTRIBUTING.md).
        _init_repo(self.downstream)
        for rel in (
            ".template-version.json",
            "TEMPLATE_CHANGELOG.md",
            "AGENTS.md",
            "README.md",
            "scripts/tool.py",
            "docs/keep_or_delete.md",
        ):
            src = self.template_work / rel
            dst = self.downstream / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            dst.chmod(src.stat().st_mode)
        _git(self.downstream, "add", ".")
        _git(self.downstream, "commit", "-m", "Initial project from template 1.0.0")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_template_v1(self) -> None:
        manifest = {
            "schema_version": 1,
            "template_version": "1.0.0",
            "template_repo": str(self.bare_upstream),
            "template_branch": "main",
            "check_interval_hours": 48,
            "files": {
                "managed": ["TEMPLATE_CHANGELOG.md", "scripts/tool.py", "docs/keep_or_delete.md"],
                "hybrid": ["AGENTS.md"],
                "starter": ["README.md"],
            },
        }
        _write(self.template_work / ".template-version.json", json.dumps(manifest, indent=2) + "\n")
        _write(
            self.template_work / "TEMPLATE_CHANGELOG.md",
            "# Template Changelog\n\n## [1.0.0] - 2026-12-19\n- Initial version\n",
        )
        _write(
            self.template_work / "AGENTS.md",
            "# Rules\n\n## 1. Change Process\n- Rule A\n\n## 2. Project-Specific Guidance\n- Placeholder\n",
        )
        _write(self.template_work / "README.md", "# Project Name\nStarter README\n")
        _write(self.template_work / "scripts/tool.py", "#!/usr/bin/env python3\nVERSION = 1\n", executable=True)
        _write(self.template_work / "docs/keep_or_delete.md", "Optional doc v1\n")
        _git(self.template_work, "add", ".")
        _git(self.template_work, "commit", "-m", "Template 1.0.0")
        _git(self.template_work, "tag", "v1.0.0")
        _git(self.template_work, "push", "-u", "origin", "main", "--tags")

    def _publish_template_v1_1(self, tag: bool = True) -> str:
        manifest = {
            "schema_version": 1,
            "template_version": "1.1.0",
            "template_repo": str(self.bare_upstream),
            "template_branch": "main",
            "check_interval_hours": 48,
            "files": {
                "managed": [
                    "TEMPLATE_CHANGELOG.md",
                    "scripts/tool.py",
                    "docs/keep_or_delete.md",
                    "docs/new_guide.md",
                ],
                "hybrid": ["AGENTS.md"],
                "starter": ["README.md"],
            },
        }
        _write(self.template_work / ".template-version.json", json.dumps(manifest, indent=2) + "\n")
        _write(
            self.template_work / "TEMPLATE_CHANGELOG.md",
            "# Template Changelog\n\n"
            "## [1.1.0] - 2026-12-20\n"
            "- Added Rule B and new_guide.md\n\n"
            "## [1.0.0] - 2026-12-19\n"
            "- Initial version\n",
        )
        _write(
            self.template_work / "AGENTS.md",
            "# Rules\n\n## 1. Change Process\n- Rule A\n- Rule B\n\n## 2. Project-Specific Guidance\n- Placeholder\n",
        )
        _write(self.template_work / "README.md", "# Project Name\nUpdated Starter README\n")
        _write(self.template_work / "scripts/tool.py", "#!/usr/bin/env python3\nVERSION = 2\n", executable=True)
        _write(self.template_work / "docs/keep_or_delete.md", "Optional doc v2\n")
        _write(self.template_work / "docs/new_guide.md", "Brand new guide in 1.1.0\n")
        _git(self.template_work, "add", ".")
        _git(self.template_work, "commit", "-m", "Template 1.1.0")
        if tag:
            _git(self.template_work, "tag", "v1.1.0")
            _git(self.template_work, "push", "origin", "main", "--tags")
        else:
            _git(self.template_work, "push", "origin", "main")
        return _git(self.template_work, "rev-parse", "HEAD")

    def test_check_caching_force_and_skip(self) -> None:
        t0 = 1_700_000_000.0
        res = tv.check_for_updates(self.downstream, now=t0)
        self.assertEqual(res["status"], tv.STATUS_UP_TO_DATE)
        self.assertFalse(res["cached"])
        # Cache must live inside .git/, leaving working tree clean.
        self.assertFalse(tv.is_working_tree_dirty(self.downstream))

        # Publish 1.1.0 upstream. Within 48h, non-forced check uses cache.
        self._publish_template_v1_1()
        cached_res = tv.check_for_updates(self.downstream, now=t0 + 3600)
        self.assertEqual(cached_res["status"], tv.STATUS_UP_TO_DATE)
        self.assertTrue(cached_res["cached"])

        # Force check (or after 48h) detects 1.1.0 and shows changelog.
        forced_res = tv.check_for_updates(self.downstream, force=True, now=t0 + 3600)
        self.assertEqual(forced_res["status"], tv.STATUS_UPDATE_AVAILABLE)
        self.assertEqual(forced_res["latest_version"], "1.1.0")
        self.assertIn("Added Rule B", forced_res["changelog"])
        self.assertIn("scripts/tool.py", forced_res["changed_files"]["managed"])

        # Skipping 1.1.0 silences prompts immediately (even from cache).
        rc = tv.main(["--repo-root", str(self.downstream), "skip", "1.1.0"])
        self.assertEqual(rc, 0)
        skipped_res = tv.check_for_updates(self.downstream, now=t0 + 4000)
        self.assertEqual(skipped_res["status"], tv.STATUS_SKIPPED)

        # After 49h, cache expires and re-queries upstream (still skipped for 1.1.0).
        expired_res = tv.check_for_updates(self.downstream, now=t0 + 49 * 3600)
        self.assertEqual(expired_res["status"], tv.STATUS_SKIPPED)

    def test_check_refreshes_when_local_version_or_cache_is_stale_or_corrupt(self) -> None:
        t0 = 1_700_000_000.0
        self._publish_template_v1_1()

        # Simulate a cache written when the repo was at 1.1.0 (e.g., on another branch)
        # with empty changelog/changed_files, then check while manifest is at 1.0.0.
        cache_path = tv.resolve_cache_path(self.downstream)
        tv.save_cache(
            cache_path,
            {
                "checked_at": t0,
                "template_repo": str(self.bare_upstream),
                "template_branch": "main",
                "local_version_at_check": "1.1.0",
                "latest_version": "1.1.0",
                "latest_commit": "0" * 40,
                "changelog": "",
                "changed_files": {},
            },
        )
        res = tv.check_for_updates(self.downstream, now=t0 + 60)
        self.assertEqual(res["status"], tv.STATUS_UPDATE_AVAILABLE)
        self.assertFalse(res["cached"])
        self.assertIn("Added Rule B", res["changelog"])
        self.assertIn("scripts/tool.py", res["changed_files"]["managed"])

        # Corrupted cache fields (invalid semver, boolean checked_at) must not crash check.
        for bad_cache in (
            {
                "checked_at": t0 + 120,
                "template_repo": str(self.bare_upstream),
                "template_branch": "main",
                "local_version_at_check": "1.0.0",
                "latest_version": "not-a-semver",
            },
            {
                "checked_at": True,
                "template_repo": str(self.bare_upstream),
                "template_branch": "main",
                "local_version_at_check": "1.0.0",
                "latest_version": "1.1.0",
            },
        ):
            tv.save_cache(cache_path, bad_cache)
            recovered = tv.check_for_updates(self.downstream, now=t0 + 180)
            self.assertEqual(recovered["status"], tv.STATUS_UPDATE_AVAILABLE)
            self.assertFalse(recovered["cached"])

    def test_validate_template_repo_handles_non_ascii_tracked_files(self) -> None:
        manifest_path = self.template_work / ".template-version.json"
        manifest = tv.Manifest.load(manifest_path)
        manifest.files["managed"].append("docs/café.md")
        manifest.save(manifest_path)
        _write(self.template_work / "docs/café.md", "Non-ASCII path doc\n")
        _git(self.template_work, "add", ".template-version.json", "docs/café.md")
        self.assertEqual(tv.validate_template_repo(self.template_work), [])

    def test_self_repo_and_offline_behavior(self) -> None:
        # Template working checkout has origin == template_repo -> SELF_REPO.
        res = tv.check_for_updates(self.template_work)
        self.assertEqual(res["status"], tv.STATUS_SELF_REPO)
        with self.assertRaises(tv.TemplateVersionError):
            tv.apply_template_updates(self.template_work)

        # Unreachable template repo -> OFFLINE, exit code 0.
        manifest = tv.Manifest.load(self.downstream / ".template-version.json")
        manifest.template_repo = str(self.root / "does-not-exist.git")
        manifest.save(self.downstream / ".template-version.json")
        offline = tv.check_for_updates(self.downstream, force=True)
        self.assertEqual(offline["status"], tv.STATUS_OFFLINE)
        self.assertEqual(tv.main(["--repo-root", str(self.downstream), "check", "--force"]), 0)

    def test_apply_three_way_merge_preserves_customizations_and_removals(self) -> None:
        # Customize hybrid AGENTS.md Section 2, starter README.md, and delete docs/keep_or_delete.md.
        _write(
            self.downstream / "AGENTS.md",
            "# Rules\n\n## 1. Change Process\n- Rule A\n\n## 2. Project-Specific Guidance\n- My Custom Invariant\n",
        )
        _write(self.downstream / "README.md", "# My Real App\nDo not touch\n")
        (self.downstream / "docs/keep_or_delete.md").unlink()
        _git(self.downstream, "add", "-A")
        _git(self.downstream, "commit", "-m", "Customize project and remove optional doc")

        self._publish_template_v1_1()

        # Dry run must leave files untouched.
        dry = tv.apply_template_updates(self.downstream, dry_run=True)
        self.assertTrue(dry["base_resolved"])
        self.assertIn("docs/new_guide.md", dry["added"])
        self.assertIn("scripts/tool.py", dry["updated"])
        self.assertIn("AGENTS.md", dry["merged"])
        self.assertIn("docs/keep_or_delete.md", dry["skipped_deleted_locally"])
        self.assertIn("README.md", dry["skipped_starter"])
        self.assertFalse((self.downstream / "docs/new_guide.md").exists())

        # Real apply.
        applied = tv.apply_template_updates(self.downstream)
        self.assertEqual(applied["conflicts"], [])
        self.assertIn("docs/new_guide.md", applied["added"])
        self.assertIn("scripts/tool.py", applied["updated"])
        self.assertIn("AGENTS.md", applied["merged"])

        # Verify hybrid merge kept BOTH Rule B and My Custom Invariant.
        agents_text = (self.downstream / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("Rule B", agents_text)
        self.assertIn("My Custom Invariant", agents_text)

        # Verify starter README was untouched.
        self.assertEqual((self.downstream / "README.md").read_text(encoding="utf-8"), "# My Real App\nDo not touch\n")

        # Verify locally deleted doc was NOT recreated and was added to excluded_files.
        self.assertFalse((self.downstream / "docs/keep_or_delete.md").exists())
        updated_manifest = tv.Manifest.load(self.downstream / ".template-version.json")
        self.assertEqual(updated_manifest.template_version, "1.1.0")
        self.assertIn("docs/keep_or_delete.md", updated_manifest.excluded_files)
        self.assertIsNotNone(updated_manifest.template_commit)

        # Verify executable bit preserved on scripts/tool.py.
        tool_mode = (self.downstream / "scripts/tool.py").stat().st_mode
        self.assertTrue(bool(tool_mode & stat.S_IXUSR))

        # Subsequent check should immediately report UP_TO_DATE.
        post_check = tv.check_for_updates(self.downstream)
        self.assertEqual(post_check["status"], tv.STATUS_UP_TO_DATE)

    def test_apply_conflict_and_dirty_tree_guard(self) -> None:
        # Create conflicting edit on the exact same line in AGENTS.md.
        _write(
            self.downstream / "AGENTS.md",
            "# Rules\n\n## 1. Change Process\n- Rule A (locally rewritten)\n\n## 2. Project-Specific Guidance\n- Placeholder\n",
        )
        # Dirty tree should be refused before committing.
        self._publish_template_v1_1()
        with self.assertRaises(tv.TemplateVersionError):
            tv.apply_template_updates(self.downstream)

        _git(self.downstream, "add", "AGENTS.md")
        _git(self.downstream, "commit", "-m", "Local edit on Rule A")

        rc = tv.main(["--repo-root", str(self.downstream), "apply"])
        self.assertEqual(rc, 2)
        agents_text = (self.downstream / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("<<<<<<< local", agents_text)
        self.assertIn(">>>>>>> template-new", agents_text)

    def test_apply_uses_template_commit_when_tag_absent(self) -> None:
        # Remove v1.0.0 tag from upstream and rely on recorded template_commit.
        _git(self.bare_upstream, "tag", "-d", "v1.0.0")
        manifest = tv.Manifest.load(self.downstream / ".template-version.json")
        manifest.template_commit = self.v1_sha
        manifest.save(self.downstream / ".template-version.json")
        _git(self.downstream, "add", ".template-version.json")
        _git(self.downstream, "commit", "-m", "Record template_commit")

        self._publish_template_v1_1(tag=False)
        applied = tv.apply_template_updates(self.downstream)
        self.assertTrue(applied["base_resolved"])
        self.assertIn("scripts/tool.py", applied["updated"])

    def test_adopt_excludes_missing_template_files(self) -> None:
        existing = self.root / "legacy-project"
        _init_repo(existing)
        _write(existing / "AGENTS.md", "# Custom AGENTS\n")
        _write(existing / "README.md", "# Legacy App\n")
        _git(existing, "add", ".")
        _git(existing, "commit", "-m", "Legacy commit")

        manifest = tv.adopt_template_versioning(
            existing,
            version="1.0.0",
            template_repo=str(self.bare_upstream),
            exclude_missing=True,
        )
        self.assertNotIn("AGENTS.md", manifest.excluded_files)
        self.assertNotIn("README.md", manifest.excluded_files)
        self.assertIn("docs/legal-compliance.md", manifest.excluded_files)
        self.assertIn("ui/DESIGN.md", manifest.excluded_files)


class TemplateRepoSelfValidationTests(unittest.TestCase):
    def test_this_template_repo_validates_cleanly(self) -> None:
        # Only enforce full template-repo validation inside the template repo itself
        # (downstream repos inherit this test file and will have project files outside the manifest).
        manifest_path = PROJECT_ROOT / tv.MANIFEST_FILE
        if not manifest_path.exists():
            self.skipTest("No .template-version.json in repository")
        manifest = tv.Manifest.load(manifest_path)
        if not tv.is_self_repo(PROJECT_ROOT, manifest.template_repo):
            self.skipTest("Skipping template-source manifest validation in downstream repository")
        self.assertEqual(tv.validate_template_repo(PROJECT_ROOT), [])


if __name__ == "__main__":
    unittest.main()

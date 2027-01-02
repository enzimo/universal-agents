from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

import custom_agents.skill_repository as skill_repository
from access_catalog.skill_manifest import (
    SkillRepositoryError,
    SkillScanRejected,
    SkillSelectionRequired,
    build_skill_tree_manifest,
    build_skill_tree_manifest_from_files,
    discover_skill_candidates,
    is_valid_skill_name,
    select_skill_candidate,
)
from custom_agents.skill_repository import scan_skill_with_skillspector
from ua_kernel.skill_urls import validate_github_repository_url


def _write_skill(root: Path, relative: str, name: str = "example-skill") -> Path:
    skill = root / relative
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Test skill.\n---\nUse this safely.\n",
        encoding="utf-8",
    )
    return skill


def _safe_report(*, score: int = 7, recommendation: str = "SAFE") -> dict:
    return {
        "skill": {"name": "example-skill", "source": "/quarantine/artifact"},
        "risk_assessment": {
            "score": score,
            "severity": "LOW" if score <= 20 else "MEDIUM",
            "recommendation": recommendation,
        },
        "components": [{"path": "SKILL.md", "type": "markdown"}],
        "issues": [{"id": "RP1", "severity": "medium"}],
        "metadata": {"skillspector_version": "2.5.1", "llm_requested": False},
        "execution_successful": True,
        "analysis_completeness": {
            "coverage_percent": 100.0,
            "execution_successful": True,
            "partially_inspected_files": 0,
            "entirely_uninspected_files": 0,
            "ledger_exceptions": [],
            "scope_exclusions": [],
            "analyzer_statuses": [
                {
                    "analyzer_id": "static_yara",
                    "status": "completed",
                    "failed": 0,
                    "unaccounted": 0,
                },
                {
                    "analyzer_id": "semantic_security_discovery",
                    "status": "disabled",
                    "failed": 0,
                    "unaccounted": 0,
                    "reason_code": "disabled_by_configuration",
                },
                {
                    "analyzer_id": "meta_analyzer",
                    "status": "disabled",
                    "failed": 0,
                    "unaccounted": 0,
                    "reason_code": "disabled_by_configuration",
                },
            ],
        },
    }


def test_github_repository_url_is_public_exact_and_canonical() -> None:
    assert (
        validate_github_repository_url("https://github.com/NVIDIA/skillspector")
        == "https://github.com/NVIDIA/skillspector.git"
    )
    assert (
        validate_github_repository_url("https://github.com/NVIDIA/skillspector.git")
        == "https://github.com/NVIDIA/skillspector.git"
    )
    for unsafe in (
        "http://github.com/NVIDIA/skillspector",
        "https://gitlab.com/NVIDIA/skillspector",
        "https://token@github.com/NVIDIA/skillspector",
        "https://github.com/NVIDIA/skillspector?ref=main",
        "https://github.com/NVIDIA/skillspector/tree/main/skills",
    ):
        with pytest.raises(ValueError):
            validate_github_repository_url(unsafe)


def test_nested_skill_discovery_and_exact_path_disambiguation(tmp_path: Path) -> None:
    checkout = tmp_path / "repo"
    _write_skill(checkout, "skills/alpha", "shared")
    _write_skill(checkout, "packages/agents/skills/beta", "shared")
    _write_skill(checkout, "docs/not-a-skill", "ignored")

    candidates = discover_skill_candidates(checkout)

    assert [item.relative_path for item in candidates] == [
        "packages/agents/skills/beta",
        "skills/alpha",
    ]
    with pytest.raises(SkillSelectionRequired) as ambiguous:
        select_skill_candidate(candidates, skill_name="shared")
    assert len(ambiguous.value.candidates) == 2
    selected = select_skill_candidate(
        candidates,
        skill_name="shared",
        skill_path="packages/agents/skills/beta",
    )
    assert selected.relative_path == "packages/agents/skills/beta"


def test_discovery_requires_frontmatter_and_rejects_case_collisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = tmp_path / "repo"
    skill = checkout / "nested" / "skills" / "bad"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("No frontmatter", encoding="utf-8")
    with pytest.raises(SkillRepositoryError, match="frontmatter"):
        discover_skill_candidates(checkout)

    checkout = tmp_path / "collision"
    skill = _write_skill(checkout, "skills/collision")
    # APFS is commonly case-insensitive, so simulate the directory entry list
    # that a case-sensitive production filesystem can expose.
    monkeypatch.setattr(
        skill_repository.os,
        "walk",
        lambda *_args, **_kwargs: iter([(str(skill), [], ["SKILL.md", "skill.md"])]),
    )
    with pytest.raises(SkillRepositoryError, match="case-colliding"):
        discover_skill_candidates(checkout)


def test_tree_manifest_binds_every_file_and_rejects_symlinks_and_lfs(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path, "skills/example")
    (skill / "references").mkdir()
    resource = skill / "references" / "notes.md"
    resource.write_text("first", encoding="utf-8")
    first = build_skill_tree_manifest(skill)
    resource.write_text("second", encoding="utf-8")
    second = build_skill_tree_manifest(skill)
    assert first.tree_sha256 != second.tree_sha256

    (skill / "linked").symlink_to(resource)
    with pytest.raises(SkillRepositoryError, match="symbolic link"):
        build_skill_tree_manifest(skill)
    (skill / "linked").unlink()

    resource.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:" + b"a" * 64 + b"\nsize 100\n"
    )
    with pytest.raises(SkillRepositoryError, match="LFS pointer"):
        build_skill_tree_manifest(skill)


def test_is_valid_skill_name_matches_repository_rule() -> None:
    assert is_valid_skill_name("approved-skill")
    assert is_valid_skill_name("Skill_1.2")
    for invalid in (
        "",
        ".",
        "..",
        ".hidden",
        ".incoming-chg1-abc",
        "a/b",
        "a\\b",
        "bad name",
        "a" * 129,
    ):
        assert not is_valid_skill_name(invalid), invalid


def test_tree_manifest_from_files_matches_disk_and_enforces_limits(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path, "skills/example")
    (skill / "scripts").mkdir()
    (skill / "scripts" / "run.py").write_bytes(b"print('ok')\n")
    disk_manifest = build_skill_tree_manifest(skill)

    # Deliberately supply files in reverse order to confirm canonical sorting matches disk.
    in_memory_manifest = build_skill_tree_manifest_from_files(
        [
            ("scripts/run.py", b"print('ok')\n"),
            ("SKILL.md", (skill / "SKILL.md").read_bytes()),
        ]
    )
    assert in_memory_manifest == disk_manifest

    with pytest.raises(SkillRepositoryError, match="SKILL.md"):
        build_skill_tree_manifest_from_files([("scripts/run.py", b"print('ok')\n")])
    with pytest.raises(SkillRepositoryError, match="case-colliding"):
        build_skill_tree_manifest_from_files([("SKILL.md", b"a"), ("skill.md", b"b")])
    with pytest.raises(SkillRepositoryError, match="control characters"):
        build_skill_tree_manifest_from_files([("SKILL.md", b"a"), ("bad\tname.txt", b"b")])
    for unsafe_path in ("", "/etc/passwd", "../SKILL.md", "./SKILL.md", "a//b", "a\\b", "dir/"):
        with pytest.raises(SkillRepositoryError, match="normalized relative POSIX path"):
            build_skill_tree_manifest_from_files([(unsafe_path, b"x")])
    with pytest.raises(SkillRepositoryError, match="LFS pointer"):
        build_skill_tree_manifest_from_files(
            [
                ("SKILL.md", b"a"),
                ("big.bin", b"version https://git-lfs.github.com/spec/v1\noid sha256:0\n"),
            ]
        )
    with pytest.raises(SkillRepositoryError, match="5-byte limit"):
        build_skill_tree_manifest_from_files(
            [("SKILL.md", b"123456")],
            max_single_file_bytes=5,
        )
    with pytest.raises(SkillRepositoryError, match="7-byte aggregate limit"):
        build_skill_tree_manifest_from_files(
            [("SKILL.md", b"1234"), ("a.txt", b"5678")],
            max_total_bytes=7,
        )
    with pytest.raises(SkillRepositoryError, match="1-file limit"):
        build_skill_tree_manifest_from_files(
            [("SKILL.md", b"a"), ("extra.txt", b"b")],
            max_files=1,
        )
    # Only an exact file/folder clash is refused: no disk can hold one.
    for colliding in (
        [("SKILL.md", b"a"), ("docs", b"b"), ("docs/x.md", b"c")],
        [("SKILL.md", b"a"), ("docs/x.md", b"c"), ("docs", b"b")],
    ):
        with pytest.raises(SkillRepositoryError, match="colliding file and folder paths"):
            build_skill_tree_manifest_from_files(colliding)


def test_tree_manifest_from_files_accepts_case_differing_file_and_folder_like_disk(
    tmp_path: Path,
) -> None:
    """``Docs`` beside ``docs/x.md`` passes in memory as it does on a case-sensitive disk."""

    skill = _write_skill(tmp_path, "skills/case-docs")
    (skill / "Docs").write_bytes(b"file\n")
    (skill / "docs").mkdir()
    if not (skill / "Docs").is_file():
        pytest.skip("filesystem is case-insensitive")
    (skill / "docs" / "x.md").write_bytes(b"doc\n")
    disk_manifest = build_skill_tree_manifest(skill)

    for ordering in (
        [("Docs", b"file\n"), ("docs/x.md", b"doc\n")],
        [("docs/x.md", b"doc\n"), ("Docs", b"file\n")],
    ):
        in_memory = build_skill_tree_manifest_from_files(
            [("SKILL.md", (skill / "SKILL.md").read_bytes()), *ordering]
        )
        assert in_memory == disk_manifest


def test_tree_manifest_on_disk_keeps_allowing_backslash_names_while_in_memory_refuses(
    tmp_path: Path,
) -> None:
    skill = _write_skill(tmp_path, "skills/backslash-skill")
    backslash_file = skill / "notes\\draft.md"
    try:
        backslash_file.write_bytes(b"draft\n")
    except OSError:
        pytest.skip("filesystem does not allow backslash in file names")

    disk_manifest = build_skill_tree_manifest(skill)
    assert [entry.path for entry in disk_manifest.entries] == ["SKILL.md", "notes\\draft.md"]

    with pytest.raises(SkillRepositoryError, match="normalized relative POSIX path"):
        build_skill_tree_manifest_from_files(
            [
                ("SKILL.md", (skill / "SKILL.md").read_bytes()),
                ("notes\\draft.md", b"draft\n"),
            ]
        )


def test_skillspector_static_scan_accepts_only_complete_safe_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skill = _write_skill(tmp_path, "artifact")
    report = _safe_report()
    calls: list[tuple[tuple[str, ...], dict[str, str]]] = []

    def fake_run(argv, *, cwd, env, timeout_seconds):
        calls.append((tuple(argv), dict(env)))
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, 0, "SkillSpector v2.5.1\n", "")
        return subprocess.CompletedProcess(argv, 0, json.dumps(report), "")

    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "must-not-pass")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-pass")
    monkeypatch.setattr(skill_repository, "_run_command", fake_run)

    result = scan_skill_with_skillspector(
        skill,
        scanner_executable="/opt/skillspector/bin/skillspector",
    )

    assert result.score == 7
    assert result.issue_count == 1
    assert result.recommendation == "SAFE"
    assert calls[1][0][-3:] == ("--no-llm", "--format", "json")
    assert "AWS_SECRET_ACCESS_KEY" not in calls[1][1]
    assert "OPENAI_API_KEY" not in calls[1][1]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda report: report.update(execution_successful=False), "complete"),
        (
            lambda report: report["analysis_completeness"].update(
                entirely_uninspected_files=1
            ),
            "uninspected",
        ),
        (
            lambda report: report["analysis_completeness"]["analyzer_statuses"][0].update(
                failed=1
            ),
            "incomplete",
        ),
        (
            lambda report: report["analysis_completeness"]["analyzer_statuses"].append(
                {
                    "analyzer_id": "unreviewed_disabled_analyzer",
                    "status": "disabled",
                    "failed": 0,
                    "unaccounted": 0,
                    "reason_code": "disabled_by_configuration",
                }
            ),
            "Unexpected disabled",
        ),
        (
            lambda report: report["risk_assessment"].update(
                score=21,
                severity="MEDIUM",
                recommendation="CAUTION",
            ),
            "rejected",
        ),
    ],
)
def test_skillspector_scan_fails_closed_on_unsafe_or_incomplete_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutate,
    message: str,
) -> None:
    skill = _write_skill(tmp_path, "artifact")
    report = _safe_report()
    mutate(report)

    def fake_run(argv, *, cwd, env, timeout_seconds):
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, 0, "SkillSpector v2.5.1\n", "")
        return subprocess.CompletedProcess(argv, 0, json.dumps(report), "")

    monkeypatch.setattr(skill_repository, "_run_command", fake_run)
    with pytest.raises(SkillScanRejected, match=message):
        scan_skill_with_skillspector(skill, scanner_executable="skillspector")


def test_skillspector_scan_rejects_malformed_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skill = _write_skill(tmp_path, "artifact")

    def malformed(argv, *, cwd, env, timeout_seconds):
        if "--version" in argv:
            return subprocess.CompletedProcess(argv, 0, "SkillSpector v2.5.1\n", "")
        return subprocess.CompletedProcess(argv, 0, "not-json", "")

    monkeypatch.setattr(skill_repository, "_run_command", malformed)
    with pytest.raises(SkillScanRejected, match="valid JSON"):
        scan_skill_with_skillspector(skill, scanner_executable="skillspector")


def test_scanner_subprocess_timeout_is_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="skillspector", timeout=12)

    monkeypatch.setattr(skill_repository.subprocess, "run", timed_out)
    with pytest.raises(SkillRepositoryError, match="timed out after 12 seconds"):
        skill_repository._run_command(
            ("skillspector", "scan"),
            cwd=tmp_path,
            env={},
            timeout_seconds=12,
        )


def test_discover_rejects_symlinked_skill_md_and_quarantine_rejects_dangling_symlink(
    tmp_path: Path,
) -> None:
    from access_catalog.skill_manifest import copy_skill_to_quarantine

    outside = tmp_path / "outside.md"
    outside.write_text("---\nname: escaped\ndescription: secret\n---\nbody\n", encoding="utf-8")

    repo = tmp_path / "repo"
    skill_dir = repo / "skills" / "escaped"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").symlink_to(outside)

    with pytest.raises(SkillRepositoryError, match="symbolic link"):
        discover_skill_candidates(repo)

    valid_src = tmp_path / "valid-skill"
    valid_src.mkdir()
    (valid_src / "SKILL.md").write_text("---\nname: valid-skill\ndescription: ok\n---\n", encoding="utf-8")
    dangling_dest = tmp_path / "quarantine-target"
    dangling_dest.symlink_to(tmp_path / "does-not-exist")

    with pytest.raises(SkillRepositoryError, match="already exists"):
        copy_skill_to_quarantine(valid_src, dangling_dest)


def test_build_skill_tree_manifest_rejects_oversized_file_before_reading_all_bytes(
    tmp_path: Path,
) -> None:
    skill = tmp_path / "big-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: big-skill\ndescription: ok\n---\n", encoding="utf-8")
    (skill / "blob.bin").write_bytes(b"x" * 256)

    with pytest.raises(SkillRepositoryError, match="128-byte limit"):
        build_skill_tree_manifest(skill, max_single_file_bytes=128)

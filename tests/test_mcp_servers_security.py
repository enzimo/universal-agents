"""Security, symlink containment, input validation, and bounds tests for MCP servers."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, relative_path: str) -> ModuleType:
    path = _REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


skills_mcp = _load_script_module("ua_skills_mcp_under_test", "mcp/skills_mcp.py")
noop_mcp = _load_script_module("ua_noop_mcp_under_test", "mcp/noop_mcp.py")


def _write_skill(directory: Path, name: str, description: str = "Safe skill") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    skill_md = directory / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\nUse safely.\n",
        encoding="utf-8",
    )
    return skill_md


def test_skills_mcp_rejects_invalid_bind_port() -> None:
    assert skills_mcp._parse_bind_port("8000") == 8000
    for bad in ("0", "-1", "65536", "not-a-port"):
        with pytest.raises(ValueError, match="SKILLS_MCP_BIND_PORT"):
            skills_mcp._parse_bind_port(bad)


def test_skills_mcp_validates_skill_name_input() -> None:
    assert skills_mcp.LoadSkillInput(skill_name="list").skill_name == "list"
    assert skills_mcp.LoadSkillInput(skill_name="skill-creator_v1.2").skill_name == "skill-creator_v1.2"
    for bad in ("", "   ", "../etc/passwd", "a/b", "a\\b", "a" * 200, ".hidden", "foo\nbar"):
        with pytest.raises(ValidationError):
            skills_mcp.LoadSkillInput(skill_name=bad)


def test_skills_mcp_ignores_symlinked_skill_dirs_files_and_resources_and_hides_host_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    # 1. Valid local skill with one valid reference and one symlinked reference escaping root.
    good_dir = skills_root / "good-skill"
    _write_skill(good_dir, "good-skill")
    refs_dir = good_dir / "references"
    refs_dir.mkdir()
    (refs_dir / "guide.md").write_text("# Guide\n", encoding="utf-8")
    secret_file = outside / "secret.md"
    secret_file.write_text("TOP SECRET\n", encoding="utf-8")
    (refs_dir / "escape.md").symlink_to(secret_file)

    # 2. Symlinked skill directory pointing outside skills_root.
    outside_skill = outside / "escaped-skill"
    _write_skill(outside_skill, "escaped-skill")
    (skills_root / "escaped-skill").symlink_to(outside_skill)

    # 3. Real directory with a symlinked SKILL.md pointing outside skills_root.
    symlink_md_dir = skills_root / "symlink-md-skill"
    symlink_md_dir.mkdir()
    outside_md = outside / "SKILL.md"
    outside_md.write_text("---\nname: symlink-md-skill\ndescription: x\n---\nsecret\n", encoding="utf-8")
    (symlink_md_dir / "SKILL.md").symlink_to(outside_md)

    # 4. Oversized SKILL.md exceeding MAX_SKILL_MARKDOWN_BYTES.
    monkeypatch.setattr(skills_mcp, "MAX_SKILL_MARKDOWN_BYTES", 512)
    huge_dir = skills_root / "huge-skill"
    huge_dir.mkdir()
    (huge_dir / "SKILL.md").write_text(
        "---\nname: huge-skill\ndescription: x\n---\n" + ("A" * 1024),
        encoding="utf-8",
    )

    monkeypatch.setattr(skills_mcp, "SKILLS_DIR", str(skills_root))

    listed = json.loads(asyncio.run(skills_mcp.load_skill(skills_mcp.LoadSkillInput(skill_name="list"))))
    assert [item["name"] for item in listed["available_skills"]] == ["good-skill"]

    detail = json.loads(
        asyncio.run(skills_mcp.load_skill(skills_mcp.LoadSkillInput(skill_name="good-skill")))
    )
    assert detail["skill_name"] == "good-skill"
    rel_paths = [item["relative_path"] for item in detail["bundled_resources"]]
    assert rel_paths == ["references/guide.md"]

    for refused_name in ("escaped-skill", "symlink-md-skill", "huge-skill", "missing-skill"):
        err = json.loads(
            asyncio.run(skills_mcp.load_skill(skills_mcp.LoadSkillInput(skill_name=refused_name)))
        )
        assert "error" in err
        assert str(skills_root) not in err["error"]


def test_noop_mcp_bounds_echo_message_length() -> None:
    assert asyncio.run(noop_mcp.noop_echo("hello")) == "hello"
    with pytest.raises(ValueError, match="maximum length"):
        asyncio.run(noop_mcp.noop_echo("x" * (noop_mcp.MAX_MESSAGE_CHARS + 1)))
    with pytest.raises(ValueError, match="must be a string"):
        asyncio.run(noop_mcp.noop_echo(123))  # type: ignore[arg-type]

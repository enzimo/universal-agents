import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

# Add project root to sys.path to resolve internal imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pydantic import BaseModel, ConfigDict, Field

from custom_agents.sdk.strands.skills import describe_skill, list_skill_metadata
from mcp.types import ToolAnnotations
from mcp_control.sdk_compat import run_tool_server, tool_server

MAX_SKILLS = 500
MAX_SKILL_MARKDOWN_BYTES = 1024 * 1024


def _parse_bind_port(raw: str) -> int:
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(f"SKILLS_MCP_BIND_PORT must be an integer, got {raw!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"SKILLS_MCP_BIND_PORT must be between 1 and 65535, got {port}")
    return port


# Initialize the MCP server. Bind settings are process-owned so live canaries
# and side-by-side deployments can allocate a non-conflicting listener. The
# server comes from mcp_control.sdk_compat, so it runs on the MCP SDK's 1.x or
# 2.x line (2.x takes the address when it runs).
BIND_HOST = os.getenv("SKILLS_MCP_BIND_HOST", "0.0.0.0")
BIND_PORT = _parse_bind_port(os.getenv("SKILLS_MCP_BIND_PORT", "8000"))
mcp = tool_server("skills_mcp", host=BIND_HOST, port=BIND_PORT)
SKILLS_DIR = str(
    Path(os.getenv("SKILLS_MCP_SKILLS_DIR", str(Path.cwd() / ".skills")))
    .expanduser()
    .resolve()
)


class LoadSkillInput(BaseModel):
    """Input model for listing or loading a skill."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    skill_name: str = Field(
        default="list",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$",
        description='The name of the skill to load (e.g. "skill-creator"). Pass "list" to see all available skills.',
    )


def _is_safe_regular_file(path: Path, *, root: Path, max_bytes: int | None = None) -> bool:
    """Verify ``path`` is a regular non-symlink file contained within ``root``."""
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        return False
    if max_bytes is not None and info.st_size > max_bytes:
        return False
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return False
    return resolved.is_relative_to(root)


def _has_safe_skill_markdown(skill_dir: Path, *, skills_root: Path) -> bool:
    """Return True iff ``skill_dir`` is a contained non-symlink dir with a bounded regular SKILL.md."""
    try:
        dir_info = skill_dir.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(dir_info.st_mode) or not stat.S_ISDIR(dir_info.st_mode):
        return False
    try:
        resolved_dir = skill_dir.resolve(strict=True)
    except OSError:
        return False
    if resolved_dir != skills_root and not resolved_dir.is_relative_to(skills_root):
        return False
    for filename in ("SKILL.md", "skill.md"):
        candidate = skill_dir / filename
        if candidate.exists() or candidate.is_symlink():
            return _is_safe_regular_file(
                candidate, root=resolved_dir, max_bytes=MAX_SKILL_MARKDOWN_BYTES
            )
    return False


def _iter_safe_skill_dirs(skills_dir: str) -> list[Path]:
    """Enumerate contained, non-symlink skill directories under ``skills_dir``."""
    try:
        root = Path(skills_dir).expanduser().resolve(strict=True)
    except OSError:
        return []
    if not root.is_dir():
        return []
    if _has_safe_skill_markdown(root, skills_root=root):
        return [root]
    safe_dirs: list[Path] = []
    try:
        entries = sorted(root.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return []
    for entry in entries:
        if len(safe_dirs) >= MAX_SKILLS:
            break
        if _has_safe_skill_markdown(entry, skills_root=root):
            safe_dirs.append(entry)
    return safe_dirs


def _is_safe_relative_resource(skill_dir: Path, relative_path: str) -> bool:
    """Verify every path segment of a bundled resource stays inside ``skill_dir`` without symlinks."""
    if not isinstance(relative_path, str) or not relative_path or "\\" in relative_path:
        return False
    parts = relative_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    resolved_root = skill_dir.resolve()
    current = skill_dir
    for part in parts[:-1]:
        current = current / part
        try:
            info = current.lstat()
        except OSError:
            return False
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            return False
    return _is_safe_regular_file(current / parts[-1], root=resolved_root)


def _safe_list_skills(skills_dir: str) -> list[dict[str, Any]]:
    available: list[dict[str, Any]] = []
    for skill_dir in _iter_safe_skill_dirs(skills_dir):
        try:
            available.extend(list_skill_metadata(skills_dir=str(skill_dir)))
        except (OSError, ValueError):
            continue
    return available


def _safe_describe_skill(skill_name: str, skills_dir: str) -> dict[str, Any] | None:
    for skill_dir in _iter_safe_skill_dirs(skills_dir):
        try:
            detail = describe_skill(skill_name, skills_dir=str(skill_dir))
        except (FileNotFoundError, OSError, ValueError):
            continue
        resources = detail.get("bundled_resources")
        if isinstance(resources, list):
            detail["bundled_resources"] = [
                item
                for item in resources
                if isinstance(item, dict)
                and _is_safe_relative_resource(skill_dir, str(item.get("relative_path") or ""))
            ]
        return detail
    return None


@mcp.tool(
    name="load_skill",
    annotations=ToolAnnotations(
        title="Load Skill",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def load_skill(params: LoadSkillInput) -> str:
    """
    Inspect skills from the configured skills directory using Strands' official skill model.
    """
    if params.skill_name.lower() == "list":
        return json.dumps(
            {
                "available_skills": _safe_list_skills(SKILLS_DIR),
            },
            indent=2,
        )

    detail = _safe_describe_skill(params.skill_name, SKILLS_DIR)
    if detail is None:
        return json.dumps({"error": f"Skill '{params.skill_name}' not found."}, indent=2)
    return json.dumps(detail, indent=2)


def _prepare_skills_mcp_process() -> None:
    """Wire runtime ports required by the standalone skills MCP server before serving."""
    from runtime_wiring import wire_mcp_server_ports

    wire_mcp_server_ports()


def main() -> None:
    _prepare_skills_mcp_process()
    # When run directly, use Streamable HTTP transport
    run_tool_server(mcp, "streamable-http", host=BIND_HOST, port=BIND_PORT)


if __name__ == "__main__":
    main()
